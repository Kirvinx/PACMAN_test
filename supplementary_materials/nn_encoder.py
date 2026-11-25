"""numpy twin of sim/csrc/encode.cpp (ENCODER_VERSION 9) -- 4529 base inputs plus 27 route descriptors.

    2 windows x 19 planes x 9x9 = 3078 | 9 coarse planes x 17x9 = 1377 | 74 scalars | 27 route = 4556

v9 (2026-11-03, true-state rules) is v8 without the 306 belief inputs, which were always zero here.

Split in two so the same code serves both sides of the conformance test:

  * `EncoderContext` holds everything fixed for a game -- walls, the all-pairs distance matrix,
    trap depths, half-masks, coarse bin assignment, window index tables. Built once in
    register_initial_state (measured: 39 ms on the largest layout, against a 15 s budget).
  * `Position` is the per-node mutable state. `EncoderContext.encode(pos, me, prev)` is the
    hot path and must stay vectorised.

Performance rules this file obeys, each one measured (see tune/encoder_cost.py):
  * NEVER write numpy arrays element by element from Python. A 58-assignment scalar loop cost
    63 us of a 131 us encode -- half the encoder, none of it real work. 8.6x when vectorised.
  * Compute nearest-X as a PER-CELL field once (`D[:, targets].min(1)`), not per window cell.
    encode.cpp's `nearest()` lambda loops targets inside the window loop; hoisting it out was
    2.4x. Food/capsule fields are cached, since they only change when something is eaten.
  * Do not "optimise" with stacked gathers or a binning matmul -- both measured SLOWER.

The canonical frame is a VIEW, never a mutation: for blue, window offsets are negated and the
coarse map is point-reflected, so "my home is on the left" holds for both teams.
"""
import numpy as np

WIN_R, WIN, WIN_PLANES = 4, 9, 19
COARSE_W, COARSE_H, COARSE_PLANES = 17, 9, 9
N_GLOBAL, N_SLOT, NUM_AGENTS = 14, 15, 4
N_SCALARS = N_GLOBAL + NUM_AGENTS * N_SLOT
WINDOWS_SIZE = 2 * WIN_PLANES * WIN * WIN
COARSE_SIZE = COARSE_PLANES * COARSE_W * COARSE_H
BASE_INPUT_SIZE = WINDOWS_SIZE + COARSE_SIZE + N_SCALARS
ROUTE_SIZE = 27
INPUT_SIZE = BASE_INPUT_SIZE + ROUTE_SIZE
ENCODER_VERSION = 9

DIST_CAP = 80
DEPTH_CAP = 80
UNREACHABLE = -1
MIN_FOOD = 2


def dnorm(d):
    """encode.cpp dnorm: negative (unreachable) -> 1.0, else min(d, 80)/80."""
    d = np.asarray(d)
    return np.where(d < 0, 1.0, np.minimum(d, DIST_CAP) / float(DIST_CAP)).astype(np.float32)


def dnorm_scalar(d):
    """Scalar dnorm. The array version costs ~3 us per call in numpy dispatch, and the per-slot
    scalar block calls it 24 times per encode -- 72 us of the 290 us encoder went here."""
    if d < 0:
        return 1.0
    return (d if d < DIST_CAP else DIST_CAP) / float(DIST_CAP)


def depth_norm(d):
    """log1p(min(d,80))/log1p(80); 0 for d<=0. Log scale because trap depth reaches 77 and a
    linear min(d,6)/6 saturated for ~65% of trap cells."""
    d = np.asarray(d)
    return np.where(d <= 0, 0.0,
                    np.log1p(np.minimum(np.maximum(d, 0), DEPTH_CAP)) / np.log1p(float(DEPTH_CAP))
                    ).astype(np.float32)


class Position(object):
    """Per-node mutable state. Cell indices are into EncoderContext.cells."""

    __slots__ = ("agent_cell", "is_pacman", "scared", "carrying", "returned",
                 "food", "capsule", "score", "timeleft", "lists")

    def __init__(self, agent_cell, is_pacman, scared, carrying, returned,
                 food, capsule, score, timeleft):
        self.agent_cell = np.asarray(agent_cell, np.int32)
        self.is_pacman = np.asarray(is_pacman, bool)
        self.scared = np.asarray(scared, np.int32)
        self.carrying = np.asarray(carrying, np.int32)
        self.returned = np.asarray(returned, np.int32)
        self.food = np.asarray(food, bool)        # (ncells,)
        self.capsule = np.asarray(capsule, bool)  # (ncells,)
        self.score = int(score)
        self.timeleft = int(timeleft)
        # (cells, is_pacman, scared, carrying, returned) as Python ints/bools, when the caller has them already
        # (contest_game): the deployment hot paths read these instead of converting the arrays back with tolist().
        # A snapshot: whoever mutates the arrays afterwards must set lists = None (nothing in deployment does).
        self.lists = None


class EncoderContext(object):
    """Everything fixed for one game. Build once; `encode` is the hot path."""

    def __init__(self, width, height, wall_xy, dist, trap_depth, in_trap,
                 red_half, capsule_cells, start_cells, agent_is_red, total_food, xy,
                 pocket_id=None, pocket_exits=None):
        self.W, self.H = int(width), int(height)
        self.xy = np.asarray(xy, np.int32)                  # (ncells, 2) map coords per cell id
        self.n = self.xy.shape[0]
        self.D = np.asarray(dist, np.float32)               # (n, n), UNREACHABLE stored as -1
        self.trap_depth = np.asarray(trap_depth, np.int32)
        self.in_trap = np.asarray(in_trap, bool)
        self.red_half = np.asarray(red_half, bool)          # per cell: is this the red half?
        self.capsule_cells = list(capsule_cells)
        self.start_cells = np.asarray(start_cells, np.int32)
        self.agent_is_red = np.asarray(agent_is_red, bool)
        self.total_food = int(total_food)

        # cell-id grid, -1 for walls, padded so a 9x9 window never needs bounds checks
        grid = np.full((self.W, self.H), -1, np.int32)
        grid[self.xy[:, 0], self.xy[:, 1]] = np.arange(self.n, dtype=np.int32)
        self.grid = grid
        self.pad = np.full((self.W + 2 * WIN_R, self.H + 2 * WIN_R), -1, np.int32)
        self.pad[WIN_R:WIN_R + self.W, WIN_R:WIN_R + self.H] = grid

        # precomputed normalisations (static for the game)
        self.depth_n = depth_norm(self.trap_depth)
        self.dnorm_D = dnorm(self.D)                        # (n, n) normalised distances

        # distance to each half, per cell (encode.cpp plane 15)
        red_cells = np.flatnonzero(self.red_half)
        blue_cells = np.flatnonzero(~self.red_half)
        self.dist_to_red = self._min_dist_to(red_cells)
        self.dist_to_blue = self._min_dist_to(blue_cells)

        # ---- coarse binning -----------------------------------------------------------
        # encode.cpp walks bin (i,j) over the half-open VIEW range
        #     x0 = (i*W)//CW,   x1 = ceil((i+1)*W / CW)
        # where x1 is a CEILING while the next bin's x0 is a floor, so whenever CW does not
        # divide W the bins OVERLAP and a cell belongs to several. 34x18 (random mazes) is the
        # ONLY geometry where they do not -- jumbo 46x26, default 32x16 and distant 40x16 all
        # overlap on 16/17 column and 8/9 row boundaries. One-bin-per-cell is therefore correct
        # only on random mazes, so membership is stored explicitly as (bin, cell) pairs.
        self._members = {}
        for red in (True, False):
            bins, cids = [], []
            tot = np.zeros(COARSE_W * COARSE_H, np.float32)
            for j in range(COARSE_H):
                y0 = (j * self.H) // COARSE_H
                y1 = -((-((j + 1) * self.H)) // COARSE_H)
                for i in range(COARSE_W):
                    x0 = (i * self.W) // COARSE_W
                    x1 = -((-((i + 1) * self.W)) // COARSE_W)
                    b = j * COARSE_W + i
                    for vx in range(x0, x1):
                        x = vx if red else self.W - 1 - vx
                        for vy in range(y0, y1):
                            y = vy if red else self.H - 1 - vy
                            tot[b] += 1.0                    # counts WALL cells too
                            c = int(grid[x, y])
                            if c >= 0:
                                bins.append(b)
                                cids.append(c)
            self._members[red] = (np.asarray(bins, np.int64),
                                  np.asarray(cids, np.int64), tot)
        # dnorm of the half-distances is static for the game -- it was being recomputed
        # (an n-element where+minimum+astype) on every single encode.
        self._dhalf = {True: dnorm(self.dist_to_red), False: dnorm(self.dist_to_blue)}
        # Window geometry and static planes depend only on the maze, centre and colour.
        # Keep them out of encode(): a search revisits the same centres thousands of times.
        self._windows = {}
        self._coarse_static = {}
        self._coarse_dist = {}
        nbins = COARSE_W * COARSE_H
        for red in (True, False):
            windows = []
            for cc, (cx, cy) in enumerate(self.xy):
                win = self.pad[cx:cx + WIN, cy:cy + WIN]
                if not red:
                    win = win[::-1, ::-1]
                valid = win >= 0
                wi = np.where(valid, win, 0)
                windows.append((win, valid, wi,
                    (~valid).T,
                    np.where(valid, self.dnorm_D[cc][wi], 1.0).T,
                    np.where(valid, self.depth_n[wi], 0.0).T,
                    (valid & (self.red_half[wi] == red)).T,
                    np.where(valid, self._dhalf[red][wi], 1.0).T))
            self._windows[red] = windows
            bins, cids, tot = self._members[red]
            free = np.bincount(bins, minlength=nbins).astype(np.float32)
            safe_tot = np.where(tot > 0, tot, 1.0)
            safe_free = np.where(free > 0, free, 1.0)
            depth_sum = np.bincount(bins, weights=self.depth_n[cids],
                                     minlength=nbins).astype(np.float32)
            self._coarse_static[red] = (tot > 0, free > 0, safe_tot, safe_free,
                np.where(tot > 0, (tot - free) / safe_tot, 1.0),
                np.where(free > 0, depth_sum / safe_free, 0.0))
        # ---- trap geometry, for the per-slot trap_margin scalar (q[11]) -----------------
        # Measured: q[11] is nonzero on ~88% of agent-slot observations, so leaving it at 0
        # (as a first cut did) silently zeroes a trained input almost all the time.
        self.pocket_id = (np.asarray(pocket_id, np.int32) if pocket_id is not None
                          else np.full(self.n, -1, np.int32))
        self.pocket_exits = list(pocket_exits) if pocket_exits is not None else []
        self.nearest_exit = np.full(self.n, -1, np.int32)
        for c in range(self.n):
            pid = int(self.pocket_id[c])
            if pid < 0 or pid >= len(self.pocket_exits):
                continue
            best, best_d = -1, 1 << 30
            for e in self.pocket_exits[pid]:
                d = self.D[c, e]
                if d >= 0 and d < best_d:
                    best_d, best = d, e
            self.nearest_exit[c] = best

        self._near_cache = {}
        self._out = np.zeros(INPUT_SIZE, np.float32)

    def _min_dist_to(self, targets):
        if len(targets) == 0:
            return np.full(self.n, -1, np.float32)
        sub = self.D[:, targets]
        sub = np.where(sub < 0, np.inf, sub)
        m = sub.min(1)
        return np.where(np.isinf(m), -1.0, m).astype(np.float32)

    def cell_at(self, x, y):
        return int(self.grid[x, y])

    # ---- per-cell nearest-X fields ---------------------------------------------------
    def _nearest_field(self, targets, key=None):
        """dnorm(min maze distance from every cell to any target), as one (n,) vector.

        Hoisted out of the window loop on purpose: encode.cpp recomputes this per window cell,
        which is 81 x |targets| lookups per window. `key` caches it -- food and capsules change
        only when something is eaten, so most nodes of a search reuse the same field.
        """
        if key is not None and key in self._near_cache:
            return self._near_cache[key]
        if len(targets) == 0:
            v = np.ones(self.n, np.float32)
        else:
            v = dnorm(self._min_dist_to(np.asarray(targets, np.int64)))
        if key is not None:
            self._near_cache[key] = v
        return v

    def _mask_field(self, mask, kind):
        key = (kind, mask.tobytes())
        cached = self._near_cache.get(key)
        if cached is not None:
            return cached
        return self._nearest_field(np.flatnonzero(mask), key)

    def reset_cache(self):
        self._near_cache.clear()

    # ---- the hot path ----------------------------------------------------------------
    def encode(self, pos, me, prev, out=None, route=None):
        """prev[i] = [x, y, x2, y2] of agent i's last two cells (-1 when unknown)."""
        out = self._out if out is None else out
        out[:] = 0.0
        red = bool(self.agent_is_red[me])
        mate = (me + 2) % NUM_AGENTS
        mine = self.agent_is_red == red

        food_on = {True: pos.food & self.red_half, False: pos.food & ~self.red_half}
        cap_on = {True: pos.capsule & self.red_half, False: pos.capsule & ~self.red_half}
        food_eat, food_def = food_on[not red], food_on[red]
        cap_eat = cap_on[not red]

        enemy = np.flatnonzero(~mine)
        eg_cell = np.full(self.n, -1, np.int32)     # first enemy GHOST on a cell
        ep_cell = np.full(self.n, -1, np.int32)     # first enemy PACMAN on a cell
        for j in enemy:
            c = int(pos.agent_cell[j])
            if pos.is_pacman[j]:
                if ep_cell[c] < 0:
                    ep_cell[c] = j
            elif eg_cell[c] < 0:
                eg_cell[c] = j

        ghost_cells = [int(pos.agent_cell[j]) for j in enemy
                       if not pos.is_pacman[j] and pos.scared[j] == 0]
        pac_cells = [int(pos.agent_cell[j]) for j in enemy if pos.is_pacman[j]]
        nf_half, nc_half = {}, {}
        for half in (True, False):
            nf_half[half] = self._mask_field(food_on[half], "food")
            nc_half[half] = self._mask_field(cap_on[half], "capsule")
        nf, nc = nf_half[not red], nc_half[not red]
        ng = self._nearest_field(ghost_cells)
        npac = self._nearest_field(pac_cells)

        scared_n = np.minimum(pos.scared, 40) / 40.0
        carry_n = np.minimum(pos.carrying, 20) / 20.0

        # ---- windows -----------------------------------------------------------------
        for k, centre in ((0, me), (1, mate)):
            other = mate if k == 0 else me
            cc = int(pos.agent_cell[centre])
            win, valid, wi, walls, centre_dist, depth, home, half_dist = self._windows[red][cc]
            # planes are indexed [p][dy][dx]; our win is [dx][dy], so transpose at the end
            blk = out[k * WIN_PLANES * WIN * WIN:(k + 1) * WIN_PLANES * WIN * WIN]
            blk = blk.reshape(WIN_PLANES, WIN, WIN)
            blk[0] = walls
            blk[1] = (food_eat[wi] & valid).T
            blk[2] = (food_def[wi] & valid).T
            capv = pos.capsule[wi] & valid
            blk[3] = (capv & (self.red_half[wi] != red)).T
            blk[4] = (capv & (self.red_half[wi] == red)).T
            blk[5] = (valid & (win == int(pos.agent_cell[other]))).T
            g = eg_cell[wi]
            has_g = valid & (g >= 0)
            gj = np.where(has_g, g, 0)
            blk[6] = (has_g & (pos.scared[gj] == 0)).T
            blk[7] = np.where(has_g & (pos.scared[gj] > 0), scared_n[gj], 0.0).T
            p = ep_cell[wi]
            has_p = valid & (p >= 0)
            pj = np.where(has_p, p, 0)
            blk[8] = np.where(has_p, 0.5 + 0.5 * carry_n[pj], 0.0).T
            blk[9] = centre_dist
            blk[10] = depth
            blk[11] = home
            blk[15] = half_dist
            h = prev[centre]
            h0 = self.cell_at(h[0], h[1]) if (h[0] >= 0 and h[1] >= 0) else -2
            h1 = self.cell_at(h[2], h[3]) if (h[2] >= 0 and h[3] >= 0) else -2
            blk[12] = (valid & (win == h0)).T
            blk[13] = (valid & (win == h1)).T
            for pl, fld in ((14, nf), (16, ng), (17, npac), (18, nc)):
                blk[pl] = np.where(valid, fld[wi], 1.0).T

        # ---- coarse map ---------------------------------------------------------------
        bins, cids, tot = self._members[red]
        nbins = COARSE_W * COARSE_H
        has_tot, has_free, safe_tot, safe_free, walls, depth = self._coarse_static[red]
        mc = int(pos.agent_cell[me])
        # encode.cpp tests `c == mc || c == mate_cell` per CELL, so two teammates standing on
        # the same cell contribute 1, not 2 -- a sum would double-count them.
        mine_cells = np.zeros(self.n, np.float32)
        mine_cells[int(pos.agent_cell[me])] = 1.0
        mine_cells[int(pos.agent_cell[mate])] = 1.0
        srcs = (food_eat.astype(np.float32), food_def.astype(np.float32), mine_cells,
                (eg_cell >= 0).astype(np.float32), (ep_cell >= 0).astype(np.float32),
                pos.capsule.astype(np.float32))
        acc = np.empty((6, nbins), np.float32)
        for p, src in enumerate(srcs):
            if src is not None:
                acc[p] = np.bincount(bins, weights=src[cids], minlength=nbins)
        base = out[WINDOWS_SIZE:WINDOWS_SIZE + COARSE_SIZE].reshape(COARSE_PLANES, nbins)
        base[:6] = np.where(has_tot, acc / safe_tot, 0.0)
        distance_key = (red, mc)
        distance = self._coarse_dist.get(distance_key)
        if distance is None:
            sums = np.bincount(bins, weights=self.dnorm_D[mc][cids],
                               minlength=nbins).astype(np.float32)
            distance = np.where(has_free, sums / safe_free, 1.0)
            self._coarse_dist[distance_key] = distance
        base[6], base[7], base[8] = distance, walls, depth

        # ---- scalars ------------------------------------------------------------------
        g = out[WINDOWS_SIZE + COARSE_SIZE:WINDOWS_SIZE + COARSE_SIZE + N_SCALARS]
        food_mine = int((pos.food & (self.red_half == red)).sum())
        food_theirs = int((pos.food & (self.red_half != red)).sum())
        caps_mine = caps_theirs = 0
        for i, c in enumerate(self.capsule_cells):
            if not pos.capsule[c]:
                continue
            if bool(self.red_half[c]) == red:
                caps_mine += 1
            else:
                caps_theirs += 1
        returned_mine = int(pos.returned[mine].sum())
        returned_theirs = int(pos.returned[~mine].sum())
        any_mine_scared = bool((pos.scared[mine] > 0).any())
        any_theirs_scared = bool((pos.scared[~mine] > 0).any())
        need = (self.total_food - 2 * MIN_FOOD + 1) // 2
        z = pos.score if red else -pos.score
        g[0] = max(-40, min(40, z)) / 40.0
        g[1] = max(0, min(pos.timeleft, 1200)) / 1200.0
        g[2] = 1.0 if me == min(me, mate) else 0.0
        g[3] = 1.0 - g[2]
        g[4] = min(food_mine, 40) / 40.0
        g[5] = min(food_theirs, 40) / 40.0
        g[6] = max(0, min(40, need - returned_mine)) / 40.0
        g[7] = max(0, min(40, need - returned_theirs)) / 40.0
        g[8] = min(caps_mine, 2) / 2.0
        g[9] = min(caps_theirs, 2) / 2.0
        g[10] = 1.0 if any_mine_scared else 0.0
        g[11] = 1.0 if any_theirs_scared else 0.0
        g[12] = min(self.total_food, 100) / 100.0
        g[13] = 1.0

        me_cell = int(pos.agent_cell[me])
        for s in range(NUM_AGENTS):
            i = (me + s) % NUM_AGENTS                       # slot_agent(me, s)
            a_cell = int(pos.agent_cell[i])
            ared = bool(self.agent_is_red[i])
            q = g[N_GLOBAL + s * N_SLOT: N_GLOBAL + (s + 1) * N_SLOT]
            dghost = dpac = -1
            for j in range(NUM_AGENTS):
                if bool(self.agent_is_red[j]) == ared:
                    continue
                d = self._raw(a_cell, int(pos.agent_cell[j]))
                if d < 0:
                    continue
                if pos.is_pacman[j]:
                    if dpac < 0 or d < dpac:
                        dpac = d
                elif pos.scared[j] == 0:
                    if dghost < 0 or d < dghost:
                        dghost = d
            depth = int(self.trap_depth[a_cell])
            in_trap = bool(self.in_trap[a_cell])
            d_cross = self._d_cross(a_cell, ared, pos.is_pacman[i])
            q[0] = 1.0 if pos.is_pacman[i] else 0.0
            q[1] = min(int(pos.carrying[i]), 20) / 20.0
            q[2] = min(int(pos.scared[i]), 40) / 40.0
            q[3] = dnorm_scalar(d_cross)
            q[4] = dnorm_scalar(self._raw(me_cell, a_cell))
            q[5] = float(nf_half[not ared][a_cell])   # food this agent can eat
            q[6] = float(nc_half[not ared][a_cell])   # capsules this agent can eat
            q[7] = dnorm_scalar(dghost)
            q[8] = dnorm_scalar(dpac)
            q[9] = float(self.depth_n[a_cell])
            q[10] = 1.0 if in_trap else 0.0
            q[11] = self._trap_margin(pos, i, ared, a_cell) if in_trap else 0.0
            q[12] = 1.0 if a_cell == int(self.start_cells[i]) else 0.0
            q[13] = min(int(pos.returned[i]), 40) / 40.0
            q[14] = 0.0
            if pos.is_pacman[i]:
                left = max(0, min(pos.timeleft, 1200))
                k0 = (i - me + NUM_AGENTS) % NUM_AGENTS
                moves = ((left - 1 - k0) // NUM_AGENTS + 1) if k0 < left else 0
                tm = -10 if d_cross < 0 else moves - d_cross
                q[14] = max(-10, min(10, tm)) / 10.0
        if route is not None:
            out[BASE_INPUT_SIZE:] = route
        return out

    def encode_batch(self, items, out=None):
        """Encode several (pos, me, prev) triples into a (INPUT_SIZE, B) column matrix.

        Columns, not rows: nn_infer's forward reduces over the input axis, so `(input, B)` keeps
        that axis contiguous for both the single and batched shapes.

        This is a LOOP, deliberately. The encoder's cost is ~100 numpy dispatches per state on
        small arrays, and the per-plane work does not vectorise across states without gathering
        each state's own window indices anyway. What batching buys is on the NET side, and only
        at B >= 4 -- BLAS uses gemv at B=1 and switches to gemm at B>=2, which for this skinny
        shape is SLOWER until the batch is large (measured: 0.56x at B=2, 0.67x at B=3, 1.10x at
        B=4, 2.46x at B=16). So build batches from lockstep determinizations TIMES root
        candidates, never from determinizations alone.
        """
        b = len(items)
        if out is None or out.shape != (INPUT_SIZE, b):
            out = np.empty((INPUT_SIZE, b), np.float32)
        col = np.empty(INPUT_SIZE, np.float32)
        for j, (pos, me, prev) in enumerate(items):
            self.encode(pos, me, prev, out=col)
            out[:, j] = col
        return out

    def _raw(self, a, b):
        d = self.D[a, b]
        return -1 if d < 0 else int(d)

    def _nearest_raw(self, c, targets):
        if len(targets) == 0:
            return -1
        row = self.D[c, targets]
        row = row[row >= 0]
        return -1 if row.size == 0 else int(row.min())

    def _trap_margin(self, pos, i, ared, cell):
        """features.cpp feat_trap_margin, scaled by 5 as encode.cpp does.

            margin = min over ENEMY GHOSTS of danger-time to my door, minus (2*depth + 1)

        where danger-time is the ghost's scared timer if it shares my pocket, else
        max(distance-to-door, scared). Negative means an enemy can reach the door before I
        could get in and back out -- the same worst-case inequality my_team's trap oracle uses.
        INT_MAX (no enemy ghost at all) encodes as +5, i.e. fully safe.
        """
        door = int(self.nearest_exit[cell])
        if door < 0:
            return 1.0                       # (INT_MAX -> margin 5 -> q = 1.0)
        depth = int(self.trap_depth[cell])
        my_pocket = int(self.pocket_id[cell])
        min_time = None
        for j in range(NUM_AGENTS):
            if bool(self.agent_is_red[j]) == ared or pos.is_pacman[j]:
                continue
            jc = int(pos.agent_cell[j])
            scared = int(pos.scared[j])
            if my_pocket >= 0 and int(self.pocket_id[jc]) == my_pocket:
                t = scared
            else:
                d = self._raw(jc, door)
                t = max(0 if d < 0 else d, scared)
            min_time = t if min_time is None else min(min_time, t)
        if min_time is None:
            return 1.0
        m = min_time - (2 * depth + 1)
        return max(-5, min(5, m)) / 5.0

    def _d_cross(self, cell, ared, is_pac):
        """features.cpp feat_d_cross: target_red = is_pacman ? red : !red.

        A PACMAN is on enemy ground, so the crossing that matters is the way HOME. A GHOST is
        already home, so the crossing that matters is the way OVER. Using the own half in both
        cases makes every ghost read 0 and silently destroys the feature.
        """
        target_red = ared if is_pac else (not ared)
        d = (self.dist_to_red if target_red else self.dist_to_blue)[cell]
        return -1 if d < 0 else int(d)
