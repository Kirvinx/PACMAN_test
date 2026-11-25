"""Entity tokens for the attention net: deployment twin of train/nn/entity_tokens.py (the reference, which
sim/csrc/entity.cpp also matches). The result must be BIT-IDENTICAL to it: sim/tests/test_nn_tokens.py.

Layout and features are documented in train/nn/entity_tokens.py. 20 tokens x 24 features, canonical view.

Built with plain Python numbers and one final array, because a NumPy scalar read or write costs about 100 ns
to 1 us and this runs for every evaluation. Every feature is computed in double and rounded once to float32 by
that final array, as in the reference. What depends only on the maze is precomputed; what depends on the food
is memoised per food layout, and within that per agent cell (food changes rarely inside a search).
"""
import numpy as np

N_AGENT, N_MOVE, N_CAPSULE, N_FOOD, N_HOME = 4, 5, 4, 6, 1
N_TOKENS = N_AGENT + N_MOVE + N_CAPSULE + N_FOOD + N_HOME
N_FEATURES = 24
N_TYPES = 5
TOKEN_TYPES = (0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4)
DT_NONE = 255
DIST_CAP = 80
DEPTH_CAP = 80
NORTH, SOUTH, EAST, WEST, STOP = 0, 1, 2, 3, 4
_DELTA = ((0, 1), (0, -1), (1, 0), (-1, 0), (0, 0))
# view index -> engine action (encode.hpp view_action; an involution)
_VIEW = {True: (NORTH, SOUTH, EAST, WEST, STOP), False: (SOUTH, NORTH, WEST, EAST, STOP)}
_MEMO_LIMIT = 200000


def _delta(d1, d0):
    if d1 < 0 or d0 < 0:
        return 0.0
    d = d1 - d0
    return (-2 if d < -2 else 2 if d > 2 else d) / 2.0


class _FoodEntry(object):
    """What depends only on one team's view of one food layout."""
    __slots__ = ("cells", "nearest", "near", "order")

    def __init__(self, ctx, cells):
        self.cells = cells                  # enemy-half food cells, ascending id (array)
        self.order = {}                     # my cell -> the 6 food targets
        if len(cells) == 0:
            self.nearest = [-1] * ctx.n
            self.near = {}
            return
        sub = ctx.D[:, cells]
        best = np.where(sub < 0, 1 << 30, sub).min(1)
        self.nearest = np.where(best >= 1 << 30, -1, best).tolist()
        counts = ((sub[cells] >= 0) & (sub[cells] <= 3)).sum(1) - 1
        self.near = dict(zip(cells.tolist(), (np.minimum(counts, 10) / 10.0).tolist()))


class TokenContext(object):
    """Everything fixed for one maze, read from the encoder's context (same cell ids)."""

    def __init__(self, enc):
        self.W, self.H, self.n = enc.W, enc.H, enc.n
        if len(enc.capsule_cells) > N_CAPSULE:
            raise ValueError("more than %d capsules in the layout" % N_CAPSULE)
        self.capsule_cells = [int(c) for c in enc.capsule_cells]
        self.start_cells = [int(c) for c in enc.start_cells]
        self.agent_is_red = [bool(r) for r in enc.agent_is_red]
        self.D = np.asarray(enc.D, np.int64)
        self.Di = self.D.tolist()
        xy = np.asarray(enc.xy, np.int64)
        grid = np.full((self.W, self.H), -1, np.int64)
        grid[xy[:, 0], xy[:, 1]] = np.arange(self.n)
        red_half = xy[:, 0] < self.W // 2
        self.red_half = red_half.tolist()
        # distance normalisation as a table: DN[-1] (unreachable) is the last entry, 1.0
        top = int(self.D.max()) + 1
        self.DN = [min(d, DIST_CAP) / float(DIST_CAP) for d in range(top)] + [1.0]
        self.halfd = {}
        for red in (True, False):
            tgt = np.flatnonzero(red_half == red)
            sub = self.D[:, tgt]
            best = np.where(sub < 0, 1 << 30, sub).min(1)
            self.halfd[red] = np.where(best >= 1 << 30, -1, best).tolist()
        # neighbour per engine action, -1 for a wall
        nbr = np.full((self.n, 5), -1, np.int64)
        for a, (dx, dy) in enumerate(_DELTA):
            x, y = xy[:, 0] + dx, xy[:, 1] + dy
            ok = (x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)
            nbr[ok, a] = grid[x[ok], y[ok]]
        self.nbr = nbr.tolist()
        degree = (nbr[:, :4] >= 0).sum(1) / 4.0
        depth = np.asarray(enc.trap_depth, np.int64)
        depth_n = np.where(depth <= 0, 0.0, np.log1p(np.minimum(np.maximum(depth, 0), DEPTH_CAP))
                           / np.log1p(float(DEPTH_CAP)))
        in_trap = np.asarray(enc.in_trap, bool)
        # the per-cell columns of the common block: 0 x, 1 y | 6 my half, 7 depth, 8 trap, 9 to my half, 10 degree
        self.head, self.tail = {}, {}
        wd, hd = float(max(self.W - 1, 1)), float(max(self.H - 1, 1))
        for red in (True, False):
            head, tail = [], []
            half = self.halfd[red]
            for c in range(self.n):
                x, y = int(xy[c, 0]), int(xy[c, 1])
                if not red:
                    x, y = self.W - 1 - x, self.H - 1 - y
                head.append((x / wd, y / hd))
                mine = self.red_half[c] == red
                tail.append((1.0 if mine else 0.0, float(depth_n[c]), 1.0 if in_trap[c] else 0.0,
                             self.DN[half[c]], float(degree[c])))
            self.head[red], self.tail[red] = head, tail
        # my nearest home-border cell per (team, cell); -1 if none is reachable
        mid = self.W // 2
        self.home = {}
        for red in (True, False):
            bc = np.flatnonzero(xy[:, 0] == (mid - 1 if red else mid))
            homes = [-1] * self.n
            if len(bc):
                sub = np.where(self.D[:, bc] < 0, 1 << 30, self.D[:, bc])
                first = sub.argmin(1)                 # first minimum = smallest cell id: bc is ascending
                for c in range(self.n):
                    if sub[c, first[c]] < 1 << 30:
                        homes[c] = int(bc[first[c]])
            self.home[red] = homes
        self._food = {}
        self._half_mask = {red: red_half == red for red in (True, False)}
        self._dtok = {}

    def food_entry(self, food, red):
        key = (food.tobytes(), red)
        e = self._food.get(key)
        if e is None:
            if len(self._food) >= 4096:
                self._food.clear()
            e = _FoodEntry(self, np.flatnonzero(food & ~self._half_mask[red]))
            self._food[key] = e
        return e

    def targets(self, entry, mc):
        """The 6 food targets from cell mc: (cell, feature 11, feature 12), nearest first, ties by cell id."""
        t = entry.order.get(mc)
        if t is None:
            cells = entry.cells
            t = []
            if len(cells):
                d = self.D[mc, cells]
                d = np.where(d < 0, 1 << 30, d)
                for r, o in enumerate(np.lexsort((cells, d))[:N_FOOD].tolist()):
                    c = int(cells[o])
                    t.append((c, r / 5.0, entry.near[c]))
            entry.order[mc] = t
        return t

    def dtok(self, tcell):
        """(20, 20) uint8 maze distances between the tokens' cells, 255 for unreachable or masked; memoised."""
        v = self._dtok.get(tcell)
        if v is None:
            if len(self._dtok) >= _MEMO_LIMIT:
                self._dtok.clear()
            t = np.asarray(tcell, np.int64)
            sub = self.D[t[:, None], t[None, :]]
            v = np.where(sub < 0, DT_NONE, np.minimum(sub, DT_NONE - 1)).astype(np.uint8)
            bad = t < 0
            v[bad, :] = DT_NONE
            v[:, bad] = DT_NONE
            v.flags.writeable = False
            self._dtok[tcell] = v
        return v

    def build_valid(self, pos, me):
        """Tokens of agent `me` at Position `pos`, valid ones only: (flat list of n * 24 floats, their cells, their
        slots, how many of each of the 5 types). Masked tokens are simply absent; slots stay in ascending order."""
        lists = pos.lists
        if lists is not None:
            cells, pac, scared, carry, ret = lists
        else:
            cells = pos.agent_cell.tolist()
            pac = pos.is_pacman.tolist()
            scared = pos.scared.tolist()
            carry = pos.carrying.tolist()
            ret = pos.returned.tolist()
        red = self.agent_is_red[me]
        Di, DN = self.Di, self.DN
        mc = cells[me]
        s0, s1, s2, s3 = me, (me + 1) % 4, (me + 2) % 4, (me + 3) % 4
        slots = (s0, s1, s2, s3)
        dm, de1, dmt, de3 = Di[cells[s0]], Di[cells[s1]], Di[cells[s2]], Di[cells[s3]]   # row per slot's agent
        halfd = self.halfd[red]
        head, tail = self.head[red], self.tail[red]
        ego = (1.0 if pac[me] else 0.0, (carry[me] if carry[me] < 20 else 20) / 20.0,
               (scared[me] if scared[me] < 40 else 40) / 40.0)
        out = []
        tcell = []
        slots_valid = [0, 1, 2, 3]
        left = pos.timeleft
        left = 0 if left < 0 else 1200 if left > 1200 else left

        def row(c, specific):
            h = head[c]
            t = tail[c]
            out.extend((h[0], h[1], DN[dm[c]], DN[de1[c]], DN[dmt[c]], DN[de3[c]],
                        t[0], t[1], t[2], t[3], t[4]))
            out.extend(specific)
            out.extend(ego)

        # ---- agents
        for s, i in enumerate(slots):
            c = cells[i]
            tcell.append(c)
            ared = self.agent_is_red[i]
            dh = self.halfd[ared][c]
            margin = 0.0
            if pac[i]:
                k0 = (i - me) % 4
                moves = (left - 1 - k0) // 4 + 1 if k0 < left else 0
                tm = -10 if dh < 0 else moves - dh
                margin = (-10 if tm < -10 else 10 if tm > 10 else tm) / 10.0
            sc, ca, re = scared[i], carry[i], ret[i]
            row(c, (1.0 if pac[i] else 0.0, (sc if sc < 40 else 40) / 40.0, (ca if ca < 20 else 20) / 20.0,
                    (re if re < 40 else 40) / 40.0, 1.0 if ared != red else 0.0,
                    1.0 if c == self.start_cells[i] else 0.0, DN[dh], margin,
                    1.0 if s == 2 else 0.0, 1.0 if s == 0 else 0.0))
        # ---- moves, view order
        entry = self.food_entry(pos.food, red)
        nearest = entry.nearest
        red_half = self.red_half
        capsule = pos.capsule
        e_next, e_last = cells[s1], cells[s3]
        d_next, d_last = Di[e_next], Di[e_last]
        my_dh, my_df = halfd[mc], nearest[mc]
        d0_next, d0_last = d_next[mc], d_last[mc]
        nbr = self.nbr[mc]
        enemy_cells = (cells[s1], cells[s3])
        near = entry.near
        for v, a in enumerate(_VIEW[red]):
            nc = mc if a == STOP else nbr[a]
            if nc < 0:
                continue
            tcell.append(nc)
            slots_valid.append(4 + v)
            mine = red_half[nc] == red
            row(nc, (1.0, 1.0 if a == STOP else 0.0, 1.0 if nc in near else 0.0,
                     1.0 if (not mine and capsule[nc]) else 0.0,
                     _delta(d_next[nc], d0_next), _delta(d_last[nc], d0_last), _delta(halfd[nc], my_dh),
                     _delta(nearest[nc], my_df), 1.0 if nc in enemy_cells else 0.0, 1.0 if mine else 0.0))
        # ---- capsules, layout order (an absent or unused slot stays masked)
        for j in range(N_CAPSULE):
            c = self.capsule_cells[j] if j < len(self.capsule_cells) else -1
            if c < 0 or not capsule[c]:
                continue
            tcell.append(c)
            slots_valid.append(9 + j)
            mine = red_half[c] == red
            row(c, (0.0 if mine else 1.0, 1.0 if mine else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        # ---- food targets
        targets = self.targets(entry, mc)
        for r, (c, f11, f12) in enumerate(targets):
            tcell.append(c)
            slots_valid.append(13 + r)
            row(c, (f11, f12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        # ---- home target
        c = self.home[red][mc]
        if c >= 0:
            tcell.append(c)
            slots_valid.append(19)
            row(c, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        n = len(slots_valid)
        nm = sum(1 for k in slots_valid if 4 <= k < 9)
        nc = sum(1 for k in slots_valid if 9 <= k < 13)
        nf = len(targets)
        return out, tcell, tuple(slots_valid), (4, nm, nc, nf, n - 4 - nm - nc - nf)

    def tokens(self, pos, me):
        """The reference's output: feats (20, 24) float32, mask (20,) bool, dtok (20, 20) uint8, tcell (20,)."""
        rows, cells, valid, _counts = self.build_valid(pos, me)
        feats = np.zeros((N_TOKENS, N_FEATURES), np.float32)
        feats[list(valid)] = np.array(rows, np.float32).reshape(len(valid), N_FEATURES)
        t = [-1] * N_TOKENS
        for k, c in zip(valid, cells):
            t[k] = c
        return feats, np.asarray(t, np.int64) >= 0, self.dtok(tuple(t)), np.asarray(t, np.int64)
