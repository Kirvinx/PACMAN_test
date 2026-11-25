"""The net's first layer, W1 x + b1, without building x or running the full dense matmul.

W1 is the largest cost of the net: NumPy cannot skip zeros in `W1 @ x`, and a gather of the nonzero columns copies
too much to win. But x has a structure a general kernel cannot see, so the sum splits into four kinds of terms:

    kind          inputs                                               how
    slow          window planes 0-4, 9-11, 14, 15, 18 (x2),            memoised: they depend only on (window, team,
                  coarse planes 0, 1, 5, 7, 8                          centre cell, food, capsules), hit rate > 90%
    per cell      coarse plane 6                                       memoised on (team, my cell)
    one-hot       window planes 5, 6, 7, 8, 12, 13 (x2),               at most a few nonzero cells: add those columns
                  coarse planes 2, 3, 4                                (memoised per cell for the coarse bins)
    dense         window planes 16, 17 (x2), scalars, route            a normal matmul over 425 of the 4556 columns

Same math as nn_encoder.encode + Net.forward; only the order of the float32 additions changes, so results agree
within rounding (sim/tests/test_first_layer.py, which recovers x exactly by using an identity matrix as W1).
"""
import numpy as np

from supplementary_materials import nn_encoder as NE

WIN_AREA = NE.WIN * NE.WIN
_LAYOUT_LIMIT = 4096     # food and capsule layouts seen; a game has at most a few hundred
NBINS = NE.COARSE_W * NE.COARSE_H
WIN_SLOW = (0, 1, 2, 3, 4, 9, 10, 11, 14, 15, 18)
WIN_ONE_HOT = (5, 6, 7, 8, 12, 13)
WIN_DENSE = (16, 17)
COARSE_SLOW = (0, 1, 5, 7, 8)
_MEMO_LIMIT = 60000      # vectors over all memos: ~120 MB at hidden 512, well inside the contest's memory


def _plane(k, p):
    return (k * NE.WIN_PLANES + p) * WIN_AREA


def _win_cols(k, planes):
    return np.concatenate([np.arange(_plane(k, p), _plane(k, p) + WIN_AREA) for p in planes])


def _coarse_cols(planes):
    return np.concatenate([np.arange(NE.WINDOWS_SIZE + p * NBINS, NE.WINDOWS_SIZE + (p + 1) * NBINS) for p in planes])


class _FoodInfo(object):
    """One team-independent view of a food or capsule layout: what the scalars and slow planes read."""
    __slots__ = ("on", "near", "near_list", "count")

    def __init__(self, ctx, mask, kind):
        self.on = {True: mask & ctx.red_half, False: mask & ~ctx.red_half}
        self.near = {h: ctx._mask_field(self.on[h], kind) for h in (True, False)}
        self.near_list = {h: self.near[h].tolist() for h in (True, False)}
        self.count = {h: int(self.on[h].sum()) for h in (True, False)}


class FirstLayer(object):
    def __init__(self, ctx, W1, b1):
        self.ctx = ctx
        self.b1 = b1
        self.W1 = W1
        self.hidden = W1.shape[0]
        # dense block: window planes 16, 17 per window, scalars, route
        self.o_scalars = 4 * WIN_AREA
        self.o_route = self.o_scalars + NE.N_SCALARS
        dense = np.concatenate([_win_cols(0, WIN_DENSE), _win_cols(1, WIN_DENSE),
                                np.arange(NE.WINDOWS_SIZE + NE.COARSE_SIZE, NE.INPUT_SIZE)])
        self.W_dense = W1[:, dense].copy()
        self._xd = np.zeros(len(dense), np.float32)
        # one-hot window columns as rows: Wt[k, p, flat] = column of window k, plane WIN_ONE_HOT[p]
        cols = np.concatenate([_win_cols(k, WIN_ONE_HOT) for k in (0, 1)])
        self.Wt = W1[:, cols].T.copy()
        self.W_slow = [W1[:, _win_cols(k, WIN_SLOW)].copy() for k in (0, 1)]
        self.W_coarse_slow = W1[:, _coarse_cols(COARSE_SLOW)].copy()
        self.W_coarse6 = W1[:, _coarse_cols((6,))].copy()
        self._slow = ({}, {})
        self._cslow = {}
        self._c6 = {}
        self._cell = {}                  # (plane, team, cell) -> first-layer vector of that cell's coarse bins
        self._ids = {}                   # layout bytes -> small int
        self._info = {}                  # (kind, id) -> _FoodInfo
        # per-cell lookups as plain Python data
        self.xs, self.ys = ctx.xy[:, 0].tolist(), ctx.xy[:, 1].tolist()
        self.Di = np.asarray(ctx.D, np.int64).tolist()
        self.red_team = [bool(r) for r in ctx.agent_is_red]
        self.enemies = {red: tuple(j for j in range(4) if self.red_team[j] != red) for red in (True, False)}
        self.start = [int(c) for c in ctx.start_cells]
        self.trap_depth = ctx.trap_depth.tolist()
        self.in_trap = ctx.in_trap.tolist()
        self.depth_n = ctx.depth_n.tolist()
        self.pocket = ctx.pocket_id.tolist()
        self.exit = ctx.nearest_exit.tolist()
        self.to_half = {True: np.where(ctx.dist_to_red < 0, -1, ctx.dist_to_red).astype(np.int64).tolist(),
                        False: np.where(ctx.dist_to_blue < 0, -1, ctx.dist_to_blue).astype(np.int64).tolist()}
        self.total_food = ctx.total_food
        self.g12 = min(ctx.total_food, 100) / 100.0
        self.need = (ctx.total_food - 2 * NE.MIN_FOOD + 1) // 2
        self.DN = [min(d, NE.DIST_CAP) / float(NE.DIST_CAP) for d in range(int(np.max(ctx.D)) + 1)] + [1.0]
        # dnorm with one more column, 1.0, which is what a wall cell reads in a window's distance plane
        self.dn_ext = np.concatenate([ctx.dnorm_D, np.ones((ctx.n, 1), np.float32)], axis=1)
        self._flat = {}                  # (team, centre) -> window cells in input order, wall = n
        self._cell_bins = {}
        for red in (True, False):
            bins, cids, _tot = ctx._members[red]
            per = [[] for _ in range(ctx.n)]
            for b, c in zip(bins.tolist(), cids.tolist()):
                per[c].append(b)
            self._cell_bins[red] = per
        self._ones = np.ones(WIN_AREA, np.float32)

    def clear_layout_memos(self):
        """Everything keyed on a layout id goes together, ids included, so no id can outlive its entries. What
        depends only on the maze stays."""
        self._slow[0].clear()
        self._slow[1].clear()
        self._cslow.clear()
        self._ids.clear()
        self._info.clear()
        self.ctx.reset_cache()

    # ---- memo keys
    def _layout_id(self, mask):
        b = mask.tobytes()
        i = self._ids.get(b)
        if i is None:
            i = self._ids[b] = len(self._ids)
        return i

    def _layout(self, kind, mask, i):
        info = self._info.get((kind, i))
        if info is None:
            info = self._info[(kind, i)] = _FoodInfo(self.ctx, mask, kind)
        return info

    # ---- the memoised terms
    def _window_slow(self, k, red, cc, food, cap):
        """W_slow[k] @ (the slow planes of window k at centre cc)."""
        ctx = self.ctx
        win, valid, wi, walls, centre_dist, depth, home, half_dist = ctx._windows[red][cc]
        x = np.empty((len(WIN_SLOW), NE.WIN, NE.WIN), np.float32)
        x[0] = walls
        x[1] = (food.on[not red][wi] & valid).T
        x[2] = (food.on[red][wi] & valid).T
        x[3] = (cap.on[not red][wi] & valid).T
        x[4] = (cap.on[red][wi] & valid).T
        x[5] = centre_dist
        x[6] = depth
        x[7] = home
        x[8] = np.where(valid, food.near[not red][wi], 1.0).T
        x[9] = half_dist
        x[10] = np.where(valid, cap.near[not red][wi], 1.0).T
        return self.W_slow[k] @ x.ravel()

    def _coarse_slow(self, red, food, cap):
        """Food, capsule and wall densities and trap depth: nothing here reads an agent."""
        ctx = self.ctx
        bins, cids, _tot = ctx._members[red]
        has_tot, _has_free, safe_tot, _safe_free, walls, depth = ctx._coarse_static[red]
        x = np.empty((5, NBINS), np.float32)
        for p, src in enumerate((food.on[not red], food.on[red], cap.on[True] | cap.on[False])):
            acc = np.bincount(bins, weights=src[cids].astype(np.float32), minlength=NBINS).astype(np.float32)
            x[p] = np.where(has_tot, acc / safe_tot, 0.0)
        x[3], x[4] = walls, depth
        return self.W_coarse_slow @ x.ravel()

    def _coarse_me(self, red, mc):
        ctx = self.ctx
        bins, cids, _tot = ctx._members[red]
        _t, has_free, _st, safe_free, _w, _d = ctx._coarse_static[red]
        sums = np.bincount(bins, weights=ctx.dnorm_D[mc][cids], minlength=NBINS).astype(np.float32)
        return self.W_coarse6 @ np.where(has_free, sums / safe_free, 1.0).astype(np.float32)

    def _coarse_cell(self, plane, red, cell):
        """First-layer vector of one occupied cell in a coarse occupancy plane."""
        key = (plane, red, cell)
        v = self._cell.get(key)
        if v is None:
            safe_tot = self.ctx._coarse_static[red][2]
            v = np.zeros(self.hidden, np.float32)
            base = NE.WINDOWS_SIZE + plane * NBINS
            for b in self._cell_bins[red][cell]:
                v += self.W1[:, base + b] / safe_tot[b]
            self._cell[key] = v
        return v

    def _flat_cells(self, red, cc):
        key = (red, cc)
        v = self._flat.get(key)
        if v is None:
            win = self.ctx._windows[red][cc][0]
            v = np.where(win < 0, self.ctx.n, win).T.ravel()
            self._flat[key] = v
        return v

    def _field(self, targets, flat):
        """Window plane of dnorm(nearest target): targets are enemy cells, at most two."""
        if not targets:
            return self._ones
        row = self.dn_ext[targets[0]][flat]
        if len(targets) == 2:
            row = np.minimum(row, self.dn_ext[targets[1]][flat])
        return row

    # ---- the whole layer
    def compute(self, pos, me, prev, route=None):
        """W1 @ encode(pos, me, prev, route=route) + b1 (float32, hidden,)."""
        if len(self._slow[0]) + len(self._slow[1]) + len(self._cslow) >= _MEMO_LIMIT or len(self._ids) >= _LAYOUT_LIMIT:
            self.clear_layout_memos()
        lists = pos.lists
        if lists is not None:
            cells, pac, scared, carry, ret = lists
        else:
            cells = pos.agent_cell.tolist()
            pac = pos.is_pacman.tolist()
            scared = pos.scared.tolist()
            carry = pos.carrying.tolist()
            ret = pos.returned.tolist()
        red = self.red_team[me]
        mate = (me + 2) % 4
        mc, mt = cells[me], cells[mate]
        fid = self._layout_id(pos.food)
        cid = self._layout_id(pos.capsule)
        food = self._info.get(("food", fid)) or self._layout("food", pos.food, fid)
        cap = self._info.get(("capsule", cid)) or self._layout("capsule", pos.capsule, cid)
        # ---- memoised terms
        s0, s1 = self._slow
        key = (red, mc, fid, cid)
        a = s0.get(key)
        if a is None:
            a = s0[key] = self._window_slow(0, red, mc, food, cap)
        key = (red, mt, fid, cid)
        b = s1.get(key)
        if b is None:
            b = s1[key] = self._window_slow(1, red, mt, food, cap)
        key = (red, fid, cid)
        c = self._cslow.get(key)
        if c is None:
            c = self._cslow[key] = self._coarse_slow(red, food, cap)
        key = (red, mc)
        d = self._c6.get(key)
        if d is None:
            d = self._c6[key] = self._coarse_me(red, mc)
        # ---- enemies: the first ghost and the first pacman on a cell count (encoder eg_cell / ep_cell)
        e0, e1 = self.enemies[red]
        c0, c1 = cells[e0], cells[e1]
        p0, p1 = pac[e0], pac[e1]
        ghosts, pacs = [], []            # (cell, agent), first of a cell only
        if p0:
            pacs.append((c0, e0))
        else:
            ghosts.append((c0, e0))
        if p1:
            if not (p0 and c1 == c0):
                pacs.append((c1, e1))
        elif p0 or c1 != c0:
            ghosts.append((c1, e1))
        # ---- dense block
        xd = self._xd
        hard = [g[0] for g in ghosts if scared[g[1]] == 0]
        hunted = [p[0] for p in pacs]
        # a second ghost on the same cell is dropped above, but counts for the distance field if the first is scared
        if not p0 and not p1 and c0 == c1 and scared[e0] != 0 and scared[e1] == 0:
            hard = [c1]
        f0, f1 = self._flat_cells(red, mc), self._flat_cells(red, mt)
        xd[0:81] = self._field(hard, f0)
        xd[81:162] = self._field(hunted, f0)
        xd[162:243] = self._field(hard, f1)
        xd[243:324] = self._field(hunted, f1)
        xd[self.o_scalars:self.o_route] = self._scalars(cells, pac, scared, carry, ret, me, mate, red, food, cap, pos)
        if route is not None:
            xd[self.o_route:] = route
        else:
            xd[self.o_route:] = 0.0
        h = self.W_dense @ xd
        h += self.b1
        h += a
        h += b
        h += c
        h += d
        # ---- one-hot windows
        xs, ys = self.xs, self.ys
        Wt = self.Wt
        for k, centre, other in ((0, me, mate), (1, mate, me)):
            cc = cells[centre]
            cx, cy = xs[cc], ys[cc]
            base = k * len(WIN_ONE_HOT) * WIN_AREA
            sign = 1 if red else -1

            def at(cell):
                dx = (xs[cell] - cx) * sign + 4
                dy = (ys[cell] - cy) * sign + 4
                return dy * 9 + dx if 0 <= dx < 9 and 0 <= dy < 9 else -1
            o = at(cells[other])
            if o >= 0:
                h += Wt[base + o]                       # plane 5: the other centre agent
            for cell, j in ghosts:
                o = at(cell)
                if o >= 0:
                    if scared[j] == 0:
                        h += Wt[base + 81 + o]          # plane 6: enemy ghost
                    else:                               # plane 7: scared enemy ghost
                        h += ((scared[j] if scared[j] < 40 else 40) / 40.0) * Wt[base + 162 + o]
            for cell, j in pacs:
                o = at(cell)
                if o >= 0:                              # plane 8: enemy pacman, by what it carries
                    h += (0.5 + 0.5 * ((carry[j] if carry[j] < 20 else 20) / 20.0)) * Wt[base + 243 + o]
            hist = prev[centre]
            if hist[0] >= 0 and hist[1] >= 0:
                g = self.ctx.grid[hist[0], hist[1]]
                if g >= 0:
                    o = at(int(g))
                    if o >= 0:
                        h += Wt[base + 324 + o]         # plane 12: where the centre agent stood
            if hist[2] >= 0 and hist[3] >= 0:
                g = self.ctx.grid[hist[2], hist[3]]
                if g >= 0:
                    o = at(int(g))
                    if o >= 0:
                        h += Wt[base + 405 + o]         # plane 13: and before that
        # ---- one-hot coarse occupancy: plane 2 mine, 3 enemy ghost, 4 enemy pacman (per cell, not per agent)
        cell = self._coarse_cell
        h += cell(2, red, mc)
        if mt != mc:
            h += cell(2, red, mt)
        for g in ghosts:
            h += cell(3, red, g[0])
        for p in pacs:
            h += cell(4, red, p[0])
        return h

    def _scalars(self, cells, pac, scared, carry, ret, me, mate, red, food, cap, pos):
        """nn_encoder.encode's scalar block, as one list. Same values: each is computed in double as there."""
        team = self.red_team
        ret_mine = ret_theirs = 0
        mine_scared = theirs_scared = False
        for j in range(4):
            if team[j] == red:
                ret_mine += ret[j]
                mine_scared = mine_scared or scared[j] > 0
            else:
                ret_theirs += ret[j]
                theirs_scared = theirs_scared or scared[j] > 0
        need = self.need
        z = pos.score if red else -pos.score
        left = pos.timeleft
        left = 0 if left < 0 else 1200 if left > 1200 else left
        first = 1.0 if me < mate else 0.0
        fm, ft = food.count[red], food.count[not red]
        cm, ct = cap.count[red], cap.count[not red]
        dm, dt = need - ret_mine, need - ret_theirs
        out = [(-40 if z < -40 else 40 if z > 40 else z) / 40.0, left / 1200.0, first, 1.0 - first,
               (fm if fm < 40 else 40) / 40.0, (ft if ft < 40 else 40) / 40.0,
               (0 if dm < 0 else 40 if dm > 40 else dm) / 40.0, (0 if dt < 0 else 40 if dt > 40 else dt) / 40.0,
               (cm if cm < 2 else 2) / 2.0, (ct if ct < 2 else 2) / 2.0,
               1.0 if mine_scared else 0.0, 1.0 if theirs_scared else 0.0, self.g12, 1.0]
        Di, DN = self.Di, self.DN
        me_row = Di[cells[me]]
        for s in range(4):
            i = (me + s) % 4
            c = cells[i]
            ared = team[i]
            row = Di[c]
            dghost = dpac = -1
            for j in range(4):
                if team[j] == ared:
                    continue
                d = row[cells[j]]
                if d < 0:
                    continue
                if pac[j]:
                    if dpac < 0 or d < dpac:
                        dpac = d
                elif scared[j] == 0:
                    if dghost < 0 or d < dghost:
                        dghost = d
            trapped = self.in_trap[c]
            d_cross = self.to_half[ared if pac[i] else not ared][c]
            margin = 0.0
            if pac[i]:
                k0 = (i - me) % 4
                moves = ((left - 1 - k0) // 4 + 1) if k0 < left else 0
                tm = -10 if d_cross < 0 else moves - d_cross
                margin = (-10 if tm < -10 else 10 if tm > 10 else tm) / 10.0
            sc, ca, re = scared[i], carry[i], ret[i]
            out += (1.0 if pac[i] else 0.0, (ca if ca < 20 else 20) / 20.0, (sc if sc < 40 else 40) / 40.0,
                    DN[d_cross], DN[me_row[c]], food.near_list[not ared][c], cap.near_list[not ared][c],
                    DN[dghost], DN[dpac], self.depth_n[c], 1.0 if trapped else 0.0,
                    self._trap_margin(cells, pac, scared, ared, c) if trapped else 0.0,
                    1.0 if c == self.start[i] else 0.0, (re if re < 40 else 40) / 40.0, margin)
        return out

    def _trap_margin(self, cells, pac, scared, ared, cell):
        """nn_encoder._trap_margin on plain lists."""
        door = self.exit[cell]
        if door < 0:
            return 1.0
        depth = self.trap_depth[cell]
        pocket = self.pocket[cell]
        best = None
        team = self.red_team
        for j in range(4):
            if team[j] == ared or pac[j]:
                continue
            jc = cells[j]
            s = scared[j]
            if pocket >= 0 and self.pocket[jc] == pocket:
                t = s
            else:
                d = self.Di[jc][door]
                t = max(0 if d < 0 else d, s)
            best = t if best is None or t < best else best
        if best is None:
            return 1.0
        m = best - (2 * depth + 1)
        return (-5 if m < -5 else 5 if m > 5 else m) / 5.0
