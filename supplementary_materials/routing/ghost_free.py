"""Deterministic, ghost-free two-agent collection planner (Python 3.8, stdlib only).

Experimental reference, not a neural feature or production agent. `needed` is
ADDITIONAL food to bank. Slot 0 moves at relative plies 0,4,...; slot 1 at 2,6,... .
`finish_ply` counts elapsed engine plies (the first move finishes at ply 1).
No captures/scared movement/capsule effects are modeled. Banking occurs on entry
home; food touched along connecting paths counts, once, for the actual collector.
"""
from collections import deque
from dataclasses import dataclass
from heapq import nsmallest
from typing import Optional, Tuple

INF = 10 ** 9


class Maze:
    def __init__(self, rows, red=True, topology=None, distances=None, distance_cells=None, distancer=None):
        self.rows = tuple(rows)
        self.height, self.width = len(rows), len(rows[0])
        if any(len(r) != self.width for r in rows):
            raise ValueError('maze rows must have equal widths')
        self.red = red
        def key(p):
            return p if red else (self.width-1-p[0], self.height-1-p[1])
        self.cells = tuple(sorted(((x, self.height-1-y) for y, row in enumerate(rows)
                                   for x, ch in enumerate(row) if ch != '%'), key=key))
        self.index = {p: i for i, p in enumerate(self.cells)}
        self.home = tuple((x < self.width//2) == red for x, y in self.cells)
        if topology is None:
            self.adj = tuple(tuple(sorted(self.index[q] for q in ((x+1,y),(x-1,y),(x,y+1),(x,y-1))
                                          if q in self.index)) for x, y in self.cells)
            self.corridors = frozenset(c for c,nbs in enumerate(self.adj) if len(nbs) == 2)
        else:
            if set(topology.legal_positions) != set(self.cells):
                raise ValueError('topology belongs to a different maze')
            self.adj = tuple(tuple(sorted(self.index[q] for q in topology.neighbors[pos])) for pos in self.cells)
            self.corridors = frozenset(self.index[pos] for pos in topology.corridor_nodes)
        # Pure dead-end chains, ordered mouth -> tip, excluding the junction.
        # Reuse supplied topology categories/adjacency; no all-pairs work here.
        tips = (sorted(self.index[pos] for pos in topology.dead_end_nodes)
                if topology is not None else [c for c,ns in enumerate(self.adj) if len(ns)==1])
        branches = set()
        for tip in tips:
            chain, previous, current = [tip], tip, self.adj[tip][0]
            while len(self.adj[current]) == 2:
                chain.append(current)
                previous, current = current, next(n for n in self.adj[current] if n != previous)
            if len(self.adj[current]) >= 3 and not any(self.home[c] for c in chain):
                branches.add(tuple(reversed(chain)))
        self.dead_end_branches = tuple(sorted(branches))
        self.dist = []
        if distancer is not None:
            if distances is not None:
                raise ValueError('provide either a distancer or a distance matrix')
            if not distancer.is_ready_for_maze_distance():
                raise ValueError('engine maze distances are not ready; refusing Manhattan fallback')
            n = len(self.cells)
            # The stock Distancer's shared immutable lookup, already populated by
            # CaptureAgent.register_initial_state. Materialize fast native rows,
            # not another graph search and not per-lookup wrapper calls in planning.
            cached = distancer._distances
            for a in self.cells:
                values = (cached[(a,b)] for b in self.cells)
                self.dist.append(tuple(v if 0 <= v < n else INF for v in values))
        elif distances is not None:
            if distance_cells is None:
                raise ValueError('cached distances require their cell ordering')
            source_index = {tuple(map(int, pos)): i for i,pos in enumerate(distance_cells)}
            if set(source_index) != set(self.cells) or len(source_index) != len(distance_cells):
                raise ValueError('distance coordinates do not match maze')
            order = [source_index[pos] for pos in self.cells]
            # Reorder/cast a dense encoder matrix in bulk before making native rows.
            # Avoid Python scalar indexing/conversion at every matrix entry.
            n = len(self.cells)
            if getattr(distances, 'ndim', None) == 2 and hasattr(distances, 'take'):
                if distances.shape != (n,n):
                    raise ValueError('distance matrix has wrong dimensions')
                source = distances.take(order, axis=0).take(order, axis=1)
                source[(source < 0) | (source >= n)] = INF
                self.dist = list(map(tuple, source.astype('int32').tolist()))
            else:
                source = distances.tolist() if hasattr(distances, 'tolist') else distances
                if len(source) != n or any(len(row) != n for row in source):
                    raise ValueError('distance matrix has wrong dimensions')
                for i in order:
                    self.dist.append(tuple(int(source[i][j]) if 0 <= source[i][j] < n else INF for j in order))
            if any(self.dist[i][i] != 0 or any(self.dist[i][j] != 1 for j in self.adj[i]) for i in range(n)):
                raise ValueError('cached distances disagree with maze adjacency')
        else:
            for start in range(len(self.cells)):
                d = [INF] * len(self.cells); d[start] = 0
                todo = deque([start])
                while todo:
                    c = todo.popleft()
                    for n in self.adj[c]:
                        if d[n] == INF:
                            d[n] = d[c]+1; todo.append(n)
                self.dist.append(tuple(d))
        homes = [c for c, yes in enumerate(self.home) if yes]
        if not homes:
            raise ValueError('maze has no home cells')
        self.exit = tuple(min(homes, key=lambda h: (self.dist[c][h], h)) for c in range(len(self.cells)))
        self.home_dist = tuple(self.dist[c][self.exit[c]] for c in range(len(self.cells)))
        self._paths = {}

    @classmethod
    def from_distancer(cls, walls, distancer, red=True, topology=None):
        """Use the stock CaptureAgent's already-prepared distance cache."""
        rows = [''.join('%' if walls[x][y] else ' ' for x in range(walls.width))
                for y in range(walls.height-1,-1,-1)]
        return cls(rows, red=red, topology=topology, distancer=distancer)

    @classmethod
    def from_context(cls, ctx, red=True, topology=None):
        """Reuse an existing nn_encoder.EncoderContext without changing its inputs.

        Cell IDs are remapped, including blue's reflected order. The source context
        and topology are read-only. This does not wire routing into deployment.
        """
        rows = [['%'] * int(ctx.W) for _ in range(int(ctx.H))]
        for x,y in ctx.xy:
            rows[int(ctx.H)-1-int(y)][int(x)] = ' '
        return cls([''.join(row) for row in rows], red=red, topology=topology,
                   distances=ctx.D, distance_cells=ctx.xy)

    def path(self, a, b):
        """Canonical shortest path, excluding the starting cell."""
        key = (a, b)
        if key not in self._paths:
            if self.dist[a][b] == INF:
                raise ValueError('unreachable route destination')
            c, out = a, []
            while c != b:
                c = next(n for n in self.adj[c] if self.dist[n][b] == self.dist[c][b]-1)
                out.append(c)
            self._paths[key] = tuple(out)
        return self._paths[key]


@dataclass(frozen=True)
class Problem:
    positions: Tuple[int, int]
    carrying: Tuple[int, int]
    food: frozenset
    needed: int
    deadline: int = 1200
    # Lowest engine-index agent receives food if both occupy the eating cell.
    credit_order: Tuple[int, int] = (0, 1)


@dataclass(frozen=True)
class Plan:
    routes: tuple
    paths: tuple
    finish_ply: Optional[int]
    banked: int
    carrying: tuple
    remaining: frozenset
    events: tuple
    evaluations: int = 0

    @property
    def objective(self):
        length = sum(map(len, self.paths))
        if self.finish_ply is not None:
            return (0, self.finish_ply, length)
        return (1, -self.banked, -sum(self.carrying), length)


def validate(maze, p):
    if len(p.positions) != 2 or len(p.carrying) != 2:
        raise ValueError('exactly two teammates required')
    if sorted(p.credit_order) != [0, 1]:
        raise ValueError('credit_order must order slots 0 and 1')
    if any(c < 0 or c >= len(maze.cells) for c in p.positions + tuple(p.food)):
        raise ValueError('invalid cell')
    if any(maze.home[f] for f in p.food):
        raise ValueError('food must be on the enemy side')
    if any(c < 0 for c in p.carrying) or p.needed < 0 or p.deadline < 0:
        raise ValueError('negative count or deadline')
    if any(maze.home[pos] and carry for pos, carry in zip(p.positions, p.carrying)):
        raise ValueError('home agents cannot carry unbanked food')
    if p.needed > len(p.food)+sum(p.carrying):
        raise ValueError('not enough available food to meet the target')
    if any(maze.home_dist[c] == INF for c in p.positions):
        raise ValueError('agent cannot reach home')
    if any(all(maze.dist[c][f] == INF for c in p.positions) for f in p.food):
        raise ValueError('unreachable food')


def trace(maze, p, paths, routes=((), ())):
    """Execute explicit cell paths on the actual alternating team-move schedule."""
    pos, carry, food = list(p.positions), list(p.carrying), set(p.food)
    banked, events = 0, []
    finish = 0 if p.needed == 0 else None
    for turn in range(2 * max(map(len, paths), default=0)):
        ply = 2*turn+1
        if finish is not None or ply > p.deadline:
            break
        a, n = turn % 2, turn // 2
        dest = paths[a][n] if n < len(paths[a]) else pos[a]
        if dest != pos[a] and dest not in maze.adj[pos[a]]:
            raise ValueError('non-adjacent path step')
        pos[a] = dest
        if dest in food:
            owner = next(i for i in p.credit_order if pos[i] == dest)
            food.remove(dest); carry[owner] += 1
            events.append((ply, 'eat', owner, dest, 1))
        if maze.home[dest] and carry[a]:
            amount = carry[a]; banked += amount; carry[a] = 0
            events.append((ply, 'bank', a, dest, amount))
            if banked >= p.needed:
                finish = ply
    return Plan(tuple(map(tuple, routes)), tuple(map(tuple, paths)), finish, banked,
                tuple(carry), frozenset(food), tuple(events))


def route_paths(maze, p, routes):
    paths = []
    for a, route in enumerate(routes):
        c, path = p.positions[a], []
        for target in route:
            segment = maze.path(c, target); path.extend(segment); c = target
        if route or p.carrying[a]:
            path.extend(maze.path(c, maze.exit[c]))
        paths.append(tuple(path))
    return tuple(paths)


def evaluate(maze, p, routes):
    return trace(maze, p, route_paths(maze, p, routes), routes)


class _PlanEvaluator:
    """Root-local tour reuse and event-only execution of trusted generated paths.

    The public trace/evaluate functions remain the independent, checked reference.
    Walking through empty cells cannot change food or banking. Retain food visits
    and home entries, including the first stationary turn of an empty tour. Actual
    positions at each event still decide pickup credit when teammates overlap.
    """
    def __init__(self, maze, problem):
        self.maze, self.problem = maze, problem
        self.tours = [{}, {}]
        self.segments = {}

    def _segment(self, maze, u, v):
        """Path u -> v and its events relative to the segment: (path, first-cell event if the tour starts here,
        first-cell event otherwise, ((k, cell) for the later cells that are events)). A cell is an event when it
        holds food or enters home; for the first cell the previous one is u, except at the very start of a tour."""
        seg = maze.path(u, v)
        food_set, home = self.problem.food, maze.home
        inner = []
        for k in range(1, len(seg)):
            cell = seg[k]
            if cell in food_set or (home[cell] and not home[seg[k-1]]):
                inner.append((k, cell))
        if seg:
            c0 = seg[0]
            first = c0 in food_set or home[c0]
            rest = c0 in food_set or (home[c0] and not home[u])
        else:
            first = rest = False
        out = self.segments[(u, v)] = (seg, first, rest, tuple(inner))
        return out

    def _tour(self, maze, p, a, route):
        """(path, events) of slot a's tour, cached per route: exactly what __call__ builds, assembled from cached
        segments (2026-11-13) instead of a walk over every cell."""
        segments = self.segments
        current, parts = p.positions[a], []
        for target in route:
            parts.append(segments.get((current, target)) or self._segment(maze, current, target)); current = target
        if route or p.carrying[a]:
            v = maze.exit[current]
            parts.append(segments.get((current, v)) or self._segment(maze, current, v))
        path, events, o = [], [], 0
        base = 2*a+1
        for seg, first, rest, inner in parts:
            if seg:
                if first if o == 0 else rest:
                    events.append((4*o+base, a, seg[0]))
                for k, cell in inner:
                    events.append((4*(o+k)+base, a, cell))
                path.extend(seg)
                o += len(seg)
        if not path:
            cell = p.positions[a]
            if cell in p.food or maze.home[cell]:
                events.append((base, a, cell))
        cached = self.tours[a][route] = tuple(path), tuple(events)
        return cached

    def trial(self, maze, p, routes, bound=None):
        """__call__ for a trial that is only COMPARED (2026-11-13): the same event walk, but it keeps only what the
        objective needs and builds no Plan. Returns _WORSE where __call__ does, else a _Trial with the identical
        objective, routes and finish_ply; any other field is computed by __call__ on first access."""
        tours = self.tours
        r0, r1 = routes
        t0 = tours[0].get(r0)
        if t0 is None:
            t0 = self._tour(maze, p, 0, r0)
        t1 = tours[1].get(r1)
        if t1 is None:
            t1 = self._tour(maze, p, 1, r1)
        path0, path1 = t0[0], t1[0]
        n0, n1 = len(path0), len(path1)
        length = n0 + n1
        needed = p.needed
        if needed == 0:
            return _Trial(routes, (0, 0, length), 0, self, maze, p)
        last_ply = min(p.deadline, 4*(n0 if n0 > n1 else n1)-1)
        cut = bound.finish_ply if bound is not None else None
        carry = list(p.carrying)
        food = set(p.food)
        home = maze.home
        credit0 = p.credit_order[0]
        positions = p.positions
        banked = 0
        for ply, a, dest in sorted(t0[1] + t1[1]):
            if ply > last_ply:
                break
            if cut is not None and ply > cut:
                return _WORSE
            if dest in food:
                if a:
                    moves = (ply+1)//4
                    other_pos = path0[(moves if moves < n0 else n0)-1] if moves and n0 else positions[0]
                else:
                    moves = (ply-1)//4
                    other_pos = path1[(moves if moves < n1 else n1)-1] if moves and n1 else positions[1]
                owner = credit0 if other_pos == dest else a
                food.remove(dest); carry[owner] += 1
            if home[dest] and carry[a]:
                banked += carry[a]; carry[a] = 0
                if banked >= needed:
                    return _Trial(routes, (0, ply, length), ply, self, maze, p)
        return _Trial(routes, (1, -banked, -(carry[0]+carry[1]), length), None, self, maze, p)

    def __call__(self, maze, p, routes, bound=None):
        """`bound` (2026-10-10, port of route.cpp's exact cut-off): the incumbent this trial
        will be compared against. When the incumbent FINISHED at ply F, a trial that has not
        finished by an event later than F can only end with a worse objective (finish > F, or
        unfinished), so it stops there and returns _WORSE, which loses every comparison the
        callers make -- the same plan is selected as without the bound."""
        paths, schedules = [], []
        for a, route in enumerate(routes):
            cached = self.tours[a].get(route)
            if cached is None:
                cached = self._tour(maze, p, a, route)
            paths.append(cached[0]); schedules.extend(cached[1])
        paths = tuple(paths)
        carry, food, events = list(p.carrying), set(p.food), []
        banked, finish = 0, (0 if p.needed == 0 else None)
        last_ply = min(p.deadline, 4*max(map(len, paths))-1)
        cut = bound.finish_ply if bound is not None and bound.finish_ply is not None else None
        for ply, a, dest in sorted(schedules):
            if finish is not None or ply > last_ply:
                break
            if cut is not None and ply > cut:
                return _WORSE
            if dest in food:
                # At ply 4*n+1, slot 1 has taken n moves; at 4*n+3,
                # slot 0 has taken n+1. Completed tours wait at their endpoint.
                other = 1-a
                moves = (ply+1-2*other)//4
                path = paths[other]
                other_pos = path[min(moves, len(path))-1] if moves and path else p.positions[other]
                owner = p.credit_order[0] if other_pos == dest else a
                food.remove(dest); carry[owner] += 1
                events.append((ply, 'eat', owner, dest, 1))
            if maze.home[dest] and carry[a]:
                amount = carry[a]; banked += amount; carry[a] = 0
                events.append((ply, 'bank', a, dest, amount))
                if banked >= p.needed:
                    finish = ply
        return Plan(routes, paths, finish, banked, tuple(carry), frozenset(food), tuple(events))


class _Worse:
    """Stand-in for a trial cut off by `bound`: its objective sorts after every real one."""
    objective = (2,)
    routes = ()
    finish_ply = None


_WORSE = _Worse()


class _Trial(object):
    """A compared trial (see _PlanEvaluator.trial): objective, routes, finish_ply; the rest of the Plan on demand."""
    __slots__ = ("routes", "objective", "finish_ply", "_src")

    def __init__(self, routes, objective, finish_ply, evaluator, maze, p):
        self.routes, self.objective, self.finish_ply = routes, objective, finish_ply
        self._src = (evaluator, maze, p)

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        evaluator, maze, p = self._src
        return getattr(evaluator(maze, p, self.routes), name)


def route_length(maze, start, route, carry=0):
    c, length = start, 0
    for f in route:
        length += maze.dist[c][f]; c = f
    return length + (maze.home_dist[c] if route or carry else 0)


def greedy_routes(maze, p, insertion=False):
    """Joint assignment: balance predicted route completion; deterministic ties.

    2026-11-13: the candidate score (k1, k2, delta, a, j, f) is compared field by field without building the
    tuple. The scan visits (a, j, f) in increasing order, so on equal (k1, k2, delta) the earlier candidate keeps
    winning, exactly as the tuple comparison did."""
    routes = [[], []]
    remaining = set(p.food)
    dist, home_dist = maze.dist, maze.home_dist
    positions, carrying = p.positions, p.carrying
    while remaining:
        lengths = [route_length(maze, positions[a], routes[a], carrying[a]) for a in range(2)]
        best = None
        b1 = b2 = b3 = 0
        candidates = sorted(remaining)   # hoisted: `remaining` is fixed within this round
        for a in range(2):
            r = routes[a]
            la, lo = lengths[a], lengths[1-a]
            other = 4*lo+(2*(1-a) if lo else 0)
            twoa = 2*a
            for j in (range(len(r)+1) if insertion else [len(r)]):
                before = r[j-1] if j else positions[a]
                after = r[j] if j < len(r) else None
                drow = dist[before]
                if after is None:
                    old = home_dist[before] if r or carrying[a] else 0
                    for f in candidates:
                        delta = drow[f]+home_dist[f]-old
                        own = la+delta
                        k1 = 4*own+(twoa if own else 0)
                        if k1 < other:
                            k1 = other
                        k2 = own+lo
                        if best is None or k1 < b1 or (k1 == b1 and (k2 < b2 or (k2 == b2 and delta < b3))):
                            b1, b2, b3, best = k1, k2, delta, (a, j, f)
                else:
                    dba = drow[after]
                    for f in candidates:
                        delta = drow[f]+dist[f][after]-dba
                        own = la+delta
                        k1 = 4*own+(twoa if own else 0)
                        if k1 < other:
                            k1 = other
                        k2 = own+lo
                        if best is None or k1 < b1 or (k1 == b1 and (k2 < b2 or (k2 == b2 and delta < b3))):
                            b1, b2, b3, best = k1, k2, delta, (a, j, f)
        a, j, f = best
        routes[a].insert(j, f)
        # Food encountered on connectors is an opportunity too; no need to target it twice.
        covered = set().union(*route_paths(maze, p, routes))
        # Match the training planner's monotonically shrinking construction set.
        # Insertion can reroute a connector away from previously covered food;
        # C++ does not reinsert that pellet into the candidate set. Exact evaluation
        # still determines which pellets the resulting route actually collects.
        remaining.difference_update(covered)
        remaining.discard(f)
    return tuple(map(tuple, routes))


def neighbors(routes):
    """Deletion, relocation between/within tours, and 2-opt reversal."""
    for a in range(2):
        r = routes[a]
        for i, food in enumerate(r):
            cut = r[:i]+r[i+1:]
            pair = list(routes); pair[a] = cut
            yield tuple(pair)
            for b in range(2):
                target = cut if b == a else routes[b]
                for j in range(len(target)+1):
                    pair = list(routes); pair[a] = cut
                    pair[b] = target[:j]+(food,)+target[j:]
                    if tuple(pair) != routes:
                        yield tuple(pair)
        for i in range(len(r)):
            for j in range(i+2, len(r)+1):
                pair = list(routes); pair[a] = r[:i]+tuple(reversed(r[i:j]))+r[j:]
                yield tuple(pair)


def neighbor_set(routes):
    """set(neighbors(routes)), building each pair once (2026-11-13). The set is all plan() uses: it is ranked by
    unique keys, so iteration order does not matter."""
    out = set()
    add = out.add
    for a in range(2):
        r, o = routes[a], routes[1-a]
        for i, food in enumerate(r):
            cut = r[:i]+r[i+1:]
            add((cut, o) if a == 0 else (o, cut))
            for j in range(len(cut)+1):
                new = cut[:j]+(food,)+cut[j:]
                pair = (new, o) if a == 0 else (o, new)
                if pair != routes:
                    add(pair)
            for j in range(len(o)+1):
                new = o[:j]+(food,)+o[j:]
                pair = (cut, new) if a == 0 else (new, cut)
                if pair != routes:
                    add(pair)
        for i in range(len(r)):
            for j in range(i+2, len(r)+1):
                new = r[:i]+tuple(reversed(r[i:j]))+r[j:]
                add((new, o) if a == 0 else (o, new))
    return out


def compact_routes(maze, p, routes):
    """Drop corridor waypoints only when the entire traversed path stays identical.

    Food on removed waypoints still gets collected. This preserves the current
    trajectory, but changes the later local-search neighborhood (not a guarantee
    that the final optimized plan is identical or better).
    """
    out = []
    for a, original in enumerate(routes):
        route = list(original)
        j = 0
        while j+1 < len(route):
            before = route[j-1] if j else p.positions[a]
            current, after = route[j], route[j+1]
            if (current in maze.corridors and
                maze.path(before,current)+maze.path(current,after) == maze.path(before,after)):
                route.pop(j)
            else:
                j += 1
        out.append(tuple(route))
    return tuple(out)


def nearest_routes(maze, p):
    """Cheap deterministic alternative seed, using joint nearest-food assignment."""
    routes, remaining = [[], []], set(p.food)
    while remaining:
        _, a, f = min((maze.dist[routes[a][-1] if routes[a] else p.positions[a]][f], a, f)
                      for a in range(2) for f in remaining)
        routes[a].append(f)
        covered = {c for path in route_paths(maze, p, routes) for c in path}
        remaining.difference_update(covered)
        remaining.discard(f)
    return tuple(map(tuple, routes))


def return_options(maze, p, routes):
    """Prefix routes ending at every encountered food, even compacted-away food.

    Each option returns home using the existing canonical shortest path. Food
    coverage is a bit mask for inexpensive joint feasibility/finish-time ranking.
    Actual pickup ownership and intermediate deposits are checked with trace.
    """
    bits = {f: 1 << j for j, f in enumerate(sorted(p.food))}
    options = []
    for a, route in enumerate(routes):
        seen, choices = set(), []
        def add(prefix, length, mask, current):
            prefix = tuple(prefix)
            if prefix in seen:
                return
            seen.add(prefix)
            if prefix or p.carrying[a]:
                tail = maze.path(current, maze.exit[current])
                for c in tail:
                    mask |= bits.get(c, 0)
                length += len(tail)
            choices.append((prefix, length, mask))
        add((), 0, 0, p.positions[a])
        prefix, current, length, mask = [], p.positions[a], 0, 0
        for target in route:
            for c in maze.path(current, target):
                length += 1
                mask |= bits.get(c, 0)
                if c in bits:
                    add(prefix + [c], length, mask, c)
            prefix.append(target)
            current = target
        add(prefix, length, mask, current)
        options.append(choices)
    return options


def early_returns(maze, p, incumbent, limit=12, evaluator=evaluate):
    """Bounded prefix-pair refinement; never discards a better incumbent.

    Rank by the time both routes finish banking, then trace the best pairs. This
    is a heuristic (intermediate banking can finish earlier), not an exact solver.
    """
    options = return_options(maze, p, incumbent.routes)
    pool = []
    for r0, l0, m0 in options[0]:
        for r1, l1, m1 in options[1]:
            if bin(m0 | m1).count('1') + sum(p.carrying) < p.needed:
                continue
            finish = max(4*l0-3 if l0 else 0, 4*l1-1 if l1 else 0)
            pool.append((finish, l0+l1, (r0, r1)))
    best, evaluations = incumbent, 0
    bounded = isinstance(evaluator, _PlanEvaluator)
    for _, _, routes in nsmallest(limit, pool):
        trial = evaluator.trial(maze, p, routes, best) if bounded else evaluator(maze, p, routes)
        evaluations += 1
        if (trial.objective, trial.routes) < (best.objective, best.routes):
            best = trial
    return best, evaluations


def omission_neighbors(maze, p, routes, segments=False, dead_ends=False):
    """Joint omissions are proposals only; the exact evaluator decides feasibility."""
    if segments:
        for a, route in enumerate(routes):
            for i in range(len(route)):
                for j in range(i+2, len(route)+1):
                    pair = list(routes)
                    pair[a] = route[:i] + route[j:]
                    yield tuple(pair)
    if dead_ends:
        for branch in maze.dead_end_branches:
            food = [c for c in branch if c in p.food]
            for depth in range(len(food)):
                removed = set(branch[branch.index(food[depth]):])
                cut = tuple(tuple(f for f in r if f not in removed) for r in routes)
                if cut == routes:
                    continue
                yield cut
                # Retain a shallower turnaround even when compaction hid it.
                if depth:
                    for a, route in enumerate(routes):
                        first = next((i for i,c in enumerate(route) if c in removed), None)
                        if first is not None:
                            pair = list(cut)
                            pair[a] = route[:first] + (food[depth-1],) + tuple(c for c in route[first:] if c not in removed)
                            yield tuple(pair)


def plan(maze, p, improve=True, rounds=6, candidates=96, compact=True,
         quota=True, segments=False, dead_ends=True, quota_rank=False,
         quota_before=False):
    """Bounded deterministic local search; NOT a guarantee of global optimality.

    Replanning is a pure function of current state: call again after food changes,
    a teammate deviates, or an agent respawns. No stale hidden plan or wall-clock cutoff.
    Default: path-preserving compaction, dead-end cuts, then bounded early returns.
    Broad segment deletion, coverage-aware ranking and pre-search quota trimming
    are experimental ablation switches, disabled after quality/timing comparisons.
    """
    validate(maze, p)
    evaluate = _PlanEvaluator(maze, p)
    if p.needed == 0:
        return evaluate(maze, p, ((), ()))
    def prepare(routes):
        return compact_routes(maze, p, routes) if compact else routes
    best = evaluate(maze, p, prepare(greedy_routes(maze, p)))
    evaluations = 1
    home_now = evaluate(maze, p, ((), ()))
    if home_now.objective < best.objective:
        best = home_now
    if improve:
        other = evaluate(maze, p, prepare(greedy_routes(maze, p, insertion=True)))
        evaluations += 1
        if other.objective < best.objective:
            best = other
        if quota and quota_before:
            # Compare diverse quota-aware seeds, preserving the incumbent.
            for routes in (best.routes, prepare(nearest_routes(maze, p))):
                seed = evaluate(maze, p, routes); evaluations += 1
                trial, count = early_returns(maze, p, seed, evaluator=evaluate); evaluations += count
                if (trial.objective, trial.routes) < (best.objective, best.routes):
                    best = trial
            best = evaluate(maze, p, prepare(best.routes))
        # Many neighbors share an unchanged or once-cut tour, also between rounds: lengths depend only on this
        # problem. Cache them, and select only the shortlist rather than sorting the entire neighborhood.
        length_cache = [{}, {}]
        bits = {f: 1 << j for j,f in enumerate(sorted(p.food))} if quota_rank else {}
        for _ in range(rounds):
            # Geometric ranking is only a shortlist; accept using exact joint execution.
            pool = neighbor_set(best.routes)
            pool.update(omission_neighbors(maze, p, best.routes, segments, dead_ends))
            def rank(routes):
                lengths = []
                masks = []
                for a in range(2):
                    route = routes[a]
                    if route not in length_cache[a]:
                        length = route_length(maze, p.positions[a], route, p.carrying[a])
                        mask = 0
                        if quota_rank:
                            current = p.positions[a]
                            targets = route + ((maze.exit[route[-1] if route else current],) if route or p.carrying[a] else ())
                            for target in targets:
                                for c in maze.path(current, target):
                                    mask |= bits.get(c, 0)
                                current = target
                        length_cache[a][route] = length, mask
                    length, mask = length_cache[a][route]
                    lengths.append(length); masks.append(mask)
                if quota_rank:
                    deficit = max(0, p.needed-sum(p.carrying)-bin(masks[0] | masks[1]).count('1'))
                    finish = max(4*lengths[0]-3 if lengths[0] else 0, 4*lengths[1]-1 if lengths[1] else 0)
                    return (bool(deficit), deficit, finish, sum(lengths), routes)
                return (max(lengths), sum(lengths), routes)
            if quota_rank:
                shortlist = nsmallest(candidates, pool, key=rank)
            else:
                # rank() inlined (2026-11-13): keys are unique (they end with the routes), so this is the same order
                lc0, lc1 = length_cache
                pos0, pos1 = p.positions
                car0, car1 = p.carrying
                keys = []
                for routes in pool:
                    q0, q1 = routes
                    l0 = lc0.get(q0)
                    if l0 is None:
                        l0 = lc0[q0] = (route_length(maze, pos0, q0, car0), 0)
                    l1 = lc1.get(q1)
                    if l1 is None:
                        l1 = lc1[q1] = (route_length(maze, pos1, q1, car1), 0)
                    l0 = l0[0]; l1 = l1[0]
                    keys.append((l0 if l0 > l1 else l1, l0+l1, routes))
                shortlist = [k[2] for k in nsmallest(candidates, keys)]
            chosen = best
            chosen_key = (chosen.objective, chosen.routes)
            for routes in shortlist:
                trial = evaluate.trial(maze, p, routes, chosen); evaluations += 1
                trial_key = (trial.objective, trial.routes)
                if trial_key < chosen_key:
                    chosen, chosen_key = trial, trial_key
            if chosen.objective >= best.objective:
                break
            best = evaluate(maze, p, prepare(chosen.routes)) if compact else chosen
        if quota:
            for routes in (best.routes, prepare(nearest_routes(maze, p))):
                seed = evaluate(maze, p, routes); evaluations += 1
                trial, count = early_returns(maze, p, seed, evaluator=evaluate); evaluations += count
                if (trial.objective, trial.routes) < (best.objective, best.routes):
                    best = trial
            best = evaluate(maze, p, prepare(best.routes))
    return Plan(best.routes, best.paths, best.finish_ply, best.banked, best.carrying,
                best.remaining, best.events, evaluations)


def exact(maze, p, max_states=250000):
    """Exhaustive BFS over every legal team move, for tiny correctness/quality cases.

    Raises on the explicit state cap; never presents a truncated run as an optimum.
    Returns None only if the target is unreachable within the deadline.
    """
    validate(maze, p)
    food = tuple(sorted(p.food)); bits = {f: 1 << i for i, f in enumerate(food)}
    initial_total = len(food)+sum(p.carrying)
    start = (p.positions, (1 << len(food))-1, p.carrying, 0)
    todo = deque([(start, 0)]); prev = {start: None}
    end = start if p.needed == 0 else None
    while todo and end is None:
        state, turn = todo.popleft()
        positions, mask, carrying, a = state
        if 2*turn+1 > p.deadline:
            continue
        for dest in sorted((positions[a],)+maze.adj[positions[a]]):
            pos, carry, remain = list(positions), list(carrying), mask
            pos[a] = dest
            if remain & bits.get(dest, 0):
                owner = next(i for i in p.credit_order if pos[i] == dest)
                carry[owner] += 1; remain &= ~bits[dest]
            if maze.home[dest]:
                carry[a] = 0
            nxt = (tuple(pos), remain, tuple(carry), 1-a)
            if nxt in prev:
                continue
            prev[nxt] = (state, a, dest)
            banked = initial_total - bin(remain).count('1')-sum(carry)
            if banked >= p.needed:
                end = nxt; break
            if len(prev) >= max_states:
                raise RuntimeError('exact solver state cap reached')
            todo.append((nxt, turn+1))
    if end is None:
        return None
    paths = [[], []]
    while prev[end] is not None:
        end, a, dest = prev[end]
        paths[a].append(dest)
    paths = tuple(tuple(reversed(path)) for path in paths)
    return trace(maze, p, paths)
