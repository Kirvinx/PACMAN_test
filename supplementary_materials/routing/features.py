"""Experimental leaf features for a root route context, NOT a network integration.

Python 3.8, stdlib only. Team slots stay attached to their original agents; encode
reorders them to (acting agent, teammate). Canonical actions: N,S,E,W,Stop, reflected
for blue. No pathfinding, replanning, route tracing or mutable cache in encode().
"""
from dataclasses import dataclass, field
import hashlib

from .ghost_free import validate, trace

FEATURE_VERSION = 1
DISTANCE_SCALE = 80.0
ROUTE_SCALE = 512.0
AGENT_FIELDS = ('assigned_remaining', 'target_distance', 'estimated_route_moves',
                'estimated_deposit', 'return_mode', 'active',
                'progress_north', 'progress_south', 'progress_east',
                'progress_west', 'progress_stop')
GLOBAL_FIELDS = ('needed', 'unassigned_remaining', 'new_food', 'refresh_required',
                 'root_plan_finished')
FEATURE_NAMES = tuple(prefix + name for prefix in ('self_', 'mate_')
                      for name in AGENT_FIELDS) + GLOBAL_FIELDS
FEATURE_SIZE = len(FEATURE_NAMES)
_DELTAS = ((0,1),(0,-1),(1,0),(-1,0),(0,0))


class Leaf(object):
    """What RouteContext.encode reads from a leaf (2026-11-13): the deployment builds this instead of a frozen
    Problem per evaluation. Same fields, same values."""
    __slots__ = ('positions', 'carrying', 'food', 'needed')

    def __init__(self, positions, carrying, food, needed):
        self.positions, self.carrying, self.food, self.needed = positions, carrying, food, needed


@dataclass(frozen=True)
class FeatureGeometry:
    """Precompute canonical legal destinations once per maze/team view."""
    maze: object
    destinations: tuple

    @classmethod
    def build(cls, maze):
        sign = 1 if maze.red else -1
        destinations = []
        for x,y in maze.cells:
            destinations.append(tuple(maze.index.get((x+sign*dx,y+sign*dy), -1)
                                      for dx,dy in _DELTAS))
        return cls(maze, tuple(destinations))


@dataclass(frozen=True)
class RouteContext:
    geometry: FeatureGeometry
    orders: tuple
    root_food: frozenset
    assigned: frozenset
    food_scale: float
    root_finished: bool
    context_key: str
    # per food layout (frozenset): the remaining assigned pellets per slot, their chain cost after the first target
    # (pellet to pellet, then home), and the new / unassigned counts -- integers, so reusing them is exact
    _food_memo: dict = field(default_factory=dict, compare=False, hash=False, repr=False)

    @classmethod
    def build(cls, geometry, root, route_plan, initial_food_count):
        """Build once per root from actual pickup credit in the supplied plan.

        Includes incidental pickups, not just named waypoints. The plan must be
        produced for root and geometry.maze. initial_food_count is the ORIGINAL
        number on this enemy half, used for scaling on layouts larger than 30 food.
        """
        validate(geometry.maze, root)
        if initial_food_count < len(root.food)+sum(root.carrying):
            raise ValueError('initial food count is smaller than remaining plus carrying')
        checked = trace(geometry.maze, root, route_plan.paths, route_plan.routes)
        if (checked.events, checked.finish_ply, checked.banked, checked.carrying, checked.remaining) != (
                route_plan.events, route_plan.finish_ply, route_plan.banked,
                route_plan.carrying, route_plan.remaining):
            raise ValueError('plan does not match the supplied root')
        orders, seen = [[], []], set()
        for _, kind, slot, cell, amount in route_plan.events:
            if kind == 'eat':
                if cell not in root.food or cell in seen or amount != 1 or slot not in (0,1):
                    raise ValueError('plan has invalid or duplicate food assignment')
                seen.add(cell); orders[slot].append(cell)
        signature = (FEATURE_VERSION, geometry.maze.rows, geometry.maze.red,
                     root.positions, root.carrying, tuple(sorted(root.food)),
                     root.needed, root.deadline, root.credit_order,
                     route_plan.paths, route_plan.events, initial_food_count)
        key = hashlib.sha256(repr(signature).encode('utf8')).hexdigest()
        return cls(geometry, tuple(map(tuple, orders)), root.food, frozenset(seen),
                   float(max(1, initial_food_count)), route_plan.finish_ply is not None, key)

    def encode(self, leaf, me_slot=0, disrupted=False):
        """27 floats describing the inherited plan, not a reoptimized leaf plan.

        Route cost reconnects currently remaining assigned pellets in root pickup
        order, then returns to nearest home. It ignores incidental pickups and
        intermediate deposits in this estimate. Deposit amount is carrying plus
        assigned pickups, NOT an exact prediction of the next deposit.

        New/reappearing food sets refresh_required. Caller must also pass disrupted
        for captures/respawns or other known invalidations: these cannot always be
        inferred from food alone. No hidden carry/history state is maintained.
        Illegal action progress is -1; an inactive route has all-zero progress.

        2026-11-13: what depends only on the food layout is memoised per context (_food_memo); the route cost is
        the same integer sum, grouped as distance + (pellet chain + home).
        """
        if me_slot not in (0,1):
            raise ValueError('me_slot must be 0 or 1')
        maze, food = self.geometry.maze, leaf.food
        dist, home = maze.dist, maze.home_dist
        memo = self._food_memo.get(food) if isinstance(food, frozenset) else None
        if memo is None:
            rem, chain = [], []
            for a in (0, 1):
                remaining = [c for c in self.orders[a] if c in food]
                cost = 0
                if remaining:
                    for left,right in zip(remaining, remaining[1:]):
                        cost += dist[left][right]
                    cost += home[remaining[-1]]
                rem.append(remaining); chain.append(cost)
            memo = (rem, chain, len(food-self.root_food), len(food-self.assigned))
            if isinstance(food, frozenset):
                self._food_memo[food] = memo
        rem, chain, new, unassigned = memo
        need = leaf.needed
        bank_now = sum(leaf.carrying) >= need
        scale = self.food_scale
        destinations = self.geometry.destinations
        values = []
        for a in (me_slot, 1-me_slot):
            position = leaf.positions[a]
            remaining = rem[a]
            collecting = bool(need and remaining and not bank_now)
            returning = bool(need and leaf.carrying[a] and not collecting)
            active = collecting or returning
            if collecting:
                target = remaining[0]
                distance = dist[position][target]
                cost = distance + chain[a]
                deposit = leaf.carrying[a]+len(remaining)
                progress = tuple(-1.0 if c < 0 else float(distance-dist[c][target])
                                 for c in destinations[position])
            elif returning:
                distance = cost = home[position]
                deposit = leaf.carrying[a]
                progress = tuple(-1.0 if c < 0 else float(distance-home[c])
                                 for c in destinations[position])
            else:
                distance = cost = deposit = 0
                progress = (0.0,)*5
            values.extend((len(remaining)/scale, min(distance/DISTANCE_SCALE, 1.0),
                           min(cost/ROUTE_SCALE, 1.0), deposit/scale,
                           float(returning), float(active)))
            values.extend(progress)
        values.extend((need/scale, unassigned/scale,
                       new/scale, float(disrupted or bool(new)),
                       float(self.root_finished)))
        return tuple(values)

    def evaluation_key(self, state_key, me_slot=0, disrupted=False):
        """Example cache namespace; append normal belief/history keys as appropriate.

        The existing production cache is not changed by this standalone prototype.
        state_key must cover all leaf inputs (including food, positions and carry).
        """
        return (self.context_key, state_key, me_slot, bool(disrupted))
