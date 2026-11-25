"""Size-gated root planning for route features; deterministic work limits.

The full reference planner is unchanged. Large boards use bounded greedy
construction instead of insertion construction and local-neighborhood expansion.
This bounds algorithmic work, not elapsed time on arbitrary hardware/layouts.
"""
from dataclasses import dataclass

from .features import RouteContext
from .ghost_free import evaluate, plan, validate

FULL_FOOD_LIMIT = 40
FULL_CELL_LIMIT = 512
MAX_CANDIDATE_CHECKS = 32768  # per construction, two constructions
MAX_WAYPOINTS = 192         # combined across both agents, per construction


@dataclass(frozen=True)
class PreparedFeatures:
    context: RouteContext
    route_plan: object
    mode: str
    candidate_checks: int
    waypoints_considered: int


def _bounded_routes(maze, p, balanced, max_checks, max_waypoints):
    routes, endpoints = [[], []], list(p.positions)
    lengths, remaining, checks, added = [0, 0], set(p.food), 0, 0
    while remaining and added < max_waypoints:
        # Only start a complete deterministic scan if it fits the work budget.
        # This avoids choosing a biased candidate from a truncated scan.
        if checks + 2*len(remaining) > max_checks:
            break
        best = None
        for a in range(2):
            other = 1-a
            other_length = lengths[other] + (maze.home_dist[endpoints[other]]
                                             if routes[other] or p.carrying[other] else 0)
            for f in sorted(remaining):
                distance = maze.dist[endpoints[a]][f]
                own_length = lengths[a] + distance + maze.home_dist[f]
                if balanced:
                    finish = max(4*own_length-3+2*a,
                                 4*other_length-3+2*other if other_length else 0)
                    score = (finish, own_length+other_length, distance, a, f)
                else:
                    score = (distance, own_length, a, f)
                checks += 1
                if best is None or score < best[0]:
                    best = score, a, f
        _, a, f = best
        segment = maze.path(endpoints[a], f)
        remaining.difference_update(segment)  # account for incidental food once
        remaining.discard(f)
        routes[a].append(f); endpoints[a] = f
        lengths[a] += len(segment); added += 1
    return tuple(map(tuple, routes)), checks, added


def prepare_features(geometry, root, initial_food_count, *,
                     full_food_limit=FULL_FOOD_LIMIT, full_cell_limit=FULL_CELL_LIMIT,
                     max_checks=MAX_CANDIDATE_CHECKS, max_waypoints=MAX_WAYPOINTS):
    """Recommended prototype entry point; includes a large-map fallback.

    A bounded plan can bank only part of the needed food. Feature context flags
    root_plan_finished accordingly and reports unassigned food. This is a useful
    partial collection suggestion, not a claim of solving the full-board quota.
    Both Python and future C++ training must use the same size/work policy.
    """
    maze = geometry.maze
    validate(maze, root)
    if min(full_food_limit, full_cell_limit, max_checks, max_waypoints) < 0:
        raise ValueError('planning limits must be nonnegative')
    checks = waypoints = 0
    if len(root.food) <= full_food_limit and len(maze.cells) <= full_cell_limit:
        selected = plan(maze, root)
        mode = 'full'
    else:
        mode = 'bounded'
        selected = evaluate(maze, root, ((), ()))
        # A sufficient immediate return needs no food construction.
        if root.needed and sum(root.carrying) < root.needed:
            for balanced in (False, True):
                routes, nchecks, npoints = _bounded_routes(
                    maze, root, balanced, max_checks, max_waypoints)
                checks += nchecks; waypoints += npoints
                candidate = evaluate(maze, root, routes)
                if (candidate.objective, candidate.routes) < (selected.objective, selected.routes):
                    selected = candidate
    context = RouteContext.build(geometry, root, selected, initial_food_count)
    return PreparedFeatures(context, selected, mode, checks, waypoints)
