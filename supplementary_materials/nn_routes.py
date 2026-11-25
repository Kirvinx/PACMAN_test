"""Root-only planning and cheap inherited route inputs (both team views)."""
import numpy as np
from supplementary_materials.routing.features import Leaf
from supplementary_materials.routing.ghost_free import Maze, Problem
from supplementary_materials.routing.features import FeatureGeometry
from supplementary_materials.routing.feature_planner import prepare_features


class RouteInputs:
    def __init__(self, encoder):
        self.encoder = encoder
        self.geometry = {}
        self.mapping = {}
        for red in (True, False):
            maze = Maze.from_context(encoder, red=red)
            self.geometry[red] = FeatureGeometry.build(maze)
            self.mapping[red] = tuple(maze.index[tuple(map(int, xy))] for xy in encoder.xy)
        self.contexts = {}
        self.agents = {}
        self.sem = {}
        self._sem_ids = {}
        self._food_cache = {True: {}, False: {}}
        self._leaf_food = {True: {}, False: {}}      # keyed on the FULL food vector (encode); _food_cache on the mask
        self._enemy_half = {red: encoder.red_half != red for red in (True, False)}

    def problem(self, pos, red, agents, offset=0):
        mapping = self.mapping[red]
        mask = pos.food & self._enemy_half[red]
        key = mask.tobytes()
        cache = self._food_cache[red]
        food = cache.get(key)
        if food is None:
            food = frozenset(mapping[int(c)] for c in np.flatnonzero(mask))
            if len(cache) >= 128:
                cache.clear()
            cache[key] = food
        needed = max(0, (self.encoder.total_food + 1)//2 - 2 -
                     sum(int(pos.returned[a]) for a in agents))
        return Problem(tuple(mapping[int(pos.agent_cell[a])] for a in agents),
                       tuple(int(pos.carrying[a]) for a in agents), food, needed,
                       max(0, pos.timeleft-offset), (0, 1) if agents[0]<agents[1] else (1, 0))

    def prepare(self, root, first):
        for offset in (0, 1):
            a = (first+offset)%4
            red = bool(self.encoder.agent_is_red[a])
            agents = (a, (a+2)%4)
            p = self.problem(root, red, agents, offset)
            # Conservation reconstructs the original side count without relying on symmetry.
            initial = len(p.food)+sum(p.carrying)+sum(int(root.returned[i]) for i in agents)
            c = self.contexts[red] = prepare_features(self.geometry[red], p, initial).context
            self.agents[red] = agents
            # what encode() reads from the context, per agent rather than per slot (see key())
            by_agent = dict(zip(agents, c.orders))
            sem = (red, by_agent[min(agents)], by_agent[max(agents)], c.root_food, c.assigned, c.food_scale,
                   c.root_finished)
            self.sem[red] = self._sem_ids.setdefault(sem, sem)

    def _food(self, pos, red):
        """The team's enemy-half food as planner cells, memoised per food layout."""
        cache = self._leaf_food[red]
        key = pos.food.tobytes()
        food = cache.get(key)
        if food is None:
            mapping = self.mapping[red]
            food = frozenset(mapping[int(c)] for c in np.flatnonzero(pos.food & self._enemy_half[red]))
            if len(cache) >= 128:
                cache.clear()
            cache[key] = food
        return food

    def encode(self, pos, me, deaths=0):
        """2026-11-13: the leaf is a Leaf (what RouteContext.encode reads: positions, carrying, food, needed) built
        from the Position's plain lists, not a frozen Problem; same values as problem()."""
        red = bool(self.encoder.agent_is_red[me])
        agents = self.agents[red]
        lists = pos.lists
        if lists is None:
            return self.contexts[red].encode(self.problem(pos, red, agents),
                                           agents.index(me), bool(deaths & sum(1<<a for a in agents)))
        cells, _pac, _sc, carry, ret = lists
        a0, a1 = agents
        mapping = self.mapping[red]
        needed = (self.encoder.total_food + 1)//2 - 2 - ret[a0] - ret[a1]
        leaf = Leaf((mapping[cells[a0]], mapping[cells[a1]]), (carry[a0], carry[a1]), self._food(pos, red),
                    needed if needed > 0 else 0)
        return self.contexts[red].encode(leaf, 0 if me == a0 else 1, bool(deaths & ((1 << a0) | (1 << a1))))

    def key(self, me, deaths=0):
        red = bool(self.encoder.agent_is_red[me])
        agents = self.agents[red]
        return (self.sem[red], bool(deaths & sum(1<<a for a in agents)))
