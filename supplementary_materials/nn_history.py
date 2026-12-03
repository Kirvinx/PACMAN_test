BLANK = (-1, -1, -1, -1)
MODES = ("full", "team", "own")


class HistoryTracker(object):

    def __init__(self, start_cells, start_timeleft):
        self.prev = [list(BLANK) for _ in range(4)]
        self._start = [tuple(c) for c in start_cells]
        self._start_timeleft = start_timeleft
        self._pending = None
        self._first_turn = True

    def _shift(self, agent, cell):
        h = self.prev[agent]
        self.prev[agent] = [int(cell[0]), int(cell[1]), h[0], h[1]]

    def before_search(self, agent, timeleft):
        enemy = (agent - 1) % 4
        pending, self._pending = self._pending, None
        if pending is not None:
            if pending[0] == enemy and pending[2] == timeleft:
                self._shift(enemy, pending[1])
        elif self._first_turn and self._start_timeleft - timeleft == 1:
            self._shift(enemy, self._start[enemy])
        self._first_turn = False

    def after_move(self, agent, cell, next_enemy_cell, timeleft):
        self._shift(agent, cell)
        self._pending = None if next_enemy_cell is None else (
            (agent + 1) % 4, (int(next_enemy_cell[0]), int(next_enemy_cell[1])), timeleft - 2)

    def view(self, agent, mode):
        if mode == "full":
            return self.prev
        keep = (agent, (agent + 2) % 4) if mode == "team" else (agent,)
        return [self.prev[i] if i in keep else list(BLANK) for i in range(4)]
