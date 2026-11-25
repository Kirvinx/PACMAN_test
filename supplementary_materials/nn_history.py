"""Move history of all four agents at real play, as training defines it.

Training (selfplay.cpp, targets.cpp) shifts H.prev[i] with agent i's PRE-move cell every time agent i moves, and the
encoder reads the history of the node's acting agent and its teammate, enemy nodes included. Under true-state rules an
agent can reproduce this exactly, but it does not see the state right before an enemy moves: our own move may have
sent that enemy back to its spawn. So the agent passes in the next enemy's cell from the successor of its real move.

No engine imports: the agents hand over plain cells, so the C++ bridge and the contest agent share this code.

Modes, for comparing the three contracts at the root (inside the search every mover still shifts its own history):
    full  all four agents, as in training
    team  own team only; enemies blank (the NumPy agent until 2026-11-06)
    own   only the agent to move; everyone else blank (netteam/net_team.py until 2026-11-06, behind every strength
          number measured before that date)
"""

BLANK = (-1, -1, -1, -1)
MODES = ("full", "team", "own")


class HistoryTracker(object):
    """Shared by both teammates. Call before_search once at the start of a turn and after_move once at its end."""

    def __init__(self, start_cells, start_timeleft):
        self.prev = [list(BLANK) for _ in range(4)]    # prev[i] = [x, y, x2, y2]; this list object never changes
        self._start = [tuple(c) for c in start_cells]
        self._start_timeleft = start_timeleft
        self._pending = None                           # (enemy, its PRE-move cell, timeleft at our next turn)
        self._first_turn = True

    def _shift(self, agent, cell):
        h = self.prev[agent]
        self.prev[agent] = [int(cell[0]), int(cell[1]), h[0], h[1]]

    def before_search(self, agent, timeleft):
        """The enemy just before us in the cycle has moved since our team's last turn: record it."""
        enemy = (agent - 1) % 4
        pending, self._pending = self._pending, None
        if pending is not None:
            if pending[0] == enemy and pending[2] == timeleft:
                self._shift(enemy, pending[1])
        elif self._first_turn and self._start_timeleft - timeleft == 1:
            self._shift(enemy, self._start[enemy])     # that enemy started the game, from its initial cell
        self._first_turn = False

    def after_move(self, agent, cell, next_enemy_cell, timeleft):
        """`cell`: where the agent stood before its real move. `next_enemy_cell`: where the next enemy stands after
        that move, None when unknown (the enemy's next history entry is then skipped)."""
        self._shift(agent, cell)
        self._pending = None if next_enemy_cell is None else (
            (agent + 1) % 4, (int(next_enemy_cell[0]), int(next_enemy_cell[1])), timeleft - 2)

    def view(self, agent, mode):
        """The history the search starts from."""
        if mode == "full":
            return self.prev
        keep = (agent, (agent + 2) % 4) if mode == "team" else (agent,)
        return [self.prev[i] if i in keep else list(BLANK) for i in range(4)]
