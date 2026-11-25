"""Contest agent, TRUE-STATE rules: full state -> numpy Gumbel search -> action.

solution3_TRUESTATE (2026-10-28, RULES_UPDATE.md): agents may play on the true state, so there is
no belief tracker, no sampled world and no determinization. `observation_function` passes the
engine's full deep copy through instead of `make_observation` (which hides distant enemies and adds
sonar noise); if the engine itself stops hiding enemies, the hook is a harmless no-op.

Constraints this file is written against (CONTEST):
  Python 3.8-safe, numpy only, ONE core (multithreading is disqualifying), 1 s/move warning with
  the 3rd forfeiting, 3 s hard, 15 s startup. Only my_team.py + supplementary_materials ship.

Default (2026-11-12): embedded 5-net average avg_0659_0663 (data28; 512 wide, entity attention, encoder v9),
RET_CARRY 0.5, route tie-break off, full move history, 256 simulations, noise off, 0.65 s soft deadline, and the
"weight 0.5" search: score weight 0.4, return weight 1.04, q-floor 0.4 (IDEAS.md 20.3; exactly win/loss weight 0.5
with the original 0.2 / 0.52 / 0.2, by the scale identity of the Q transform).
"""
import os

# MUST precede numpy: OpenBLAS defaults to one thread per core, and multithreading is
# disqualifying. It also distorts timing badly -- thousands of tiny BLAS calls against a
# 20-thread pool spin-wait across every core.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import gc
import random
import sys
import time

import numpy as np

from contest.capture_agents import CaptureAgent

from supplementary_materials import gumbel_search as GS
from supplementary_materials import nn_encoder as NE
from supplementary_materials import nn_infer
from supplementary_materials.contest_game import ACTION_NAMES, ContestGame, determinize
from supplementary_materials.nn_eval_cache import EvalCache
from supplementary_materials.nn_history import HistoryTracker, MODES as HISTORY_MODES
from supplementary_materials.topology import MapTopologyAnalyzer

MOVE_BUDGET = float(os.environ.get("NN_MOVE_BUDGET", "0.65"))   # target, inside the 1 s warning
# Past ~256 extra depth stopped paying (gen_0215: .302 at 256 sims, .290 at 512).
N_SIMS = int(os.environ.get("NN_SIMS", "256"))
Q_FLOOR = float(os.environ.get("NN_Q_FLOOR", "0.4"))
# Search utility u = (p_win - p_loss) + LAMBDA * score/40 + MU * ret/40. 0.4 / 1.04 with Q_FLOOR 0.4 = the confirmed
# "win/loss weight 0.5" setting (+0.10 +- 0.03 points per game over 0.2 / 0.52 / 0.2 on fresh games, C++ arms).
LAMBDA = float(os.environ.get("NN_LAMBDA", "0.4"))
MU = float(os.environ.get("NN_MU", "1.04"))
# Points-aware draw penalty (2026-11-14, gumbel_search.SearchConfig.draw_weight): each team compares moves with
# U = Z - DRAW_WEIGHT * P_draw, the draw term never negated. 1/3 matches the contest's 3/1/0 points at win/loss
# weight 1. DEPLOYED 2026-11-15: full elo6 panel (8,400 paired games) +1.2 +- 0.3 win points over 0, losses flat,
# +3.4 on deep-food maps; 100 NumPy games vs my_team 94-1-5 vs 91-4-5. NN_DRAW_WEIGHT=0 restores the old search.
DRAW_WEIGHT = float(os.environ.get("NN_DRAW_WEIGHT", "0.3333333333"))
WEIGHTS_MODULE = os.environ.get("NN_WEIGHTS_MODULE", "")
# Carry shaping the net was TRAINED with (material.hpp RET_CARRY / PACSIM_RET_CARRY): 0.5 for
# data21+ nets, including the default 5-net average avg_0659_0663.
RET_CARRY = float(os.environ.get("NN_RET_CARRY", "0.5"))
# Route tie-break at the root (port of netteam/net_team.py NET_ROUTE_TIEBREAK /
# NET_TIEBREAK_PACONLY): among visited root moves whose utility is within eps of the best, play
# the one that progresses most along this agent's route plan. 0 = off, the default since 2026-11-06
# (800 games vs my_team: off +0.049 +- 0.014 score over 0.05 on the same maps).
ROUTE_TIEBREAK = float(os.environ.get("NN_ROUTE_TIEBREAK", "0"))
TIEBREAK_PACONLY = os.environ.get("NN_TIEBREAK_PACONLY", "1") == "1"
# Whose move history the search starts from (nn_history.py): full = all four, as in training; team = own team only.
HISTORY = os.environ.get("NN_HISTORY", "full")
if HISTORY not in HISTORY_MODES:
    raise ValueError("NN_HISTORY must be one of %s" % (HISTORY_MODES,))


def create_team(first_index, second_index, is_red, first="NNAgent", second="NNAgent",
                num_training=0, params=None):
    agents = [NNAgent(first_index), NNAgent(second_index)]
    shared = {}
    for agent in agents:
        agent._team_context = shared
    return agents


class _TeamCtx(object):
    """Built once per game and shared by both agents."""

    def __init__(self, agent, game_state):
        self.encoder = _build_encoder(game_state, agent)
        self.net = _load_net()
        self.cache = EvalCache(capacity=120000)
        self.history = HistoryTracker([game_state.get_initial_agent_position(i) for i in range(4)],
                                      game_state.data.timeleft)
        self.prev = self.history.prev
        # Fallback only (see NNAgent._world): last cell each agent was seen on.
        self.last_seen = dict((i, tuple(game_state.get_initial_agent_position(i)))
                              for i in range(4))
        self.warned = False
        self.inference = {}        # shared by both agents: first layer, tokens, entity evaluator and their memos
        self.fallbacks = 0         # moves that fell back after an exception; tests require 0


def _load_net():
    import importlib
    module = WEIGHTS_MODULE or "supplementary_materials.nn_weights"
    net = nn_infer.net_from_module(importlib.import_module(module))
    if (net.encoder_version, net.input_size) != (NE.ENCODER_VERSION, NE.INPUT_SIZE):
        raise ValueError("checkpoint encoder v%d/%d inputs does not match deployment v%d/%d" %
                         (net.encoder_version, net.input_size, NE.ENCODER_VERSION, NE.INPUT_SIZE))
    return net


def _build_encoder(game_state, agent):
    walls = game_state.get_walls()
    W, H = walls.width, walls.height
    cells = [(x, y) for x in range(W) for y in range(H) if not walls[x][y]]
    idx = dict((c, i) for i, c in enumerate(cells))
    n = len(cells)
    dist = np.full((n, n), -1.0, np.float32)
    for i, a in enumerate(cells):
        for j in range(i, n):
            d = agent.get_maze_distance(a, cells[j])
            v = -1.0 if d is None else float(d)
            dist[i, j] = dist[j, i] = v
    topo = MapTopologyAnalyzer(walls)
    mid = W // 2
    ctx = NE.EncoderContext(
        width=W, height=H, wall_xy=None, dist=dist,
        trap_depth=np.array([topo.trap_depth(c) for c in cells], np.int32),
        in_trap=np.array([topo.is_in_trap_region(c) for c in cells], bool),
        red_half=np.array([c[0] < mid for c in cells], bool),
        capsule_cells=[idx[c] for c in game_state.get_capsules() if c in idx],
        start_cells=np.array([idx[tuple(game_state.get_initial_agent_position(i))]
                              for i in range(4)], np.int32),
        agent_is_red=np.array([game_state.is_on_red_team(i) for i in range(4)], bool),
        total_food=len(game_state.get_red_food().as_list())
        + len(game_state.get_blue_food().as_list()),
        xy=np.array(cells, np.int32),
        # trap geometry for the per-slot trap_margin scalar (q[11]), which is nonzero on ~88%
        # of agent-slots -- omitting it zeroes a trained input almost always.
        pocket_id=np.array([topo.pocket_id.get(c, -1) for c in cells], np.int32),
        pocket_exits=[[idx[e] for e in ex if e in idx] for ex in topo.pocket_exits])
    ctx.index = idx
    return ctx


class NNAgent(CaptureAgent):

    def observation_function(self, game_state):
        """True-state rules: keep the full state. capture.py hands this method its own deep copy
        (game.py: `agent.observation_function(self.state.deep_copy())`), so nothing is shared
        with the engine. The stock CaptureAgent version returns make_observation(index)."""
        return game_state

    def register_initial_state(self, game_state):
        CaptureAgent.register_initial_state(self, game_state)
        shared = getattr(self, "_team_context", None)
        if shared is None:
            shared = self._team_context = {}
        ctx = shared.get("ctx")
        if ctx is None:
            ctx = _TeamCtx(self, game_state)
            shared["ctx"] = ctx
        self.ctx = ctx
        # No full garbage collections during the game. The evaluation cache and memos hold ~800,000 containers, and
        # scanning them paused a move for 0.31 s on a fast core (53 times per game, 6 s in all), over 1 s at contest
        # speed: that forfeited a game. They hold no cycles: a full collection at the end of a game frees almost
        # nothing, so nothing accumulates. Young collections stay on (2 ms at worst). Stock engine untouched.
        gc.collect()
        gc.freeze()
        gc.set_threshold(700, 10, 1 << 30)
        self._rng = random.Random(hash((self.index, id(self))) & 0x7FFFFFFF)
        self._game = ContestGame(ctx.encoder, ctx.net,
                                 [game_state.is_on_red_team(i) for i in range(4)],
                                 evaluator_cache=ctx.cache, lambda_score=LAMBDA, mu_ret=MU,
                                 ret_carry=RET_CARRY, shared=ctx.inference)
        self._game.ctx_index = ctx.encoder.index
        self._game._assumed = {}
        self._last_prior_action = "Stop"
        # warm the net and the encoder so the first real move is not the slow one
        try:
            self._game.begin_search(game_state, self.index)
            self._game.evaluate(game_state, self.index, self.ctx.prev)
        except Exception:
            pass

    def choose_action(self, game_state):
        t0 = time.perf_counter()
        legal = game_state.get_legal_actions(self.index)
        self.ctx.history.before_search(self.index, game_state.data.timeleft)
        try:
            name = self._choose(game_state, t0, legal)
        except Exception:
            # O(ms) fallback. TimeoutFunctionException must NOT be swallowed -- the contest
            # raises it inside our frame and expects it to propagate.
            if _is_timeout(self):
                raise
            self.ctx.fallbacks += 1
            if self.ctx.fallbacks == 1:
                import traceback
                traceback.print_exc()
            name = self._last_prior_action if self._last_prior_action in legal else (
                legal[0] if legal else "Stop")
        self._record_move(game_state, name)
        return name

    def _record_move(self, game_state, action):
        """At search time prev[0] is the cell we occupied on our PREVIOUS turn, as in the C++, so the history moves on
        only now, with the action really played (fallback included)."""
        p = game_state.get_agent_position(self.index)
        if p is None:
            return
        next_cell = self._next_enemy_cell(game_state, action) if HISTORY == "full" else None
        self.ctx.history.after_move(self.index, p, next_cell, game_state.data.timeleft)

    def _next_enemy_cell(self, game_state, action):
        """Where the next enemy stands after our move: our move can send it back to its spawn. None if it is hidden
        (the true-state hook was bypassed) or the engine refuses."""
        try:
            return game_state.generate_successor(self.index, action).get_agent_position((self.index + 1) % 4)
        except Exception:
            if _is_timeout(self):
                raise
            return None

    def _world(self, game_state):
        """The state to search: the observation itself, which is complete under true-state rules.

        Fallback only, for an engine that still hides enemies (the hook was bypassed): put each
        hidden agent on the cell it was last seen on (spawn at the start) so the search can still
        run, and say so once on stderr. Not a belief -- just enough to keep playing legally.
        """
        ctx = self.ctx
        hidden = {}
        for i in range(4):
            p = game_state.get_agent_position(i)
            if p is None:
                hidden[i] = ctx.last_seen[i]
            else:
                ctx.last_seen[i] = (int(p[0]), int(p[1]))
        if not hidden:
            return game_state
        if not ctx.warned:
            ctx.warned = True
            print("my_team_nn: enemy positions hidden -- true-state hook not in effect; "
                  "searching on last-seen cells", file=sys.stderr)
        return determinize(game_state, hidden)

    def _choose(self, game_state, t0, legal):
        ctx = self.ctx
        world = self._world(game_state)
        # lambda / mu_ret MUST match the evaluator that produced the value (ContestGame), or the backup rebuilds a
        # different utility than the leaf reported (and terminals use lambda too).
        cfg = GS.SearchConfig(n_sims=N_SIMS, gumbel_noise=False, q_range_floor=Q_FLOOR,
                              lambda_score=LAMBDA, mu_ret=self._game.mu_ret,
                              deadline=t0 + MOVE_BUDGET, draw_weight=DRAW_WEIGHT)
        stats = {} if ROUTE_TIEBREAK > 0 else None
        a, pi, v, nodes = GS.gumbel_search(self._game, world, self.index, ctx.history.view(self.index, HISTORY), cfg,
                                           self._rng, stats=stats)
        if stats is not None:
            a = self._route_tiebreak(game_state, world, stats, a)

        legal_idx = [i for i, nm in enumerate(ACTION_NAMES) if nm in legal]
        if not legal_idx:
            return legal[0] if legal else "Stop"
        best = a if a in legal_idx else max(legal_idx, key=lambda i: pi[i])
        name = ACTION_NAMES[best]
        self._last_prior_action = name
        return name

    def _route_tiebreak(self, game_state, world, stats, action):
        """netteam/net_team.py _route_tiebreak, on the numpy search's root statistics. util =
        the mean backed-up utility per visited root move (C++: utility of root_child_heads); it is U, so it
        includes the draw term when DRAW_WEIGHT is set;
        progress = the v8 route features' per-action step toward this agent's route target
        (f[5] = has a task, f[6 + view(a)] = +1 closer / 0 / -1 away)."""
        if TIEBREAK_PACONLY and not game_state.get_agent_state(self.index).is_pacman:
            return action
        if not stats.get("Q") or self._game.routes is None:
            return action
        util = dict((a, q) for a, q in enumerate(stats["Q"]) if stats["N"][a] > 0)
        if len(util) < 2:
            return action
        best = max(util.values())
        near = [a for a, u in util.items() if u >= best - ROUTE_TIEBREAK]
        if len(near) < 2:
            return action
        f = self._game.routes.encode(self._game.position_from(world, self._game._assumed), self.index)
        if f[5] < 0.5:
            return action
        prog = [float(f[6 + GS.view_action(a, self.red)]) for a in range(5)]
        top = max(prog[a] for a in near)
        if action in near and prog[action] == top:
            return action
        return max((a for a in near if prog[a] == top), key=lambda a: util[a])

    def final(self, game_state):
        CaptureAgent.final(self, game_state)
        self._team_context.clear()


def _is_timeout(agent):
    t = sys.exc_info()[0]
    return t is not None and "Timeout" in getattr(t, "__name__", "")
