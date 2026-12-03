"""2Pac contest agent: each move runs a Gumbel MuZero tree search guided by a
neural network (policy and value) and plays the best action found."""

import os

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

MOVE_BUDGET = float(os.environ.get("NN_MOVE_BUDGET", "0.65"))
N_SIMS = int(os.environ.get("NN_SIMS", "256"))
Q_FLOOR = float(os.environ.get("NN_Q_FLOOR", "0.4"))
LAMBDA = float(os.environ.get("NN_LAMBDA", "0.4"))
MU = float(os.environ.get("NN_MU", "1.04"))
DRAW_WEIGHT = float(os.environ.get("NN_DRAW_WEIGHT", "0.3333333333"))
WEIGHTS_MODULE = os.environ.get("NN_WEIGHTS_MODULE", "")
RET_CARRY = float(os.environ.get("NN_RET_CARRY", "0.5"))
ROUTE_TIEBREAK = float(os.environ.get("NN_ROUTE_TIEBREAK", "0"))
TIEBREAK_PACONLY = os.environ.get("NN_TIEBREAK_PACONLY", "1") == "1"
HISTORY = os.environ.get("NN_HISTORY", "full")
if HISTORY not in HISTORY_MODES:
    raise ValueError("NN_HISTORY must be one of %s" % (HISTORY_MODES,))


def create_team(first_index, second_index, is_red, first="NNAgent", second="NNAgent",
                num_training=0, params=None):
    # Build the two agents and give them one shared team context.
    agents = [NNAgent(first_index), NNAgent(second_index)]
    shared = {}
    for agent in agents:
        agent._team_context = shared
    return agents


class _TeamCtx(object):

    def __init__(self, agent, game_state):
        # Per-team state: map encoder, network, evaluation cache and move history.
        self.encoder = _build_encoder(game_state, agent)
        self.net = _load_net()
        self.cache = EvalCache(capacity=120000)
        self.history = HistoryTracker([game_state.get_initial_agent_position(i) for i in range(4)],
                                      game_state.data.timeleft)
        self.prev = self.history.prev
        self.last_seen = dict((i, tuple(game_state.get_initial_agent_position(i)))
                              for i in range(4))
        self.warned = False
        self.inference = {}
        self.fallbacks = 0


def _load_net():
    # Load the embedded network weights and check they match this encoder.
    import importlib
    module = WEIGHTS_MODULE or "supplementary_materials.nn_weights"
    net = nn_infer.net_from_module(importlib.import_module(module))
    if (net.encoder_version, net.input_size) != (NE.ENCODER_VERSION, NE.INPUT_SIZE):
        raise ValueError("checkpoint encoder v%d/%d inputs does not match deployment v%d/%d" %
                         (net.encoder_version, net.input_size, NE.ENCODER_VERSION, NE.INPUT_SIZE))
    return net


def _build_encoder(game_state, agent):
    # Precompute maze distances and map topology used by the encoder.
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
        pocket_id=np.array([topo.pocket_id.get(c, -1) for c in cells], np.int32),
        pocket_exits=[[idx[e] for e in ex if e in idx] for ex in topo.pocket_exits])
    ctx.index = idx
    return ctx


class NNAgent(CaptureAgent):

    def observation_function(self, game_state):
        # Return the observation unchanged.
        return game_state

    def register_initial_state(self, game_state):
        # Set up the shared context and search game, and warm up the network.
        CaptureAgent.register_initial_state(self, game_state)
        shared = getattr(self, "_team_context", None)
        if shared is None:
            shared = self._team_context = {}
        ctx = shared.get("ctx")
        if ctx is None:
            ctx = _TeamCtx(self, game_state)
            shared["ctx"] = ctx
        self.ctx = ctx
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
        try:
            self._game.begin_search(game_state, self.index)
            self._game.evaluate(game_state, self.index, self.ctx.prev)
        except Exception:
            pass

    def choose_action(self, game_state):
        # Pick a move by search; fall back to a safe legal move on error.
        t0 = time.perf_counter()
        legal = game_state.get_legal_actions(self.index)
        self.ctx.history.before_search(self.index, game_state.data.timeleft)
        try:
            name = self._choose(game_state, t0, legal)
        except Exception:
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
        # Update the move history after choosing an action.
        p = game_state.get_agent_position(self.index)
        if p is None:
            return
        next_cell = self._next_enemy_cell(game_state, action) if HISTORY == "full" else None
        self.ctx.history.after_move(self.index, p, next_cell, game_state.data.timeleft)

    def _next_enemy_cell(self, game_state, action):
        # Where the next enemy would stand after our move (for the history).
        try:
            return game_state.generate_successor(self.index, action).get_agent_position((self.index + 1) % 4)
        except Exception:
            if _is_timeout(self):
                raise
            return None

    def _world(self, game_state):
        # Return the state to search on; unseen enemies go to their last-seen cells.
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
        # Run the Gumbel search and return the chosen legal action name.
        ctx = self.ctx
        world = self._world(game_state)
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
        # Among near-equal moves, prefer the one that best follows the food route.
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
        # End-of-game cleanup of the shared team context.
        CaptureAgent.final(self, game_state)
        self._team_context.clear()


def _is_timeout(agent):
    # True if the exception being handled is the engine's timeout.
    t = sys.exc_info()[0]
    return t is not None and "Timeout" in getattr(t, "__name__", "")
