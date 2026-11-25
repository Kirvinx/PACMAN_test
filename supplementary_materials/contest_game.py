"""gumbel_search.Game adapter over the contest GameState, plus the encoder Position bridge.

Everything here is contest-legal: Python 3.8, numpy only, single-threaded, no engine internals
beyond the public GameState API.

Cost note that shaped the design: `GameState.deep_copy()` costs ~101 us -- more than the encoder
and net combined -- while `generate_successor()` is ~8 us and already returns a fresh state. The
search must therefore NEVER copy a state; it only ever calls generate_successor.
"""
import numpy as np

from contest.game import Configuration, Directions

from supplementary_materials import gumbel_search as GS
from supplementary_materials import nn_encoder as NE
from supplementary_materials import nn_first_layer
from supplementary_materials import nn_infer
from supplementary_materials import nn_tokens

ACTION_NAMES = ["North", "South", "East", "West", "Stop"]
NAME_TO_ACTION = dict((n, i) for i, n in enumerate(ACTION_NAMES))


def determinize(state, assumed):
    """Place every hidden agent at the given cell and return a usable state.

    Fallback only (my_team_nn.NNAgent._world): under the true-state rules the observation is
    complete. If an engine still nulls `configuration` for enemies out of sight, the engine cannot
    generate moves for them -- `get_legal_actions` raises -- so the search needs a concrete world.
    Costs one deep_copy (~101 us) per move, not per node.
    """
    s = state.deep_copy()
    for i, pos in assumed.items():
        st = s.data.agent_states[i]
        if st.configuration is None and pos is not None:
            st.configuration = Configuration((int(pos[0]), int(pos[1])), Directions.STOP)
            st.is_pacman = ((int(pos[0]) < s.get_walls().width // 2) !=
                            s.is_on_red_team(i))
    return s


class ContestGame(GS.Game):
    def __init__(self, ctx, net, red_team, evaluator_cache=None, lambda_score=0.2,
                 mu_ret=0.52, ret_carry=0.0, shared=None):
        self.ctx = ctx                      # NE.EncoderContext
        self.net = net                      # nn_infer.Net
        self.red = list(red_team)           # per-agent team flag
        self.cache = evaluator_cache
        self.lambda_score = lambda_score
        self.mu_ret = mu_ret
        # material.hpp RET_CARRY (PACSIM_RET_CARRY in the C++): the carry potential a net was
        # TRAINED with, so its aux_ret predicts the shaped return. Must match the net: 0 for
        # data19/gen_0566, 0.5 for data21/data22/data23 nets.
        self.ret_carry = float(ret_carry)
        self._encodes = 0
        self.routes = None
        self.route_died = 0
        # id(food grid backing list) -> (list, fingerprint, food vector or None). The engine
        # never mutates a food list in place once states share it: generate_successor
        # shallow-copies the Grid (same `data` list) and eating/dumping food first calls
        # Grid.copy() (new lists). So one list = one food layout, and holding the reference
        # keeps its id from being reused. Cleared every search (bounded memory).
        self._food_memo = {}
        self._assumed = {}
        self._cap_memo = {}                 # capsule list -> capsule vector; a game has few (they only disappear)
        self._legal_memo = {}               # (pos, direction) -> sorted legal actions (walls are fixed in a game)
        # fingerprint -> small int (see _food_entry); the cache's own numbering when there is a cache
        self._food_ids = evaluator_cache.food_ids if evaluator_cache is not None else {}
        if net.input_size == NE.INPUT_SIZE:
            from supplementary_materials.nn_routes import RouteInputs
            self.routes = RouteInputs(ctx)
        # `shared` (a dict): teammates use one set of memos. Agents run one at a time, so scratch buffers can be shared.
        shared = {} if shared is None else shared
        if "first_layer" not in shared:
            shared["first_layer"] = nn_first_layer.FirstLayer(ctx, net.W1, net.b1)
            if isinstance(net, nn_infer.EntityNet):
                shared["entity"] = nn_infer.EntityEvaluator(net, nn_tokens.TokenContext(ctx))
        self.first_layer = shared["first_layer"]
        # entity-attention net: tokens are built here, from the same Position as the encoder's input
        self.entity = shared.get("entity")
        self.tokens = self.entity.tokens if self.entity is not None else None

    def begin_search(self, state, agent):
        self.route_died = 0
        self._food_memo = {}
        if self.routes is not None:
            self.routes.prepare(self.position_from(state, self._assumed), agent)

    def select_route_branch(self, deaths):
        self.route_died = deaths

    def route_deaths(self, before, after, mover, action):
        if self.routes is None:
            return 0
        deaths = 0
        dx, dy = ((0,1),(0,-1),(1,0),(-1,0),(0,0))[action]
        olds, news = before.data.agent_states, after.data.agent_states
        for a in range(4):
            old = olds[a]
            new = news[a]
            q = None
            if a != mover and new.configuration is old.configuration:
                # Same Configuration object => same cell, so q == p == expected (the engine
                # replaces it on every move and respawn; its one in-place edit only snaps the
                # position to the identical integer cell). Saves two position reads per unmoved agent.
                moved_wrong = False
            else:
                p = before.get_agent_position(a)
                q = after.get_agent_position(a)
                expected = (p[0]+dx, p[1]+dy) if a == mover else p
                moved_wrong = q != expected
            # Contest movement uses unit steps, including frightened ghosts.
            lost = new.num_carrying < old.num_carrying and new.num_returned == old.num_returned
            if moved_wrong or lost:
                deaths |= 1 << a
            elif old.scared_timer and not new.scared_timer:
                if q is None:
                    q = after.get_agent_position(a)
                if q != new.start.get_position():
                    continue
                # A frightened ghost can be captured ON its spawn cell: no jump
                # or lost food reveals it, and timer=1 also resembles expiry.
                for enemy in range(4):
                    if self.red[enemy] == self.red[a] or mover not in (a, enemy):
                        continue
                    if (after.get_agent_state(enemy).is_pacman and
                            after.get_agent_position(enemy) == q):
                        deaths |= 1 << a
                        break
        return deaths

    # ---- game interface -------------------------------------------------------------
    def legal_actions(self, state, agent):
        """Memoised on the agent's (position, direction): the stock rules read only those and the fixed walls
        (Actions.get_possible_actions). The list is shared and never mutated by the search."""
        conf = state.data.agent_states[agent].configuration
        if conf is None:
            return sorted(NAME_TO_ACTION[a] for a in state.get_legal_actions(agent))
        key = (conf.pos, conf.direction)
        legal = self._legal_memo.get(key)
        if legal is None:
            legal = self._legal_memo[key] = sorted(NAME_TO_ACTION[a] for a in state.get_legal_actions(agent))
        return legal

    def step(self, state, agent, action):
        return state.generate_successor(agent, ACTION_NAMES[action])

    def is_terminal(self, state):
        return state.is_over() or state.data.timeleft <= 0

    def terminal_utility(self, state, agent, lambda_score):
        z = state.get_score() if self.red[agent] else -state.get_score()
        sign = 1.0 if z > 0 else (-1.0 if z < 0 else 0.0)
        return sign + lambda_score * max(-40, min(40, z)) / 40.0

    def is_red(self, agent):
        return self.red[agent]

    def agent_cell(self, state, agent):
        p = state.get_agent_position(agent)
        return (int(p[0]), int(p[1])) if p is not None else (-1, -1)

    # ---- encoding + evaluation ------------------------------------------------------
    def _state_key(self, state):
        """What the evaluation cache's key says about the position."""
        return (tuple(self._read_agents(state)), self._food_entry(state)[1], tuple(state.data.capsules),
                state.data.score, state.data.timeleft)

    def _read_agents(self, state):
        """One pass over the agents, for the cache key and the Position: (cell, is_pacman, scared, carrying, returned)."""
        idx = self.ctx_index
        out = []
        for i, st in enumerate(state.data.agent_states):
            conf = st.configuration
            if conf is None:             # hidden: only with an engine that ignores the true-state hook
                p = self._assumed[i]
            else:
                p = conf.pos
            out.append((idx[(int(p[0]), int(p[1]))], bool(st.is_pacman), int(st.scared_timer), int(st.num_carrying),
                        int(st.num_returned)))
        return out

    def _capsule_mask(self, capsules):
        """Capsule vector for a capsule list, memoised: shared and read-only, like the food vector."""
        key = tuple(capsules)
        cap = self._cap_memo.get(key)
        if cap is None:
            idx = self.ctx_index
            cap = np.zeros(self.ctx.n, bool)
            for (x, y) in capsules:
                c = idx.get((int(x), int(y)))
                if c is not None:
                    cap[c] = True
            cap.flags.writeable = False
            self._cap_memo[key] = cap
        return cap

    def _position(self, state, agents):
        """`agents` from _read_agents.

        Food and capsules are read straight off the Grid's backing `data` with numpy rather than
        via `as_list()`. `as_list()` walks all ~600 cells building position tuples (28 us).
        """
        grid = self.ctx.grid                      # (W, H) cell ids, -1 on walls
        # `state.data.food` is the FULL grid and free to reach; get_red_food()/get_blue_food()
        # each build a half-grid copy at ~14 us. Verified identical: full == red | blue.
        entry = self._food_entry(state)
        food = entry[2]
        if food is None:
            mask = np.asarray(entry[0], bool)
            ids = grid[mask]
            food = np.zeros(self.ctx.n, bool)
            food[ids[ids >= 0]] = True
            food.flags.writeable = False      # shared between Positions: read-only
            entry[2] = food
        lists = c, p, s, n, r = tuple(zip(*agents))
        pos = NE.Position(c, p, s, n, r, food, self._capsule_mask(state.data.capsules),
                          state.data.score, state.data.timeleft)
        pos.lists = lists
        return pos

    def position_from(self, state, assumed):
        """`assumed` maps agent -> (x, y) for agents whose position is hidden."""
        self._assumed = assumed
        return self._position(state, self._read_agents(state))

    @staticmethod
    def _food_fingerprint(state):
        """Cheap, exact identifier for the food layout.

        `tuple(map(tuple, state.data.food.data))` is a C-level walk of the backing lists at
        ~1.0 us. The alternatives were all far worse: `as_list()` 28 us, `pack_bits()` 116 us,
        and `get_red_food()` alone is 14 us because it builds a half-grid COPY. This runs on
        EVERY evaluation, cache hits included, so it must be cheap or the cache is pointless --
        the first version cost 74 us per key, making a "hit" dearer than most of the work it
        was supposed to skip.
        """
        return tuple(map(tuple, state.data.food.data))

    def _food_entry(self, state):
        """[data, fingerprint, food vector] for this state's food layout, memoised per backing
        list (see _food_memo). Fingerprint is exactly _food_fingerprint(state)."""
        data = state.data.food.data
        entry = self._food_memo.get(id(data))
        if entry is None or entry[0] is not data:
            # 2026-11-13: the key carries a small int per fingerprint instead of the ~600-element tuple, which every
            # cache lookup used to re-hash (tuple hashes are not cached). One id per distinct fingerprint, for the
            # whole cache lifetime: equal ids <=> equal food grids.
            fp = tuple(map(tuple, data))
            ids = self._food_ids
            fid = ids.get(fp)
            if fid is None:
                fid = ids[fp] = len(ids)
            entry = [data, fid, None]
            self._food_memo[id(data)] = entry
        return entry

    def evaluate(self, state, agent, prev):
        """Returns (engine-action logits, value, headvals).

        The policy head is in CANONICAL-VIEW order: for blue, North/South and East/West are
        swapped, because the encoder point-reflects the board so "my home is on the left" holds
        for both teams. nn.cpp de-views it with
            prior[a] = softmax(policy[view_action(a, red)])
        Using the head directly as engine actions silently mislabels every blue node's prior --
        and since the turn cycle alternates teams, that corrupts half the tree even when the
        ROOT is red.
        """
        key = None
        agents = self._read_agents(state)
        if self.cache is not None:
            key = ((tuple(agents), self._food_entry(state)[1], tuple(state.data.capsules), state.data.score,
                    state.data.timeleft), agent, tuple(prev[agent]), tuple(prev[(agent + 2) % 4]),
                   self.routes.key(agent, self.route_died) if self.routes else None)
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        pos = self._position(state, agents)
        route = self.routes.encode(pos, agent, self.route_died) if self.routes else None
        raw = self.first_layer.compute(pos, agent, prev, route)
        self._encodes += 1
        # NO legal_mask here: the mask is in ENGINE action space while the policy head is in
        # VIEW space, so masking the head directly zeroes the wrong entries for blue. nn.cpp
        # de-views and masks together off the RAW head; the search's own softmax-over-legal
        # then handles masking, so passing a mask here is both redundant and wrong.
        if self.entity is not None:
            raw_policy, hv = self.entity.evaluate(raw, pos, agent)
            value = hv[0] - hv[2] + self.lambda_score * hv[3] / 40.0 + self.mu_ret * hv[4] / 40.0
        else:
            out = self.net.forward_raw(raw)
            hv = [float(v) for v in nn_infer.head_values(out)]
            value = hv[0] - hv[2] + self.lambda_score * hv[3] / 40.0 + self.mu_ret * hv[4] / 40.0
            raw_policy = out["policy"].tolist()
        red = self.red[agent]
        # the policy head is in canonical-view order: de-view (blue swaps N/S and E/W)
        logit = raw_policy if red else [raw_policy[1], raw_policy[0], raw_policy[3], raw_policy[2], raw_policy[4]]
        res = (logit, value, hv)
        if key is not None:
            self.cache.put(key, res)
        return res

    def _phi(self, state, terminal):
        """material.hpp material_phi: RET_CARRY * (red carried - blue carried); 0 at terminals."""
        if terminal or self.ret_carry == 0.0:
            return 0.0
        p = 0
        red = self.red
        for j, st in enumerate(state.data.agent_states):     # = get_agent_state(j), without the method calls
            c = int(st.num_carrying)
            p += c if red[j] else -c
        return self.ret_carry * p

    def edge_reward(self, before, after, agent):
        """material.hpp material_reward_red, red perspective: score change + gamma*Phi(after) -
        Phi(before) (potential-based carry shaping; with ret_carry 0 just the score change).
        The backup must ACCUMULATE this (r + gamma*ret(child)) rather than copy the child's ret
        head -- copying drops every reward collected inside the tree.
        """
        r = float(after.data.score - before.data.score)
        if self.ret_carry == 0.0:
            return r
        return r + GS.RET_GAMMA * self._phi(after, self.is_terminal(after)) - self._phi(before, False)
