"""Adapter that lets the search run on the contest GameState: legal moves,
successor states, rewards and cached network evaluation."""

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
    # Copy the state and place unseen agents at the given assumed cells.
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
        # Wrap the contest engine as a search game backed by the network.
        self.ctx = ctx
        self.net = net
        self.red = list(red_team)
        self.cache = evaluator_cache
        self.lambda_score = lambda_score
        self.mu_ret = mu_ret
        self.ret_carry = float(ret_carry)
        self._encodes = 0
        self.routes = None
        self.route_died = 0
        self._food_memo = {}
        self._assumed = {}
        self._cap_memo = {}
        self._legal_memo = {}
        self._food_ids = evaluator_cache.food_ids if evaluator_cache is not None else {}
        if net.input_size == NE.INPUT_SIZE:
            from supplementary_materials.nn_routes import RouteInputs
            self.routes = RouteInputs(ctx)
        shared = {} if shared is None else shared
        if "first_layer" not in shared:
            shared["first_layer"] = nn_first_layer.FirstLayer(ctx, net.W1, net.b1)
            if isinstance(net, nn_infer.EntityNet):
                shared["entity"] = nn_infer.EntityEvaluator(net, nn_tokens.TokenContext(ctx))
        self.first_layer = shared["first_layer"]
        self.entity = shared.get("entity")
        self.tokens = self.entity.tokens if self.entity is not None else None

    def begin_search(self, state, agent):
        # Reset per-search memos and plan the food routes from the root.
        self.route_died = 0
        self._food_memo = {}
        if self.routes is not None:
            self.routes.prepare(self.position_from(state, self._assumed), agent)

    def select_route_branch(self, deaths):
        # Record which agents have died so route inputs know the plan broke.
        self.route_died = deaths

    def route_deaths(self, before, after, mover, action):
        # Bitmask of agents that died (were sent home) on this step.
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
                moved_wrong = False
            else:
                p = before.get_agent_position(a)
                q = after.get_agent_position(a)
                expected = (p[0]+dx, p[1]+dy) if a == mover else p
                moved_wrong = q != expected
            lost = new.num_carrying < old.num_carrying and new.num_returned == old.num_returned
            if moved_wrong or lost:
                deaths |= 1 << a
            elif old.scared_timer and not new.scared_timer:
                if q is None:
                    q = after.get_agent_position(a)
                if q != new.start.get_position():
                    continue
                for enemy in range(4):
                    if self.red[enemy] == self.red[a] or mover not in (a, enemy):
                        continue
                    if (after.get_agent_state(enemy).is_pacman and
                            after.get_agent_position(enemy) == q):
                        deaths |= 1 << a
                        break
        return deaths

    def legal_actions(self, state, agent):
        # Legal action indices for an agent, memoised by position and direction.
        conf = state.data.agent_states[agent].configuration
        if conf is None:
            return sorted(NAME_TO_ACTION[a] for a in state.get_legal_actions(agent))
        key = (conf.pos, conf.direction)
        legal = self._legal_memo.get(key)
        if legal is None:
            legal = self._legal_memo[key] = sorted(NAME_TO_ACTION[a] for a in state.get_legal_actions(agent))
        return legal

    def step(self, state, agent, action):
        # Apply one action and return the successor state.
        return state.generate_successor(agent, ACTION_NAMES[action])

    def is_terminal(self, state):
        # True when the game is over or out of time.
        return state.is_over() or state.data.timeleft <= 0

    def terminal_utility(self, state, agent, lambda_score):
        # Final value for an agent: win/draw/loss sign plus a small score term.
        z = state.get_score() if self.red[agent] else -state.get_score()
        sign = 1.0 if z > 0 else (-1.0 if z < 0 else 0.0)
        return sign + lambda_score * max(-40, min(40, z)) / 40.0

    def is_red(self, agent):
        # True if the agent is on the red team.
        return self.red[agent]

    def agent_cell(self, state, agent):
        # Agent position as integers, or (-1, -1) if unknown.
        p = state.get_agent_position(agent)
        return (int(p[0]), int(p[1])) if p is not None else (-1, -1)

    def _state_key(self, state):
        # Hashable key that identifies a game state.
        return (tuple(self._read_agents(state)), self._food_entry(state)[1], tuple(state.data.capsules),
                state.data.score, state.data.timeleft)

    def _read_agents(self, state):
        # Per-agent tuple: cell index, pacman flag, scared timer, carrying, returned.
        idx = self.ctx_index
        out = []
        for i, st in enumerate(state.data.agent_states):
            conf = st.configuration
            if conf is None:
                p = self._assumed[i]
            else:
                p = conf.pos
            out.append((idx[(int(p[0]), int(p[1]))], bool(st.is_pacman), int(st.scared_timer), int(st.num_carrying),
                        int(st.num_returned)))
        return out

    def _capsule_mask(self, capsules):
        # Boolean cell mask of the remaining capsules (memoised).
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
        # Build the encoder's Position object from a state.
        grid = self.ctx.grid
        entry = self._food_entry(state)
        food = entry[2]
        if food is None:
            mask = np.asarray(entry[0], bool)
            ids = grid[mask]
            food = np.zeros(self.ctx.n, bool)
            food[ids[ids >= 0]] = True
            food.flags.writeable = False
            entry[2] = food
        lists = c, p, s, n, r = tuple(zip(*agents))
        pos = NE.Position(c, p, s, n, r, food, self._capsule_mask(state.data.capsules),
                          state.data.score, state.data.timeleft)
        pos.lists = lists
        return pos

    def position_from(self, state, assumed):
        # Position for a state, using the given cells for unseen agents.
        self._assumed = assumed
        return self._position(state, self._read_agents(state))

    @staticmethod
    def _food_fingerprint(state):
        # Hashable copy of the food grid.
        return tuple(map(tuple, state.data.food.data))

    def _food_entry(self, state):
        # Memoised food id and mask for the state's food grid.
        data = state.data.food.data
        entry = self._food_memo.get(id(data))
        if entry is None or entry[0] is not data:
            fp = tuple(map(tuple, data))
            ids = self._food_ids
            fid = ids.get(fp)
            if fid is None:
                fid = ids[fp] = len(ids)
            entry = [data, fid, None]
            self._food_memo[id(data)] = entry
        return entry

    def evaluate(self, state, agent, prev):
        # Network evaluation (policy logits, value, head values), with caching.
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
        if self.entity is not None:
            raw_policy, hv = self.entity.evaluate(raw, pos, agent)
            value = hv[0] - hv[2] + self.lambda_score * hv[3] / 40.0 + self.mu_ret * hv[4] / 40.0
        else:
            out = self.net.forward_raw(raw)
            hv = [float(v) for v in nn_infer.head_values(out)]
            value = hv[0] - hv[2] + self.lambda_score * hv[3] / 40.0 + self.mu_ret * hv[4] / 40.0
            raw_policy = out["policy"].tolist()
        red = self.red[agent]
        logit = raw_policy if red else [raw_policy[1], raw_policy[0], raw_policy[3], raw_policy[2], raw_policy[4]]
        res = (logit, value, hv)
        if key is not None:
            self.cache.put(key, res)
        return res

    def _phi(self, state, terminal):
        # Shaping potential: food carried by red minus food carried by blue.
        if terminal or self.ret_carry == 0.0:
            return 0.0
        p = 0
        red = self.red
        for j, st in enumerate(state.data.agent_states):
            c = int(st.num_carrying)
            p += c if red[j] else -c
        return self.ret_carry * p

    def edge_reward(self, before, after, agent):
        # Reward on one step: score change plus the carried-food shaping term.
        r = float(after.data.score - before.data.score)
        if self.ret_carry == 0.0:
            return r
        return r + GS.RET_GAMMA * self._phi(after, self.is_terminal(after)) - self._phi(before, False)
