"""Gumbel MuZero tree search over the four-agent turn order, independent of the
game through a small Game interface."""

import math
from time import perf_counter as _now

NUM_ACTIONS = 5
NORTH, SOUTH, EAST, WEST, STOP = 0, 1, 2, 3, 4
NEG_INF = -1e30
N_HEADVALS = 5
RET_GAMMA = 0.997


def view_action(a, red):
    # Mirror an action into the red team's point of view.
    if red:
        return a
    return {NORTH: SOUTH, SOUTH: NORTH, EAST: WEST, WEST: EAST}.get(a, a)


def view_order(red):
    # Action order as seen from the agent's side of the board.
    return [0, 1, 2, 3, 4] if red else [1, 0, 3, 2, 4]


_VIEW = {True: (0, 1, 2, 3, 4), False: (1, 0, 3, 2, 4)}


def considered_visits_sequence(max_considered, n_sims):
    # Visit schedule for sequential halving over the considered actions.
    if max_considered <= 1:
        return [0] * n_sims
    halving_steps = int(math.ceil(math.log2(float(max_considered))))
    visits = [0] * max_considered
    seq = []
    considered = max_considered
    while len(seq) < n_sims:
        extra = max(1, n_sims // (halving_steps * considered))
        for _ in range(extra):
            for i in range(considered):
                seq.append(visits[i])
            for i in range(considered):
                visits[i] += 1
        considered = max(2, considered // 2)
    return seq[:n_sims]


class SearchConfig(object):
    __slots__ = ("n_sims", "max_considered", "c_visit", "c_scale", "lambda_score",
                 "q_range_floor", "gumbel_noise", "mu_ret", "deadline", "draw_weight")

    def __init__(self, n_sims=128, max_considered=16, c_visit=50.0, c_scale=0.2,
                 lambda_score=0.2, q_range_floor=0.1, gumbel_noise=False, mu_ret=0.0,
                 deadline=None, draw_weight=0.0):
        # Search settings: simulations, scaling constants, deadline, draw weight.
        self.n_sims = n_sims
        self.max_considered = max_considered
        self.c_visit = c_visit
        self.c_scale = c_scale
        self.lambda_score = lambda_score
        self.q_range_floor = q_range_floor
        self.gumbel_noise = gumbel_noise
        self.mu_ret = mu_ret
        self.deadline = deadline
        self.draw_weight = draw_weight


class Game(object):

    def begin_search(self, state, agent):
        # Hook called once at the start of each search.
        pass

    def select_route_branch(self, deaths):
        # Hook: tell the game which agents died on the current path.
        pass

    def route_deaths(self, before, after, mover, action):
        # Hook: which agents died on a step (bitmask).
        return 0

    def legal_actions(self, state, agent):
        # Legal actions for an agent.
        raise NotImplementedError

    def step(self, state, agent, action):
        # Successor state after an action.
        raise NotImplementedError

    def is_terminal(self, state):
        # True if the state ends the game.
        raise NotImplementedError

    def terminal_utility(self, state, agent, lambda_score):
        # Value of a finished game for an agent.
        raise NotImplementedError

    def is_red(self, agent):
        # True if the agent is on the red team.
        raise NotImplementedError

    def agent_cell(self, state, agent):
        # Position of an agent.
        raise NotImplementedError

    def evaluate(self, state, agent, prev):
        # Network policy and value for a state.
        raise NotImplementedError

    def edge_reward(self, before, after, agent):
        # Reward collected on one step.
        return 0.0


class Node(object):
    __slots__ = ("state", "agent", "legal", "logit", "prior", "value", "hv", "terminal",
                 "N", "W", "total_N", "child", "prev", "edge_r", "edge_disc", "route_died", "vorder", "u")

    def __init__(self, state, agent, legal, logit, prior, value, hv, terminal, prev):
        # Search tree node: state, priors, value and per-action visit statistics.
        self.state = state
        self.agent = agent
        self.legal = legal
        self.logit = logit
        self.prior = prior
        self.value = value
        self.u = value
        self.hv = hv
        self.terminal = terminal
        self.prev = prev
        self.N = [0] * NUM_ACTIONS
        self.W = [0.0] * NUM_ACTIONS
        self.total_N = 0
        self.child = [None] * NUM_ACTIONS
        self.route_died = 0
        self.edge_r = 0.0
        self.edge_disc = 1.0
        self.vorder = ()


class Search(object):
    def __init__(self, game, cfg, rng):
        # Hold the game, settings and random generator for one search.
        self.g = game
        self.cfg = cfg
        self.rng = rng
        self.nodes_made = 0
        self._red = [bool(game.is_red(i)) for i in range(4)]

    def make_node(self, state, agent, prev, deaths=0):
        # Create a tree node, evaluating it with the network unless terminal.
        self.nodes_made += 1
        dw = self.cfg.draw_weight
        if self.g.is_terminal(state):
            v = self.g.terminal_utility(state, agent, self.cfg.lambda_score)
            sign = self.g.terminal_utility(state, agent, 0.0)
            hv = [1.0 if sign > 0 else 0.0, 1.0 if sign == 0 else 0.0, 1.0 if sign < 0 else 0.0, 0.0, 0.0]
            node = Node(state, agent, [], [0.0] * NUM_ACTIONS, [0.0] * NUM_ACTIONS, v, hv, True, prev)
            if dw != 0.0:
                node.u = v - dw * hv[1]
            return node
        legal = self.g.legal_actions(state, agent)
        self.g.select_route_branch(deaths)
        logit, value, hv = self.g.evaluate(state, agent, prev)
        prior = self._softmax_legal(logit, legal)
        node = Node(state, agent, legal, logit, prior, value, hv, False, prev)
        if dw != 0.0:
            node.u = value - dw * float(hv[1])
        node.vorder = tuple(legal.index(a) for a in _VIEW[self._red[agent]] if a in legal)
        return node

    @staticmethod
    def _softmax_legal(logit, legal):
        # Softmax of the logits over legal actions only.
        p = [0.0] * NUM_ACTIONS
        if not legal:
            return p
        m = max(logit[a] for a in legal)
        z = 0.0
        for a in legal:
            e = math.exp(logit[a] - m)
            p[a] = e
            z += e
        for a in legal:
            p[a] /= z
        return p

    def completed_q_transformed(self, n):
        # Completed Q-values (unvisited use the mixed value), rescaled for Gumbel.
        sum_prior_visited = 0.0
        sum_pq = 0.0
        for a in range(NUM_ACTIONS):
            if n.N[a] > 0:
                sum_prior_visited += n.prior[a]
                sum_pq += n.prior[a] * (n.W[a] / n.N[a])
        if sum_prior_visited > 0.0:
            mix = (n.u + n.total_N * (sum_pq / sum_prior_visited)) / (1.0 + n.total_N)
        else:
            mix = n.u
        q = [0.0] * NUM_ACTIONS
        qmin, qmax, maxvisit = float("inf"), float("-inf"), 0
        for a in n.legal:
            q[a] = (n.W[a] / n.N[a]) if n.N[a] > 0 else mix
            qmin = min(qmin, q[a])
            qmax = max(qmax, q[a])
            maxvisit = max(maxvisit, n.N[a])
        scale = (self.cfg.c_visit + maxvisit) * self.cfg.c_scale
        rng_ = max(qmax - qmin, self.cfg.q_range_floor)
        out = [0.0] * NUM_ACTIONS
        for a in n.legal:
            out[a] = scale * ((q[a] - qmin) / rng_)
        return out, mix

    def select_interior(self, n):
        # Choose the action at an inner node (Gumbel MuZero deterministic selection).
        N, W, prior, legal, logit = n.N, n.W, n.prior, n.legal, n.logit
        if not legal:
            return None
        vorder = n.vorder
        if not vorder:
            vorder = n.vorder = tuple(legal.index(a) for a in _VIEW[self._red[n.agent]] if a in legal)
        total = n.total_N
        sum_prior_visited = 0.0
        sum_pq = 0.0
        for a in range(NUM_ACTIONS):
            na = N[a]
            if na > 0:
                sum_prior_visited += prior[a]
                sum_pq += prior[a] * (W[a] / na)
        if sum_prior_visited > 0.0:
            mix = (n.u + total * (sum_pq / sum_prior_visited)) / (1.0 + total)
        else:
            mix = n.u
        qmin, qmax = float("inf"), float("-inf")
        maxvisit = 0
        q = []
        for a in legal:
            na = N[a]
            qa = (W[a] / na) if na > 0 else mix
            q.append(qa)
            if qa < qmin:
                qmin = qa
            if qa > qmax:
                qmax = qa
            if na > maxvisit:
                maxvisit = na
        cfg = self.cfg
        scale = (cfg.c_visit + maxvisit) * cfg.c_scale
        rng_ = max(qmax - qmin, cfg.q_range_floor)
        m = NEG_INF
        x = []
        k = 0
        for a in legal:
            xa = logit[a] + scale * ((q[k] - qmin) / rng_)
            x.append(xa)
            if xa > m:
                m = xa
            k += 1
        exp = math.exp
        z = 0.0
        p = []
        for xa in x:
            pa = exp(xa - m)
            p.append(pa)
            z += pa
        best, best_s = None, NEG_INF
        denom = 1.0 + total
        for k in vorder:
            a = legal[k]
            s = p[k] / z - float(N[a]) / denom
            if s > best_s:
                best_s, best = s, a
        return best

    def simulate(self, root, a0):
        # Run one simulation from the root action down to a new leaf and back up.
        path = []
        cur, a = root, a0
        dl = self.cfg.deadline
        while True:
            if dl is not None and _now() > dl and path:
                self._backup_partial(path)
                return
            n = cur
            path.append((n, a))
            if n.child[a] is None:
                before = n.state
                here = self.g.agent_cell(n.state, n.agent)
                prev2 = list(n.prev)
                old = prev2[n.agent]
                prev2[n.agent] = [here[0], here[1], old[0], old[1]]
                child_state = self.g.step(n.state, n.agent, a)
                nxt = (n.agent + 1) % 4
                deaths = n.route_died | self.g.route_deaths(n.state, child_state, n.agent, a)
                child = self.make_node(child_state, nxt, prev2, deaths)
                child.route_died = deaths
                child.edge_r = self.g.edge_reward(before, child_state, n.agent)
                child.edge_disc = RET_GAMMA
                n.child[a] = child
                break
            cur = n.child[a]
            if cur.terminal:
                break
            a = self.select_interior(cur)
        self._backup(path)

    def _backup_partial(self, path):
        # Back up a simulation cut short by the deadline.
        self._backup(path)

    def _backup(self, path):
        # Propagate the leaf value and step rewards up the visited path.
        last_n, last_a = path[-1]
        leaf = last_n.child[last_a]
        mu = self.cfg.mu_ret
        ret = leaf.hv[4]
        base = leaf.value - mu * ret / 40.0
        acc = ret
        red = self._red
        dw = self.cfg.draw_weight
        draw_pen = dw * float(leaf.hv[1]) if dw != 0.0 else 0.0
        for k in range(len(path) - 1, -1, -1):
            n, a = path[k]
            ch = n.child[a]
            nred = red[n.agent]
            sgn = 1.0 if red[ch.agent] == nred else -1.0
            base *= sgn
            v = base
            if mu != 0.0:
                r = ch.edge_r if nred else -ch.edge_r
                acc = r + ch.edge_disc * (sgn * acc)
                v = base + mu * acc / 40.0
            if dw != 0.0:
                v -= draw_pen
            n.N[a] += 1
            n.W[a] += v
            n.total_N += 1


def gumbel_search(game, state, agent, prev, cfg, rng, stats=None):
    # Gumbel MuZero search from a state; returns action, policy, value, node count.
    game.begin_search(state, agent)
    s = Search(game, cfg, rng)
    root = s.make_node(state, agent, prev)
    if root.terminal:
        return STOP, [0.0] * NUM_ACTIONS, root.u, 1

    g = [NEG_INF] * NUM_ACTIONS
    for a in root.legal:
        if cfg.gumbel_noise:
            u = max(rng.random(), 1e-12)
            g[a] = -math.log(-math.log(u))
        else:
            g[a] = 0.0

    if cfg.n_sims <= 0:
        best, best_s = root.legal[0], NEG_INF
        for a in view_order(game.is_red(agent)):
            if a in root.legal and g[a] + root.logit[a] > best_s:
                best_s, best = g[a] + root.logit[a], a
        return best, list(root.prior), root.u, 1

    m = min(cfg.max_considered, len(root.legal))
    order = [a for a in view_order(game.is_red(agent)) if a in root.legal]
    order.sort(key=lambda a: -(g[a] + root.logit[a]))
    order = order[:m]

    if m == 1:
        for _ in range(cfg.n_sims):
            if cfg.deadline is not None and _now() > cfg.deadline:
                break
            s.simulate(root, order[0])
    else:
        seq = considered_visits_sequence(m, cfg.n_sims)
        for t in range(cfg.n_sims):
            if cfg.deadline is not None and _now() > cfg.deadline:
                break
            cv = seq[t]
            sq, _ = s.completed_q_transformed(root)
            best, best_score = None, NEG_INF
            for a in order:
                if root.N[a] != cv:
                    continue
                sc = g[a] + root.logit[a] + sq[a]
                if sc > best_score:
                    best_score, best = sc, a
            if best is None:
                minv = 1 << 30
                for a in order:
                    if root.N[a] < minv:
                        minv, best = root.N[a], a
            s.simulate(root, best)

    sq, mix = s.completed_q_transformed(root)
    maxvisit = max(root.N[a] for a in order)
    best, best_score = order[0], NEG_INF
    for a in order:
        if root.N[a] != maxvisit:
            continue
        sc = g[a] + root.logit[a] + sq[a]
        if sc > best_score:
            best_score, best = sc, a
    mm = max(root.logit[a] + sq[a] for a in root.legal)
    pi = [0.0] * NUM_ACTIONS
    z = 0.0
    for a in root.legal:
        pi[a] = math.exp(root.logit[a] + sq[a] - mm)
        z += pi[a]
    for a in root.legal:
        pi[a] /= z
    if stats is not None:
        stats["N"] = list(root.N)
        stats["Q"] = [root.W[a] / root.N[a] if root.N[a] > 0 else None for a in range(NUM_ACTIONS)]
    return best, pi, mix, s.nodes_made

