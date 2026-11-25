"""numpy twin of sim/csrc/mcts.cpp -- Gumbel AlphaZero search over the 4-agent turn cycle.

Follows mctx: root selection is `gumbel_muzero_policy` driven by the considered-visits sequence
from sequential halving, interior nodes use `gumbel_muzero_interior_action_selection`, and the
q-transform is `qtransform_completed_by_mix_value`.

The algorithm is kept free of any game types: everything it touches goes through a `Game`
adapter (below). That is what lets the SAME code be conformance-tested against the C++ on the
sim and then run on the contest GameState at deployment.

Two things that are easy to get wrong and are load-bearing:

  * **Backup accumulates the ret head, it does not copy it.** `aux_ret` estimates material AHEAD
    of a node, so an edge is worth `r(s,a) + gamma*ret(s')`. Copying it drops every reward
    collected inside the tree, asymmetrically: the branch that ate a dot loses it while the
    sibling that left it on the board keeps it. wdl/score predict the FINAL outcome, which is
    absolute, so they only flip sign.
  * **Consecutive movers are on opposite teams**, so values negate across a ply. The sign is
    derived from the two nodes' teams rather than assumed, which also keeps it correct if the
    adapter ever folds several plies into one edge.
  * **Draw term (`draw_weight`, 2026-11-14)**: the contest scores 3/1/0, which is not zero-sum. The
    zero-sum value Z still negates; the draw probability D (head 1) is the same for both teams and is
    never negated or discounted. Each mover compares moves with U = Z - draw_weight * D (mirrors
    mcts.hpp SearchConfig::draw_weight). 0 = the original search, bit for bit.

Deployment runs with `gumbel_noise=False`: the noise is TRAINING exploration and measured to cost
~2-4 win points against my_team when left on.
"""
import math
from time import perf_counter as _now

NUM_ACTIONS = 5
NORTH, SOUTH, EAST, WEST, STOP = 0, 1, 2, 3, 4
NEG_INF = -1e30
N_HEADVALS = 5
RET_GAMMA = 0.997


def view_action(a, red):
    """Action index as seen in the canonical view (N<->S, E<->W for blue)."""
    if red:
        return a
    return {NORTH: SOUTH, SOUTH: NORTH, EAST: WEST, WEST: EAST}.get(a, a)


def view_order(red):
    return [0, 1, 2, 3, 4] if red else [1, 0, 3, 2, 4]


_VIEW = {True: (0, 1, 2, 3, 4), False: (1, 0, 3, 2, 4)}


def considered_visits_sequence(max_considered, n_sims):
    """mctx seq_halving.get_sequence_of_considered_visits -- reproduced exactly."""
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
        self.n_sims = n_sims
        self.max_considered = max_considered
        self.c_visit = c_visit
        self.c_scale = c_scale
        self.lambda_score = lambda_score
        self.q_range_floor = q_range_floor
        self.gumbel_noise = gumbel_noise
        self.mu_ret = mu_ret
        self.deadline = deadline          # time.perf_counter() value; checked per simulation
        self.draw_weight = draw_weight    # U = Z - draw_weight * P_draw; 3/1/0 = wdl weight / 3; 0 = off


class Game(object):
    """What the search needs from a position. Implement for the sim and for the contest."""

    def begin_search(self, state, agent):
        pass

    def select_route_branch(self, deaths):
        pass

    def route_deaths(self, before, after, mover, action):
        return 0

    def legal_actions(self, state, agent):
        raise NotImplementedError

    def step(self, state, agent, action):
        """Return a NEW state; must not mutate `state`."""
        raise NotImplementedError

    def is_terminal(self, state):
        raise NotImplementedError

    def terminal_utility(self, state, agent, lambda_score):
        raise NotImplementedError

    def is_red(self, agent):
        raise NotImplementedError

    def agent_cell(self, state, agent):
        raise NotImplementedError

    def evaluate(self, state, agent, prev):
        """-> (logits[5], value, headvals[5]). Values are for `agent`'s team."""
        raise NotImplementedError

    def edge_reward(self, before, after, agent):
        """Red-perspective material change across this edge (0 when mu_ret is 0)."""
        return 0.0


class Node(object):
    __slots__ = ("state", "agent", "legal", "logit", "prior", "value", "hv", "terminal",
                 "N", "W", "total_N", "child", "prev", "edge_r", "edge_disc", "route_died", "vorder", "u")

    def __init__(self, state, agent, legal, logit, prior, value, hv, terminal, prev):
        self.state = state
        self.agent = agent
        self.legal = legal                 # list of legal action indices
        self.logit = logit
        self.prior = prior
        self.value = value                 # zero-sum Z for the acting team (negated by the backup)
        self.u = value                     # the mover's utility U = Z - draw_weight * P_draw (make_node)
        self.hv = hv
        self.terminal = terminal
        self.prev = prev                   # history snapshot used to encode this node
        self.N = [0] * NUM_ACTIONS
        self.W = [0.0] * NUM_ACTIONS
        self.total_N = 0
        self.child = [None] * NUM_ACTIONS
        self.route_died = 0
        self.edge_r = 0.0
        self.edge_disc = 1.0
        self.vorder = ()                   # positions in `legal`, in view order (select_interior's tie-break scan)


class Search(object):
    def __init__(self, game, cfg, rng):
        self.g = game
        self.cfg = cfg
        self.rng = rng
        self.nodes_made = 0
        self._red = [bool(game.is_red(i)) for i in range(4)]     # team per agent, read in the hot loops

    # ---- node construction ----------------------------------------------------------
    def make_node(self, state, agent, prev, deaths=0):
        self.nodes_made += 1
        dw = self.cfg.draw_weight
        if self.g.is_terminal(state):
            v = self.g.terminal_utility(state, agent, self.cfg.lambda_score)
            # the outcome as heads [win, draw, loss, 0, 0] (mcts.cpp eval_node): the draw term needs P_draw = 1
            # at a drawn terminal; ret stays 0 and score is unused here. sign = utility with lambda 0.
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

    # ---- mctx _compute_mixed_value + completion + rescale ---------------------------
    def completed_q_transformed(self, n):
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

    # ---- interior: argmax_a [ pi'(a) - N(a)/(1+sum N) ] -----------------------------
    def select_interior(self, n):
        """completed_q_transformed + the selection rule, inlined (2026-10-10: the hottest
        Python in the search). Every float operation and its ORDER is unchanged -- the sums
        run 0..4 / in n.legal order exactly as before -- so results are bit-identical.

        2026-11-13: per-legal-action lists instead of five-slot ones (min/max/q/x/p loops in `legal` order as
        before), explicit float loops for the sums (NOT sum(): Python 3.12 compensates), and the view-order tie-break
        scan over a per-node index list instead of `a not in legal` tests. Plain loops: list comprehensions measured
        slower on Python 3.8."""
        N, W, prior, legal, logit = n.N, n.W, n.prior, n.legal, n.logit
        if not legal:
            return None
        vorder = n.vorder
        if not vorder:                     # a node not built by make_node
            vorder = n.vorder = tuple(legal.index(a) for a in _VIEW[self._red[n.agent]] if a in legal)
        total = n.total_N
        sum_prior_visited = 0.0
        sum_pq = 0.0
        for a in range(NUM_ACTIONS):       # 0..4 as before, whatever order `legal` has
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
        # the C++ scans actions in VIEW order, which decides ties -- reproduce it or the two
        # searches diverge on every tie, which is common early when all Q are equal.
        for k in vorder:
            a = legal[k]
            s = p[k] / z - float(N[a]) / denom
            if s > best_s:
                best_s, best = s, a
        return best

    # ---- one simulation below root child a0 ------------------------------------------
    def simulate(self, root, a0):
        """A deadline checked only BETWEEN simulations bounds overshoot by one whole simulation,
        which under memory contention was observed at ~500 ms. Checking per descent step bounds
        it by one node expansion (~250 us) instead. The path built so far is still backed up, so
        an interrupted simulation degrades the estimate rather than corrupting the tree."""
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
                # History must record where the agent WAS, not where it lands. mcts.cpp sets
                #     H2.prev[agent][1] = H2.prev[agent][0];
                #     H2.prev[agent][0] = cell;          // still PRE-step
                # then steps. Taking the post-step cell shifts the whole history by one ply at
                # every node, which is invisible at 16 sims and wrecks the tree by 128.
                here = self.g.agent_cell(n.state, n.agent)
                # inner lists are never mutated (every update replaces one), so a shallow copy suffices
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
        """Use the reached child's estimate with the normal sign/reward backup.

        The deadline check runs before appending the next edge, so every edge in
        path already has a child. Treat that child as a leaf; skipping the normal
        backup used to reverse its perspective and discard accumulated rewards.
        """
        self._backup(path)

    def _backup(self, path):
        """2026-11-13: the copied head values were updated per edge (win/loss swap, score and return negation) but
        never read; only the return accumulator `acc` and the sign matter. Same float operations in the same order.

        2026-11-14 draw term: the leaf's draw probability is the same for both teams, so every edge gets the same
        penalty draw_weight * P_draw subtracted, after the zero-sum part has been negated and the return
        accumulated (mcts.cpp simulate). W then holds each mover's U with the same weights as Z."""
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
    """Returns (action, pi, root_value, n_nodes). If `stats` is a dict, it also receives the
    root's per-action visits "N" and mean backed-up utility "Q" (None where unvisited) -- the
    C++ result's visits and root_q, which the route tie-break reads. root_value and Q are the mover's
    utility U, so they include the draw term when cfg.draw_weight is set."""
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
    order.sort(key=lambda a: -(g[a] + root.logit[a]))       # stable: keeps view order on ties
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
                # schedule/visit mismatch (simulations can end early on terminals)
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
    # improved policy: softmax(logit + sigma(q)) over legal actions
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

