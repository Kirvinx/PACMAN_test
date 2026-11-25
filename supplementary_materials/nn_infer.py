"""numpy twin of sim/csrc/nn.cpp -- the forward pass the deployed agent runs.

Contract (must match nn.hpp exactly):
    h1 = relu(W1 x + b1);  h2 = relu(W2 h1 + b2) + h1;  h3 = relu(W3 h2 + b3);  heads on h3

Measured facts this file is built around (all SINGLE-THREADED; the contest gives 1 core and
multithreading is disqualifying, so the caller must cap BLAS threads BEFORE importing numpy):

  * W1 is 82% of the forward -- 44 of 53 us. W2/W3/heads together are ~4 us. Cost scales
    EXACTLY linearly with input size, so shrinking the encoder is the lever that matters.
  * numpy does NOT skip zeros. The C++ NNUE sparse accumulator (nn.hpp:66) does not port:
    fancy-indexing the nonzero rows measured ~9x SLOWER than a dense matmul, because the
    gather copies. Stay dense.
  * Preallocated `out=` buffers and in-place relu measured 0.97x -- no help; allocation is
    noise next to streaming 4.6 MB. Kept simple instead.
  * Weight LAYOUT is near-irrelevant on one core (the matrix is L3-resident): (hidden, input)
    C-order 57 us vs (input, hidden) 50 us. An earlier 36x "layout effect" was an artifact of
    20-thread BLAS thrashing a strided pattern, not a real single-core effect.

Only 4 of the 8 heads are read during search (NN_HEAD_FOR_SEARCH in nn.hpp): policy, wdl,
score, aux_ret. The rest are trunk-only auxiliaries and are never evaluated here.
"""
import array
import base64
import zlib

import numpy as np

HEADS = [("policy", 5), ("wdl", 3), ("score", 41), ("aux_score100", 21), ("aux_death20", 2),
         ("aux_bank100", 13), ("aux_ret", 41)]
SEARCH_HEADS = ("policy", "wdl", "score", "aux_ret")
SCORE_BINS = np.arange(-40, 41, 2, dtype=np.float32)
RET_BINS = np.arange(-40, 41, 2, dtype=np.float32)


def load_embedded(mod):
    """Decode the zlib+base64 blob written by train/export.py's to_py()."""
    raw = zlib.decompress(base64.b64decode("".join(mod.BLOB)))
    flat = np.frombuffer(raw, dtype=np.float32)
    out, off = {}, 0
    for name, shape in zip(mod.NAMES, mod.SHAPES):
        k = int(np.prod(shape))
        out[name] = flat[off:off + k].reshape(shape)
        off += k
    if off != flat.size:
        raise ValueError("blob size %d != consumed %d" % (flat.size, off))
    return out, int(mod.ENCODER_VERSION), int(mod.CONFIG_HASH)


def load_npz(path):
    z = np.load(path)
    meta = z["meta"]
    return {k: z[k] for k in z.files if k != "meta"}, int(meta[0]), int(meta[1])


def net_from_module(mod):
    """A Net or an EntityNet from an embedded weights module."""
    arrays, version, chash = load_embedded(mod)
    config = getattr(mod, "ENTITY_CONFIG", None)
    return EntityNet(arrays, config, version, chash) if config else Net(arrays, version, chash)


def net_from_npz(path):
    z = np.load(path)
    meta = z["meta"]
    arrays = {k: z[k] for k in z.files if k not in ("meta", "entity_config")}
    if "entity_config" in z.files:
        import json
        return EntityNet(arrays, json.loads(str(z["entity_config"])), int(meta[0]), int(meta[1]))
    return Net(arrays, int(meta[0]), int(meta[1]))


class Net(object):
    """Dense float32 forward. Arrays are [out, in], so every matmul is `W @ x`."""

    def __init__(self, arrays, encoder_version=0, config_hash=0):
        g = lambda k: np.ascontiguousarray(arrays[k], dtype=np.float32)
        self.W1, self.b1 = g("l1.W"), g("l1.b")
        self.W2, self.b2 = g("l2.W"), g("l2.b")
        self.W3, self.b3 = g("l3.W"), g("l3.b")
        self.hw = {}
        for name in SEARCH_HEADS:
            self.hw[name] = (g(name + ".W"), g(name + ".b"))
        self.encoder_version = encoder_version
        self.config_hash = config_hash
        self.input_size = self.W1.shape[1]
        self.hidden = self.W1.shape[0]

    @staticmethod
    def _bias(z, b):
        # x may be (input,) or (input, B). In the batched case the bias must broadcast down
        # COLUMNS, so it needs an explicit trailing axis -- (256, B) + (256,) would try to
        # align B against 256 and raise.
        return z + (b if z.ndim == 1 else b[:, None])

    def trunk(self, x):
        h1 = np.maximum(self._bias(self.W1 @ x, self.b1), 0.0)
        h2 = np.maximum(self._bias(self.W2 @ h1, self.b2), 0.0) + h1
        return np.maximum(self._bias(self.W3 @ h2, self.b3), 0.0)

    def forward_raw(self, raw):
        """From raw = W1 @ x + b1 (nn_first_layer.FirstLayer), one position."""
        h1 = np.maximum(raw, 0.0)
        h2 = np.maximum(self.W2 @ h1 + self.b2, 0.0) + h1
        h3 = np.maximum(self.W3 @ h2 + self.b3, 0.0)
        out = {}
        for name in SEARCH_HEADS:
            W, b = self.hw[name]
            out[name] = W @ h3 + b
        return out

    def forward(self, x, legal_mask=None):
        """x: (input_size,) or (input_size, B). Returns a dict of the four search heads.

        Batching is the main lever left: W1 dominates and streams the same 4.6 MB whatever B
        is, so a batch of 16 costs ~20.8 us/eval against 59.1 us alone. Pass columns, not rows
        -- (input, B) keeps the reduction axis contiguous for both shapes.
        """
        h3 = self.trunk(x)
        out = {}
        for name in SEARCH_HEADS:
            W, b = self.hw[name]
            out[name] = self._bias(W @ h3, b)
        if legal_mask is not None:
            m = legal_mask if out["policy"].ndim == 1 else np.asarray(legal_mask).reshape(-1, 1)
            out["policy"] = np.where(m, out["policy"], -np.inf)
        return out


N_TOKENS, N_FEATURES = 20, 24
N_DIST, N_RACE = 17, 18                 # model_entity.py N_DIST_BUCKETS, N_RACE_BUCKETS
RACE_NONE = N_RACE - 1
RACE_CLIP = 8
N_AGENT = 4
TOKEN_TYPES = np.array((0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4), np.int64)
MOVE_SLOTS = (4, 9)
_EDGES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 16, 20, 25, 32)
DIST_LUT = np.array([sum(1 for e in _EDGES if d >= e) - 1 for d in range(255)] + [N_DIST - 1], np.int64)


_BRANCH_LIMIT = 16384      # entity-branch memo entries (~4.7 KB each: ~75 MB), cleared when full
matmul = np.matmul
add_reduce = np.add.reduce
max_reduce = np.maximum.reduce
maximum = np.maximum
sqrt = np.sqrt
exp = np.exp


def layer_norm(x, w, b):
    """torch.nn.LayerNorm over the last axis: biased variance, eps 1e-5."""
    n = x.shape[-1]
    c = x - np.add.reduce(x, axis=-1, keepdims=True) / n
    var = np.add.reduce(c * c, axis=-1, keepdims=True) / n
    return c / np.sqrt(var + 1e-5) * w + b


class EntityNet(Net):
    """Net + the entity branch of train/nn/model_entity.py. Twin of EntityForward in sim/csrc/entity.cpp.

        h1 = relu(l1 x) + proj(e)    h2 = relu(l2 h1) + h1    h3 = relu(l3 h2)    policy += move head

    Only the valid tokens are computed. A masked token's attention weight is 0 as a key and the summary
    zeroes it, so nothing it could produce is ever read. Token 0 is always valid in nn_tokens.py.
    """

    def __init__(self, arrays, config, encoder_version=0, config_hash=0):
        Net.__init__(self, arrays, encoder_version, config_hash)
        g = lambda k: np.ascontiguousarray(arrays[k], dtype=np.float32)
        self.d, self.heads = int(config["d"]), int(config["heads"])
        self.dh = self.d // self.heads
        self.scale = np.float32(np.sqrt(np.float32(self.dh)))
        self.move_head = config["move_head"]
        self.summary = config["summary"]
        self.shaw = bool(config["shaw"])
        self.slot_dim = int(config["slot_dim"])
        # weights transposed once, so that a row matrix X maps to X @ Wt
        self.embed = [(g("embed%d.W" % t).T.copy(), g("embed%d.b" % t)) for t in range(5)]
        self.ln0 = (g("ln0.w"), g("ln0.b"))
        h = self.heads
        self.dist_bias, self.race_bias = g("dist_bias"), g("race_bias")
        self.type_bias = g("type_bias").reshape(h, 5, 5)
        self.blocks = []
        for i in range(int(config["layers"])):
            p = "b%d." % i
            b = dict(qkv=(g(p + "qkv.W").T.copy(), g(p + "qkv.b")), out=(g(p + "out.W").T.copy(), g(p + "out.b")),
                     ln1=(g(p + "ln1.w"), g(p + "ln1.b")), ff1=(g(p + "ff1.W").T.copy(), g(p + "ff1.b")),
                     ff2=(g(p + "ff2.W").T.copy(), g(p + "ff2.b")), ln2=(g(p + "ln2.w"), g(p + "ln2.b")))
            if self.shaw:
                rd, rr = g(p + "rel_dist"), g(p + "rel_race")     # (3, buckets, h, dh)
                both = np.concatenate([rd, rr], axis=1)           # (3, N_DIST + N_RACE, h, dh)
                b["Qt"] = both[0].transpose(1, 2, 0).copy()       # (h, dh, buckets)
                b["Kt"] = both[1].transpose(1, 2, 0).copy()
                b["V"] = both[2].transpose(1, 0, 2).copy()        # (h, buckets, dh)
                # (Q_d + Q_r) . (K_d + K_r), per (distance bucket, race bucket), per head
                qs = rd[0][:, None] + rr[0][None, :]              # (Nd, Nr, h, dh)
                ks = rd[1][:, None] + rr[1][None, :]
                b["pair"] = np.add.reduce(qs * ks, axis=-1).transpose(2, 0, 1).copy()   # (h, Nd, Nr)
            self.blocks.append(b)
        self.slot = None
        if self.summary == "slots":
            self.slot = (g("slot.W").T.copy(), g("slot.b"))
        self.proj = (g("proj.W"), g("proj.b"))
        self.move = self.move_q = self.move_k = None
        if self.move_head == "linear":
            self.move = (g("move.W").T.copy(), g("move.b"))
        elif self.move_head == "pointer":
            self.move_q = (g("move_q.W"), g("move_q.b"))
            self.move_k = (g("move_k.W").T.copy(), g("move_k.b"))
            self.move_scale = np.float32(np.sqrt(np.float32(self.d)))

    def _geometry(self, mask, dtok):
        """Valid token ids, and the bucket indices / additive bias between them."""
        v = np.flatnonzero(mask)
        if len(v) == 0 or v[0] != 0:
            raise ValueError("token 0 must be valid")
        dt = np.asarray(dtok, np.int64)[v[:, None], v[None, :]]    # signed before the race subtraction
        db = DIST_LUT[dt]
        me_row = dt[:1]
        rb = np.clip(dt - me_row, -RACE_CLIP, RACE_CLIP) + RACE_CLIP
        bad = (dt == 255) | (me_row == 255) | (v[:, None] >= N_AGENT)
        rb = np.where(bad, RACE_NONE, rb)
        tv = TOKEN_TYPES[v]
        bias = self.dist_bias[:, db] + self.race_bias[:, rb] + self.type_bias[:, tv[:, None], tv[None, :]]
        return v, db, rb, tv, bias

    def branch(self, feats, mask, dtok):
        """-> (e, final valid tokens, valid ids). feats (20, 24), mask (20,), dtok (20, 20)."""
        v, db, rb, tv, bias = self._geometry(mask, dtok)
        n = len(v)
        d, H, dh = self.d, self.heads, self.dh
        F = feats[v]
        x = np.empty((n, d), np.float32)
        for t in range(5):
            where = np.flatnonzero(tv == t)
            if len(where):
                a, c = where[0], where[-1] + 1            # types are contiguous
                Wt, b = self.embed[t]
                x[a:c] = F[a:c] @ Wt + b
        x = layer_norm(x, *self.ln0)
        for B in self.blocks:
            Wt, b = B["qkv"]
            qkv = (x @ Wt + b).reshape(n, 3, H, dh)
            q = qkv[:, 0].transpose(1, 0, 2)              # (h, n, dh)
            k = qkv[:, 1].transpose(1, 0, 2)
            val = qkv[:, 2].transpose(1, 0, 2)
            logit = q @ k.transpose(0, 2, 1)              # (h, n, n)
            if self.shaw:
                hi = np.arange(H)[:, None, None]
                ii = np.arange(n)[None, :, None]
                jj = np.arange(n)[None, None, :]
                qK = q @ B["Kt"]                          # (h, n, buckets): q_i . K_b
                kQ = k @ B["Qt"]                          # (h, n, buckets): k_j . Q_b
                rc = rb + N_DIST
                logit = (logit + qK[hi, ii, db[None]] + qK[hi, ii, rc[None]] + kQ[hi, jj, db[None]]
                         + kQ[hi, jj, rc[None]] + B["pair"][hi, db[None], rb[None]])
            logit = logit / self.scale + bias
            e = np.exp(logit - logit.max(-1, keepdims=True))
            w = e / np.add.reduce(e, axis=-1, keepdims=True)
            a = w @ val
            if self.shaw:
                nb = N_DIST + N_RACE
                base = (hi * n + ii) * nb
                mass = np.bincount(np.concatenate([(base + db[None]).ravel(), (base + rc[None]).ravel()]),
                                   np.concatenate([w.ravel(), w.ravel()]), minlength=H * n * nb)
                a = a + mass.reshape(H, n, nb).astype(np.float32) @ B["V"]
            Wt, b = B["out"]
            x = layer_norm(x + a.transpose(1, 0, 2).reshape(n, d) @ Wt + b, *B["ln1"])
            Wt, b = B["ff1"]
            u = np.maximum(x @ Wt + b, 0.0)
            Wt, b = B["ff2"]
            x = layer_norm(x + u @ Wt + b, *B["ln2"])
        if self.summary == "mean":
            e = np.concatenate([x[0], np.add.reduce(x, axis=0) / np.float32(n)])
        else:
            Wt, b = self.slot
            s = np.zeros((N_TOKENS, self.slot_dim), np.float32)
            s[v] = x @ Wt + b
            e = np.concatenate([x[0], s.ravel()])
        return e, x, v

    def forward(self, x, feats=None, mask=None, dtok=None, heads=SEARCH_HEADS):
        if feats is None:
            raise ValueError("this net has the entity branch: forward needs the tokens")
        return self.forward_raw(self.W1 @ x + self.b1, feats, mask, dtok, heads)

    def forward_raw(self, raw, feats=None, mask=None, dtok=None, heads=SEARCH_HEADS):
        """From raw = W1 @ x + b1 (nn_first_layer.FirstLayer)."""
        e, tok, v = self.branch(feats, mask, dtok)
        W, b = self.proj
        h1 = np.maximum(raw, 0.0) + (W @ e + b)
        h2 = np.maximum(self.W2 @ h1 + self.b2, 0.0) + h1
        h3 = np.maximum(self.W3 @ h2 + self.b3, 0.0)
        out = {}
        for name in heads:
            W, b = self.hw[name]
            out[name] = W @ h3 + b
        lo, hi = MOVE_SLOTS
        where = np.flatnonzero((v >= lo) & (v < hi))
        if len(where) and self.move_head is not None:
            mv = tok[where]
            if self.move_head == "linear":
                Wt, b = self.move
                ml = (mv @ Wt + b)[:, 0]
            else:
                Wq, bq = self.move_q
                Wt, bk = self.move_k
                ml = (mv @ Wt + bk) @ (Wq @ h3 + bq) / self.move_scale
            policy = out["policy"].copy()
            policy[v[where] - lo] += ml
            out["policy"] = policy
        return out


class EntityEvaluator(object):
    """EntityNet.forward_raw + head_values for the search: the same math, arranged for few NumPy calls. Tested against
    EntityNet in sim/tests/test_entity_evaluator.py (only the rounding differs). What changes:

      - maze tables instead of per-position lookups: DB[a, b] is the distance bucket of a cell pair;
      - the additive attention terms that only depend on the buckets are one precomputed table per block,
        P[h, joint bucket] = pair / sqrt(dh) + dist_bias + race_bias, so one lookup replaces three;
      - rows after the agents have the single "none" race bucket, so race is only looked up on the 4 agent rows
        when building the buckets. (Using that in the relation matmuls too was measured 9.6% SLOWER: the smaller
        lookups save less than the extra NumPy calls cost.)
      - the search heads are one stacked matrix, and expectations are dot products of unnormalised weights.
    """

    def __init__(self, net, tokens):
        self.net = net
        self.tokens = tokens
        D = tokens.D
        self.Dc = np.where(D < 0, 255, np.minimum(D, 254)).astype(np.int64)
        self.DB = DIST_LUT[self.Dc]
        self.any_none = bool((self.Dc == 255).any())
        H, dh = net.heads, net.dh
        self.Hoff = (np.arange(H, dtype=np.int64) * (N_DIST * N_RACE))[:, None, None]
        self.P = []
        for B in net.blocks:
            pair = B["pair"] if net.shaw else np.zeros((H, N_DIST, N_RACE), np.float32)
            t = pair / net.scale + net.dist_bias[:, :, None] + net.race_bias[:, None, :]
            self.P.append(np.ascontiguousarray(t.reshape(-1), dtype=np.float32))
        self.RL_off = int(self.Dc.max()) + 1
        r = np.arange(-self.RL_off, self.RL_off + 1, dtype=np.int64)
        self.RL = np.minimum(np.maximum(r, -RACE_CLIP), RACE_CLIP) + RACE_CLIP
        self._bases = {}
        self._types = {}
        wh = [net.hw[k][0] for k in SEARCH_HEADS]
        bh = [net.hw[k][1] for k in SEARCH_HEADS]
        self.WH = np.concatenate(wh, axis=0)
        self.bH = np.concatenate(bh, axis=0)
        self.SB = SCORE_BINS
        self.RB = RET_BINS
        self.nb = N_DIST + N_RACE
        self.embed = net.embed
        self._branch = {}                 # (float32 token bytes, cells, slots) -> (proj.W @ e, move keys); see evaluate
        self._pre = {}                    # token-builder inputs -> (proj.W @ e, move keys, slots, move count)

    def _base(self, n):
        v = self._bases.get(n)
        if v is None:
            H, nb = self.net.heads, self.nb
            bi = (np.arange(H, dtype=np.int64)[:, None, None] * n + np.arange(n, dtype=np.int64)[None, :, None]) * nb
            bj = (np.arange(H, dtype=np.int64)[:, None, None] * n + np.arange(n, dtype=np.int64)[None, None, :]) * nb
            v = self._bases[n] = (bi, bj, np.arange(n, dtype=np.int64))
        return v

    def _type_bias(self, v):
        t = self._types.get(v)
        if t is None:
            tv = TOKEN_TYPES[np.array(v, np.int64)]
            t = self._types[v] = self.net.type_bias[:, tv[:, None], tv[None, :]].copy()
        return t

    def evaluate(self, raw, pos, me):
        """-> (policy logits in view order as a list of 5 floats, [P_win, P_draw, P_loss, E[score], E[ret]]).

        2026-11-13: the entity branch is memoised. It reads only the tokens (their float32 features, cells and
        slots), not the move history, score or route inputs that make most evaluation-cache misses differ, and ~70%
        of branch inputs in a search repeat. The memo holds the projected summary proj.W @ e and the move tokens'
        pointer keys; the trunk and the pointer query are recomputed from this position's first layer, with the same
        operations."""
        net = self.net
        # first level: the inputs of the token builder, so a hit skips building and serialising the tokens too
        pre = self._token_inputs(pos, me) if pos.lists is not None else None
        hit = self._pre.get(pre) if pre is not None else None
        if hit is None:
            rows, cells, v, counts = self.tokens.build_valid(pos, me)
            fa = array.array("f", rows)
            key = (fa.tobytes(), tuple(cells), v)
            branch = self._branch.get(key)
            if branch is None:
                if len(self._branch) >= _BRANCH_LIMIT:
                    self._branch.clear()
                branch = self._branch[key] = self._entity_branch(fa, cells, v, counts)
            hit = branch + (v, counts[1])
            if pre is not None:
                if len(self._pre) >= _BRANCH_LIMIT:
                    self._pre.clear()
                self._pre[pre] = hit
        We, mk, v, n_moves = hit
        h1 = maximum(raw, 0.0)
        h1 += We
        h1 += net.proj[1]
        h2 = maximum(matmul(net.W2, h1) + net.b2, 0.0)
        h2 += h1
        h3 = maximum(matmul(net.W3, h2) + net.b3, 0.0)
        out = matmul(self.WH, h3) + self.bH
        policy = out[:5].tolist()
        if mk is not None:
            if net.move_head == "linear":
                ml = mk
            else:
                Wq, bq = net.move_q
                ml = (matmul(mk, matmul(Wq, h3) + bq) / net.move_scale).tolist()
            for j in range(n_moves):
                policy[v[N_AGENT + j] - MOVE_SLOTS[0]] += ml[j]
        # heads: wdl 5..8, score 8..49, aux_ret 49..90 (SEARCH_HEADS order); score and return share the row-wise steps
        w0 = out[5:8]
        w0 = exp(w0 - w0.max())
        sr = out[8:90].reshape(2, 41)
        sr = exp(sr - max_reduce(sr, 1, None, None, True))
        s = sr[0]
        r = sr[1]
        z = float(add_reduce(w0))
        pw, pd, pl = w0.tolist()
        return policy, [pw / z, pd / z, pl / z, float(s.dot(self.SB) / add_reduce(s)), float(r.dot(self.RB) / add_reduce(r))]

    def _token_inputs(self, pos, me):
        """Everything nn_tokens.build_valid reads, as a key: the acting agent, the agents' (cell, pacman, scared,
        carrying, returned), the food and capsule vectors, and -- the only use of the clock -- each pacman's
        clipped time margin (computed as build_valid computes it)."""
        lists = pos.lists
        cells, pac = lists[0], lists[1]
        tl = pos.timeleft
        left = 0 if tl < 0 else 1200 if tl > 1200 else tl
        margins = []
        tok = self.tokens
        for i in range(4):
            if pac[i]:
                k0 = (i - me) % 4
                moves = (left - 1 - k0) // 4 + 1 if k0 < left else 0
                dh = tok.halfd[tok.agent_is_red[i]][cells[i]]
                tm = -10 if dh < 0 else moves - dh
                margins.append(-10 if tm < -10 else 10 if tm > 10 else tm)
        return (me, lists, pos.food.tobytes(), pos.capsule.tobytes(), tuple(margins))

    def _entity_branch(self, fa, cells, v, counts):
        """The attention branch from the tokens -> (summary e, move-token pointer keys or None). The arithmetic of
        the 2026-11-05 evaluator, with np.matmul for @. Returns the summary already projected (proj.W @ e, the same
        product the trunk computed); the proj bias is still added separately in evaluate."""
        net = self.net
        d, H, dh = net.d, net.heads, net.dh
        n = len(v)
        F = np.frombuffer(fa, np.float32).reshape(n, N_FEATURES)
        t = np.array(cells, np.int64)
        Dc, nb = self.Dc, self.nb
        tc = t[:, None]
        db = self.DB[tc, t]
        # race buckets: agent rows from the table, all other rows "none"
        rb = np.empty((n, n), np.int64)
        rb.fill(RACE_NONE)
        dt = Dc[tc[:N_AGENT], t]
        rb[:N_AGENT] = self.RL[dt - dt[0] + self.RL_off]
        if self.any_none:
            rb[:N_AGENT][(dt == 255) | (dt[0] == 255)] = RACE_NONE
        bi, bj, _r = self._base(n)
        rc = rb + N_DIST
        pi = (db * N_RACE + rb) + self.Hoff
        T = self._type_bias(v)
        # embedding, per contiguous run of one token type
        x = np.empty((n, d), np.float32)
        a = 0
        emb = self.embed
        for ty in range(5):
            c = a + counts[ty]
            if c > a:
                Wt, b = emb[ty]
                xs = x[a:c]
                matmul(F[a:c], Wt, out=xs)
                xs += b
            a = c
        lw, lb = net.ln0
        c = x - add_reduce(x, 1, None, None, True) / d
        x = c / sqrt(add_reduce(c * c, 1, None, None, True) / d + 1e-5) * lw + lb
        scale = net.scale
        shaw = net.shaw
        if shaw:
            i1, i2, i3, i4 = bi + db, bi + rc, bj + db, bj + rc
            mass_idx = np.concatenate((i1.ravel(), i2.ravel()))
            mass_len = H * n * nb
        for B, P in zip(net.blocks, self.P):
            Wt, b = B["qkv"]
            q, k, val = (matmul(x, Wt) + b).reshape(n, 3, H, dh).transpose(1, 2, 0, 3)
            logit = matmul(q, k.transpose(0, 2, 1))
            if shaw:
                qK = matmul(q, B["Kt"])
                kQ = matmul(k, B["Qt"])
                logit += qK.take(i1)
                logit += qK.take(i2)
                logit += kQ.take(i3)
                logit += kQ.take(i4)
            logit /= scale
            logit += P.take(pi)
            logit += T
            logit -= max_reduce(logit, -1, None, None, True)
            e = exp(logit)
            w = e / add_reduce(e, -1, None, None, True)
            at = matmul(w, val)
            if shaw:
                wr = w.ravel()
                mass = np.bincount(mass_idx, np.concatenate((wr, wr)), mass_len)
                at += matmul(mass.reshape(H, n, nb).astype(np.float32), B["V"])
            Wt, b = B["out"]
            y = x + matmul(at.transpose(1, 0, 2).reshape(n, d), Wt) + b
            lw, lb = B["ln1"]
            c = y - add_reduce(y, 1, None, None, True) / d
            x = c / sqrt(add_reduce(c * c, 1, None, None, True) / d + 1e-5) * lw + lb
            Wt, b = B["ff1"]
            u = matmul(x, Wt) + b
            u[u < 0] = 0.0                          # masked, as before: keeps -0.0 (np.maximum would make it +0.0)
            Wt, b = B["ff2"]
            y = x + matmul(u, Wt) + b
            lw, lb = B["ln2"]
            c = y - add_reduce(y, 1, None, None, True) / d
            x = c / sqrt(add_reduce(c * c, 1, None, None, True) / d + 1e-5) * lw + lb
        # summary
        if net.summary == "mean":
            e = np.concatenate((x[0], add_reduce(x, axis=0) / np.float32(n)))
        else:
            Wt, b = net.slot
            s = np.zeros((N_TOKENS, net.slot_dim), np.float32)
            s[np.array(v, np.int64)] = matmul(x, Wt) + b
            e = np.concatenate((x[0], s.ravel()))
        mk = None
        m = counts[1]
        if m and net.move_head is not None:
            mv = x[N_AGENT:N_AGENT + m]
            if net.move_head == "linear":
                Wt, b = net.move
                mk = (matmul(mv, Wt) + b)[:, 0].tolist()
            else:
                Wt, bk = net.move_k
                mk = matmul(mv, Wt) + bk
                mk.flags.writeable = False
        We = matmul(net.proj[0], e)
        We.flags.writeable = False
        return We, mk


def softmax(z, axis=0):
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def head_values(out):
    """Scalar expectations from the categorical heads, as mcts.hpp's N_HEADVALS expects:
    [P_win, P_draw, P_loss, E[score], E[ret]]."""
    wdl = softmax(out["wdl"], axis=0)
    score = softmax(out["score"], axis=0)
    ret = softmax(out["aux_ret"], axis=0)
    sb = SCORE_BINS if score.ndim == 1 else SCORE_BINS[:, None]
    rb = RET_BINS if ret.ndim == 1 else RET_BINS[:, None]
    return np.stack([wdl[0], wdl[1], wdl[2], (score * sb).sum(0), (ret * rb).sum(0)])
