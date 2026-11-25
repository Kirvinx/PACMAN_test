"""Evaluation cache (transposition table) for the deployment search.

Different move orders reach the same joint position constantly in a maze. Measured by full-width
enumeration from a mid-game position (RANDOM4242):

    depth   state only   state + history
      6        75%            50%
      8        92%            72%

The history column is the one that counts: encode.cpp planes 12/13 mark where the CENTRE agent
stood 2 and 4 plies ago, so the encoding is PATH-DEPENDENT and the key must include it. Keying on
state alone would return an encoding computed from a different path -- a silent correctness bug
that no crash would reveal.

This is pure memoization: on a hit the search receives exactly the value it would have computed,
so tree statistics and the chosen move are unchanged. It skips BOTH the encoder (194 us) and the
net (59 us), which is why it beats batching -- batching only helps the 59 us half, and only at
batch sizes >= 4 (at B=2..3 BLAS switches from gemv to gemm and is actually SLOWER).
"""


class EvalCache(object):
    """Bounded memo of encode+forward results, keyed on everything the encoder reads."""

    __slots__ = ("_d", "_cap", "hits", "misses", "_order", "food_ids")

    def __init__(self, capacity=200000):
        self._d = {}
        self._cap = int(capacity)
        self._order = []
        self.hits = 0
        self.misses = 0
        # food fingerprint -> small int, for the keys of every game adapter using this cache (contest_game): one
        # numbering per cache, so equal ids always mean equal food grids
        self.food_ids = {}

    @staticmethod
    def key(state_key, me, hist_me, hist_mate):
        """`state_key` must capture everything encode() reads from the position: all four agent
        cells and their is_pacman/scared/carrying/returned, the food set, the capsule set, the
        score and timeleft. `hist_me`/`hist_mate` are the two centre agents' previous cells,
        because planes 12/13 depend on them.
        """
        return (state_key, me, hist_me, hist_mate)

    def get(self, k):
        v = self._d.get(k)
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def put(self, k, value):
        if k in self._d:
            return
        if len(self._d) >= self._cap:
            # plain FIFO eviction: a search is short and mostly insert-ordered, so recency
            # tracking would cost more than it saves.
            drop = self._order[: max(1, self._cap // 8)]
            del self._order[: len(drop)]
            for dk in drop:
                self._d.pop(dk, None)
        self._d[k] = value
        self._order.append(k)

    def clear(self):
        self._d.clear()
        del self._order[:]

    @property
    def hit_rate(self):
        n = self.hits + self.misses
        return 0.0 if n == 0 else self.hits / float(n)

    def __len__(self):
        return len(self._d)


class CachedEvaluator(object):
    """Wraps an encoder+net pair so repeated positions cost a dict lookup.

    `encode_fn(pos, me, prev) -> vector` and `net_fn(vector, legal) -> value` stay whatever the
    caller supplies, so this is testable without a search.
    """

    __slots__ = ("encode_fn", "net_fn", "cache")

    def __init__(self, encode_fn, net_fn, cache=None):
        self.encode_fn = encode_fn
        self.net_fn = net_fn
        self.cache = cache if cache is not None else EvalCache()

    def evaluate(self, pos, me, prev, state_key, legal=None):
        hist_me = tuple(prev[me])
        hist_mate = tuple(prev[(me + 2) % 4])
        k = EvalCache.key(state_key, me, hist_me, hist_mate)
        hit = self.cache.get(k)
        if hit is not None:
            return hit
        x = self.encode_fn(pos, me, prev)
        out = self.net_fn(x, legal)
        self.cache.put(k, out)
        return out
