"""Cache of network evaluations so positions reached by different move orders
are only evaluated once."""

class EvalCache(object):

    __slots__ = ("_d", "_cap", "hits", "misses", "_order", "food_ids")

    def __init__(self, capacity=200000):
        # Bounded cache of network evaluations.
        self._d = {}
        self._cap = int(capacity)
        self._order = []
        self.hits = 0
        self.misses = 0
        self.food_ids = {}

    @staticmethod
    def key(state_key, me, hist_me, hist_mate):
        # Cache key from the state and the two teammates' histories.
        return (state_key, me, hist_me, hist_mate)

    def get(self, k):
        # Look up an entry and count hits and misses.
        v = self._d.get(k)
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def put(self, k, value):
        # Insert an entry, evicting the oldest eighth when full.
        if k in self._d:
            return
        if len(self._d) >= self._cap:
            drop = self._order[: max(1, self._cap // 8)]
            del self._order[: len(drop)]
            for dk in drop:
                self._d.pop(dk, None)
        self._d[k] = value
        self._order.append(k)

    def clear(self):
        # Empty the cache.
        self._d.clear()
        del self._order[:]

    @property
    def hit_rate(self):
        # Fraction of lookups that were hits.
        n = self.hits + self.misses
        return 0.0 if n == 0 else self.hits / float(n)

    def __len__(self):
        # Number of cached entries.
        return len(self._d)


class CachedEvaluator(object):

    __slots__ = ("encode_fn", "net_fn", "cache")

    def __init__(self, encode_fn, net_fn, cache=None):
        # Pair an encoder and a network with a cache.
        self.encode_fn = encode_fn
        self.net_fn = net_fn
        self.cache = cache if cache is not None else EvalCache()

    def evaluate(self, pos, me, prev, state_key, legal=None):
        # Encode and evaluate a position, using the cache when possible.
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
