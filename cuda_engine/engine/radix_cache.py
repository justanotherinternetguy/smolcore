"""radix_cache.py : remembers what was already read, so that the next message of a chat, or another chat with the same system text and tools, starts where the common part ends.

A radix tree over token ids. The keys and values of full-attention layers could be cut anywhere, but the sliding-window rings (1,024 tokens) and the convolution states exist only
for the END of what a sequence has read. So a place in the tree can be resumed only where a SNAPSHOT was kept: a blob made with Engine.save. Its rings lie in CPU memory (at most `limit` bytes), the sealed
pages of a long text stay on the card, shared. With it lie the hidden states of the last tokens (`states`, fp16, CPU), if the guesser needs them: a resumed chat then guesses as well as a fresh one.
Because an engine sequence can be rewound by 16 tokens, a snapshot also serves every place up to 16 tokens before its end.
An engine with read_skip (docs/READ_SKIP.md) has read only the last 20 prompt tokens before a snapshot in full. A prompt that ends before the snapshot does would have others among its own last 20: such a snapshot is not used for it.
Where the scheduler keeps snapshots:
  system  end of the system text and tools (before the line with the thinking effort, which may change)       shared by all chats of one program
  turn    end of a prompt, and end of the model's answer                                                       the next message of the same chat. Clients usually do not send the thinking
                                                                                                              back, then the end of the PROMPT is the place that fits
  piece   every 2,048 tokens of a long prompt                                                                  the same long document with another question, an edited history
Memory (CPU bytes and number are limited; the card's pages are given back when a chat needs room): least recently used first, weighed by use: the snapshot with the largest  age / (tokens it saves x weight of its kind)  goes first; age = lookups and inserts since its last use,
tokens saved = distance to the nearest snapshot above it. "piece" snapshots never push out the other kinds. A snapshot that a running chat started from is not dropped."""
import numpy as np
from .api import EngineFull, REWIND

WEIGHT = dict(piece=1, turn=4, system=8)


class Node:
    __slots__ = ("edge", "up", "kids", "depth", "seq", "high", "kind", "used", "refs", "states")
    def __init__(self, edge, up): self.edge, self.up, self.kids, self.seq, self.states, self.refs = edge, up, {}, None, None, 0; self.depth = (up.depth if up else 0) + len(edge); self.high = self.used = 0; self.kind = "piece"


def common(a, b):
    n = min(len(a), len(b)); d = np.flatnonzero(a[:n] != b[:n]); return int(d[0]) if len(d) else n


class RadixCache:
    def __init__(self, engine, most=256, least=64, limit=2 << 30):
        """most: snapshots kept at once (0 = none); least: a snapshot that saves fewer tokens than this is not worth its memory; limit: bytes of CPU memory for all of them"""
        self.e, self.most, self.least, self.limit, self.cpu, self.peak, self.refused = engine, most, least, limit, 0, 0, 0; self.root = Node(np.zeros(0, np.int64), None); self.clock = 0; self.hits = self.lookups = self.saved = self.dropped = 0

    # ---- looking up
    def _walk(self, t):
        """-> (nodes passed completely, tokens in common, child whose edge was matched only in part or None)"""
        at, path = self.root, [self.root]
        while at.depth < len(t):
            k = at.kids.get(int(t[at.depth]))
            if k is None: return path, at.depth, None
            c = common(k.edge, t[at.depth:])
            if c < len(k.edge): return path, at.depth + c, k
            at = k; path.append(k)
        return path, at.depth, None

    def find(self, tokens, kv="auto", end=None):
        """the best start for a prompt -> (engine sequence of its own, tokens already read, node to give to release(); known(node, n) has its states) or (None, 0, None). At least one token is left to read. end: where the prompt ends, if tokens has more than the prompt. May raise EngineFull."""
        t = np.asarray(tokens, np.int64); self.clock += 1; self.lookups += 1; path, c, part = self._walk(t); best = None
        look = [(k, k.depth) for k in path]; near = [(part, c)] if part else []; near += [(k, p.depth) for p in path for k in p.kids.values() if k is not part]
        while near:                                                                             # snapshots a little beyond the common part (its length: n) can be rewound
            k, n = near.pop(); look.append((k, n))
            if k.depth < n + REWIND: near += [(q, n) for q in k.kids.values()]
        far = (len(t) if end is None else end) if getattr(self.e, "read_skip", 0) else 1 << 62
        for k, n in look:
            n = min(n, len(t) - 1)
            if n < k.depth > far: continue
            if k.seq is not None and n > 0 and n >= k.high - REWIND and (best is None or n > best[1]): best = k, n
        if best is None: return None, 0, None
        k, n = best; s = self.e.load(k.seq, n); k.used = self.clock; k.refs += 1; self.hits += 1; self.saved += n; return s, n, k

    def release(self, node):
        if node is not None: node.refs -= 1; self._tidy(node)

    def known(self, node, n):
        """hidden states of the last tokens before place n (at most REWIND before the snapshot's end), or None"""
        return None if node is None or node.states is None else node.states[:len(node.states) - (node.depth - n)]

    # ---- keeping
    def _above(self, node):
        u = node.up
        while u is not None and u.seq is None: u = u.up
        return u.depth if u else 0

    def worth(self, tokens):
        """would a snapshot after these tokens save enough? (False also when there is one already, which then counts as used)"""
        path, c, part = self._walk(np.asarray(tokens, np.int64)); last = path[-1]
        if c == len(tokens) and part is None and last.seq is not None: self.clock += 1; last.used = self.clock; return False
        return len(tokens) - max((k.depth for k in path if k.seq is not None), default=0) >= self.least

    def _keep(self, tokens, seq, high, kind, states):
        """store the blob seq as the state after `tokens`; high = greatest length its sequence ever had"""
        t = np.asarray(tokens, np.int64); path, c, part = self._walk(t); at = path[-1]; self.clock += 1
        if part is not None and c > at.depth:                                                    # split the edge
            m = Node(part.edge[:c - at.depth], at); at.kids[int(m.edge[0])] = m; part.edge = part.edge[c - at.depth:]; part.up = m; m.kids[int(part.edge[0])] = part; at = m
        if c < len(t): k = Node(t[c:].copy(), at); at.kids[int(k.edge[0])] = k; at = k
        if at.seq is None: at.seq, at.high, at.kind, at.states = seq, high, kind, states; self.cpu += self._size(at); self.peak = max(self.peak, self.cpu)
        else:
            self.e.drop(seq)
            if WEIGHT[kind] > WEIGHT[at.kind]: at.kind = kind
        at.used = self.clock

    def _size(self, k): return k.seq.cpu + (k.states.nbytes if k.states is not None else 0)

    def snapshot(self, tokens, seq, high, kind, states=None):
        """save a running sequence that has read exactly `tokens`, if it is worth it and there is room -> kept? states: function that gives the hidden states of its last tokens on the CPU, called only if it is kept"""
        if not self.most or not self.worth(tokens): return False
        states = states() if states else None; need = self.e.saved_size(seq) + (states.nbytes if states is not None else 0); less = lambda: self.drop(only="piece" if kind == "piece" else None)
        while self.cpu + need > self.limit or self.count() >= self.most:
            if need > self.limit or not less(): self.refused += 1; return False
        while True:
            try: b = self.e.save(seq)
            except EngineFull:
                if less(): continue
                self.refused += 1; return False
            self._keep(tokens, b, high, kind, states); return True

    # ---- memory
    def _snaps(self):
        todo = [self.root]
        while todo:
            k = todo.pop(); todo += k.kids.values()
            if k.seq is not None: yield k

    def count(self): return sum(1 for _ in self._snaps())

    def drop(self, only=None):
        """give up the least useful snapshot -> False if there is none that may go"""
        c = [k for k in self._snaps() if not k.refs and (only is None or k.kind == only)]
        if not c: return False
        self._remove(max(c, key=lambda k: (self.clock + 1 - k.used) / (max(1, k.depth - self._above(k)) * WEIGHT[k.kind]))); self.dropped += 1; return True

    def _remove(self, k):
        self.cpu -= self._size(k); self.e.drop(k.seq); k.seq = k.states = None; self._tidy(k)

    def _tidy(self, k):
        while k.up is not None and k.seq is None and len(k.kids) < 2 and not k.refs:              # tidy: remove empty ends, join edges
            u = k.up
            if not k.kids: del u.kids[int(k.edge[0])]; k = u; continue
            only = next(iter(k.kids.values())); only.edge = np.concatenate([k.edge, only.edge]); only.up = u; u.kids[int(only.edge[0])] = only; break

    def clear(self):
        n = 0
        for k in list(self._snaps()):
            if not k.refs: self._remove(k); n += 1
        return n

    def stats(self): return dict(snapshots=self.count(), lookups=self.lookups, hits=self.hits, tokens_saved=self.saved, dropped=self.dropped, refused=self.refused, cpu_bytes=self.cpu, cpu_peak=self.peak, cpu_limit=self.limit)
