"""model.py : the whole engine. Chains dense (projections, small operations, embedding, output layer), kv (memory and attention) and moe (experts) into recorded CUDA graphs and implements api.Engine.
    e = load_engine(path, ctx=32768, kv="auto", chats=8)          # path: the original .weights file or a .ncut3 cut
    s = e.new(); logits = e.prefill(s, tokens); logits = e.step([(s, [t])]); e.truncate(s, n); e.free(s)
    ids = e.generate(s, first_token, n, temp=0.)                  # greedy or by temperature, the token is chosen on the GPU
One graph per kind of step: (tokens m, chats, last output layer yes/no, expert budget yes/no, rows shared by several prompts yes/no). What changes from step to step lies in ctl and dense.tok, so a graph never changes.
One logical layer j = dense.add_in -> kv.add_attend -> dense.add_mid -> moe.add (contract: head of engine/dense.py).
ctl int32 [16] on the GPU: 0 position of the first token | 1 tokens m | 2 expert budget C (0 = exact) | 3 kv flags (unused) | 4 (0 = one sequence, 1 = table dense.tok) | 5 its state slot | 6 bit t: token t must stay exact (spec)
  | 7 output layer: bit 0 apply mask, bit 1 draw by temperature, bit 2 do not write logits (dense) | 8 bit t: row t holds a token (0 = padding of a shorter chat)"""
import time, numpy as np, torch
from cuda.bindings import driver as cu
from .. import nv
from . import loader, ref
from .api import Engine, EngineFull, PIECE, WIDTH, REWIND
V, D = 200058, 2304; MODE = dict(auto="fp16", fp16="fp16", precise="precise")      # kv words of the interface -> plan of kv_cache; auto = fp16 = 16 bits a number, precise = docs/KV_PRECISE.md
LEND, KEEP, LEAST = 3, 23, 40                                                                      # read_skip: a prompt's last 20 tokens and the 3 before them, and the fewest tokens of a launch that leaves passes out (17 of them do, the fewest that kv takes in a piece)
FULL = 32, 64, 128, 192, 256, 320                                                                 # read_skip: rows of the second launch, where the ends of the prompts are read in full. 32 for one prompt; the rest where several share a launch
PRICE = {1: 1., 2: 1.35, 4: 1.9, 8: 2.9, 16: 4.9}
def put(t, a):
    """host numpy array -> start of a GPU tensor, in stream order. The driver copies small arrays before it returns, so `a` may change at once"""
    a = np.ascontiguousarray(a); assert a.nbytes <= 65536 and a.nbytes <= t.numel() * t.element_size(); nv.ck(cu.cuMemcpyHtoDAsync(t.data_ptr(), a.ctypes.data, a.nbytes, nv.stream()))
CHUNK = 16 << 20                                                                                       # PyTorch's store of pinned memory rounds up to a power of two and gives blocks back only for the same size: equal chunks waste little and are used again
class Saved:
    """a sequence outside the places on the card (Model.save): its own stores one after another in pinned chunks, the rest in kv. cpu: bytes of host memory, as really allocated"""
    def __init__(s, kv, size): s.kv = kv; s.c = [torch.empty(CHUNK if a + CHUNK <= size else max(1 << 20, 1 << (size - a - 1).bit_length()), dtype=torch.uint8, pin_memory=True) for a in range(0, size, CHUNK)]; s.cpu = sum(len(c) for c in s.c)
    def move(s, views, out):
        """views on the card -> chunks (out) or back, queued in stream order"""
        at = 0
        for v in views:
            whole = v.is_contiguous(); f = (v if whole else v.contiguous() if out else torch.empty_like(v)).view(-1).view(torch.uint8); a = 0
            while a < len(f): k = min(len(f) - a, CHUNK - at % CHUNK); x, y = s.c[at // CHUNK][at % CHUNK:at % CHUNK + k], f[a:a + k]; (x if out else y).copy_(y if out else x, non_blocking=True); a += k; at += k
            if not whole and not out: v.copy_(f.view(v.dtype).view(v.shape))
class Model(Engine):
    vocab = V; widths = (1, 2, 4, 8, 16); read_skip, lean = 0, set()
    def __init__(s, raw, ctx=32768, kv="auto", chats=8, cut=None, hot=0., exact=False, piece=512, layers=48, no_moe=False, share=0, card_draw=False, read_skip=0, wide=0):
        """cut: unit mask bool [24, 128, 1152] on top of the file. piece: most tokens per launch while reading a prompt (about 390 KB of buffers each, counted from the parts' shapes). hot: share of all 3,072 experts kept unpacked at 4 bits a weight (exact, same results), if that is faster. exact: attention steps in fp32 throughout (for comparisons). layers < 48, no_moe: only for tests.
        share: rows of the largest launch that several prompts read together (docs/PREFILL_MANY.md), 0 = never; the buffers then hold that many rows. card_draw: step(draw=) can be used; the output layer is then compiled with 32-bit noise
        read_skip: N = 0..12: prompt tokens leave out the deepest N of the 48 passes and only write their keys and values there; at least the last 20 of a prompt, and all written tokens, are always computed in full (docs/READ_SKIP.md). 0 = off: nothing is changed
        wide: 1024 or 2048: prefill may read whole groups of so many tokens of one prompt in one launch when its caller says so; 0 = never. Same bits as in launches of `piece`; the buffers hold that many rows. Not together with read_skip"""
        from .dense import Dense; from .kv_cache import KV, plan_ring; from .moe import MoE
        torch.cuda.init(); s.raw, s.max_ctx, s.mode, s.chats, s.piece, s.wide, s.nl = raw, ctx, kv, chats, piece, wide, layers; s.ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); s.mixed = tuple(range(128, share + 1, 64)) if chats > 1 else (); s.many = min(chats, WIDTH) if s.mixed else 1; room = max(16, piece, wide, *s.mixed); more = dict(many=s.many) if s.mixed else {}; t0 = time.time(); s.mem = {}; a = torch.cuda.memory_allocated()
        def part(name, f): nonlocal a; x = f(); b = torch.cuda.memory_allocated(); s.mem[name] = b - a; a = b; return x
        s.dense = part("dense", lambda: Dense(raw, s.ctl, slots=chats, mmax=room, **more)); s.dense.card_draw = card_draw; warm = hot_list(raw, hot) if hot else None; s.moe = None if no_moe else part("experts", lambda: MoE(raw, cut=cut, hot=warm, widths=s.widths[:4], many=room))
        s.kv = part("kv", lambda: KV(torch.stack([raw.side(f"layers.{l}.self_attn.relative_position_bias.proj") for l in range(24)]), ctx, mode=MODE[kv], ring=plan_ring(MODE[kv]), slots=chats, **more, **(dict(exact=True) if exact else {}))); torch.cuda.empty_cache()
        s.fin = [raw.side(n).cuda() for n in ("final_input.query", "norm.weight")] + [raw.side("layers.23.post_mlp_convolution.conv1d.weight").cuda()[:, 0]]
        s.lean, s.rooms = set(), {}; assert not read_skip or layers == 48 and not no_moe and not exact, "read_skip is for a whole engine"; assert wide in (0, 1024, 2048) and not (wide and read_skip), "wide: 0, 1024 or 2048, not together with read_skip"      # lean: places whose last read tokens left passes out: the prompt must go on
        part("read_skip", lambda: s.leave_out(read_skip))
        s.saved = set(); s.slot, s.next, s.G, s.n = {}, 0, {}, dict(launches=0, steps=0, prefill_tokens=0, step_tokens=0, load_seconds=round(time.time() - t0, 1), graph_seconds=0.)
    # ---- graphs
    def chain(s, g, m, chats=1, head=True, budget=False, stage=None, shared=False, full=None):
        """appends one forward pass to g. full: None, or the rows of the second launch in which a prompt's last tokens go on through the layers that the others leave out (0 or one of FULL; read_skip). shared: the rows belong to several prompts, as dense.tok, dense.last and kv.runs say. stage(name, j) is called before every part (timing and tests)"""
        d, st = s.dense, stage or (lambda *a: None); pick = None; S = dict(shared=True) if shared else {}
        if budget: from .speculator import BudgetPick; p = BudgetPick(s.ctl); pick = p.add if hasattr(p, "add") else p
        st("embed", 0); d.add_embed(g, m)
        for j in range(s.nl):
            if full is not None and j >= s.first: st("skip", j); s._skip_pass(g, j, m, full, S); continue
            st("in", j); d.add_in(g, j, m, **S); st("attend", j); s.kv.add_attend(g, j, d.q, d.k, d.v, d.rel, d.sink, d.att, m, chats=chats)
            if m > 16: s.kv.add_append(g, j, d.k, d.v, m)
            st("mid", j); d.add_mid(g, j, m, **S); st("moe", j); s.moe.add(g, j, d.x, d.moe, m, pick=pick)
        if full is not None: st("head", 48); full and s.top.add_head(g, full, **S)
        elif head: st("head", 48); d.add_head(g, m, **S)
        else: d.add_tail(g, m, **S)
        st("end", 48); return g
    def graph(s, m, chats=1, head=True, budget=False, shared=False, full=None):
        k = (m, chats, head, budget, shared) if full is None else (m, chats, head, budget, shared, full, s.read_skip)
        if k not in s.G: t = time.time(); s.G[k] = s.chain(nv.Graph(), m, chats, head, budget, shared=shared, full=full).done(); s.n["graph_seconds"] += time.time() - t
        return s.G[k]
    def warm(s, budget=False):
        """records and uploads every graph that step and prefill can use: all widths with all chat counts this engine has places for, all prompt pieces, alone and shared; budget: also with an expert budget. hidden states need no graph of their own.
        Call before the first request: otherwise compiling and recording happen inside it. -> dict(graphs, seconds, MiB)"""
        t, a = time.time(), torch.cuda.mem_get_info()[0]; top = next(x for x in s.widths if x >= min(s.chats, WIDTH)); big = s.sizes()
        K = [(m, c, True, b) for b in ((False, True) if budget else (False,)) for m in s.widths for c in s.widths if c <= min(m, top)] + [(m, 1, True, False) for m in big if m > WIDTH] + [(big[-1], 1, False, False)] + [(m, 1, True, False, True) for m in s.mixed] + [(m, 1, h, False) for m in (1024, 2048) if m <= s.wide for h in (True, False)]
        if s.read_skip: K += [(m, 1, True, False, False, f) for m in big if m >= LEAST for f in (0, 32) if f or m == big[-1]] + [(m, 1, True, False, True, f) for m in s.mixed for f in [0] + s.full if 2 * f <= m]
        [nv.ck(cu.cuGraphUpload(s.graph(*k).x, nv.stream())) for k in K]; nv.sync(); return dict(graphs=len(s.G), seconds=round(time.time() - t, 1), MiB=(a - torch.cuda.mem_get_info()[0]) >> 20)
    def _run(s, items, m, width, head=True, budget=0, flags=0):
        """items [(slot, tokens)]; chat i owns rows i * width .. of the m rows of the graph"""
        c = m // width; ctl = np.zeros(16, np.int32); ids = np.zeros(m, np.int32); ctl[1] = m if c > 1 else len(items[0][1]); ctl[2], ctl[7] = budget, flags; ctl[6] = sum(1 << i * width for i in range(len(items))) if m <= 16 else 0; ctl[8] = sum(((1 << len(t)) - 1) << i * width for i, (_, t) in enumerate(items)) if m <= 16 else -1
        if c > 1:
            tok = np.zeros((m, 4), np.int32); tok[:, 3] = 1; ctl[4] = 1
            for i, (sl, t) in enumerate(items): a = i * width; n = len(t); tok[a:a + n] = [(sl, s.kv.length(sl) + x, a, 0) for x in range(n)]; ids[a:a + n] = t
            put(s.dense.tok, tok)
        else: ctl[0], ctl[5] = s.kv.length(items[0][0]), items[0][0]; ids[:len(items[0][1])] = items[0][1]
        put(s.ctl, ctl); put(s.dense.ids, ids); n = [(sl, len(t)) for sl, t in items]
        try: s.kv.begin(n, width=width)
        except torch.cuda.OutOfMemoryError as e: raise EngineFull(str(e)[:200]) from e
        s.graph(m, c, head, bool(budget)).launch(); s.kv.end(n); s.n["launches"] += 1
    def _run_shared(s, items):
        """items [(slot, tokens)], more than 16 tokens each: one launch, every chat in a run of rows of its own that starts at a multiple of 32 -> first row of every chat"""
        if sum(-(-len(t) // 32) * 32 for _, t in items) > (s.mixed[-1] if s.mixed else 0): raise ValueError(f"{sum(-(-len(t) // 32) * 32 for _, t in items)} rows: a shared launch has at most {s.mixed[-1] if s.mixed else 0}")
        up = lambda n: -(-n // 32) * 32; at = np.cumsum([0] + [up(len(t)) for _, t in items]).tolist(); m = next(x for x in s.mixed if x >= at[-1]); tok = np.zeros((m, 4), np.int32); tok[:, 3] = 1; ids = np.zeros(m, np.int32); last = np.full(WIDTH, -1, np.int32); ctl = np.zeros(16, np.int32); ctl[1], ctl[4], ctl[8] = m, 1, -1
        for i, (a, (sl, t)) in enumerate(zip(at, items)): n = len(t); p = s.kv.length(sl); tok[a:a + n] = np.stack([np.full(n, sl), np.arange(p, p + n), np.full(n, a), np.zeros(n)], 1); ids[a:a + n] = t; last[i] = a + n - 1
        n = [(sl, len(t)) for sl, t in items]
        try: s.kv.begin(n, rows=at[:-1])
        except torch.cuda.OutOfMemoryError as e: raise EngineFull(str(e)[:200]) from e
        put(s.ctl, ctl); put(s.dense.tok, tok); put(s.dense.ids, ids); put(s.dense.last, last); s.graph(m, shared=True).launch(); s.kv.end(n); s.n["launches"] += 1; return at[:-1]
    # ---- prompts that leave out the deepest passes (docs/READ_SKIP.md)
    def leave_out(s, n):
        """sets read_skip to n = 0..12 for the prompts read from now on (chats that are there keep what they have). What the second launch needs is made once for every n. low: the rows that only write keys and values, in the buffers of the ordinary launch; top: the rows read in full, in buffers of their own; runs2: kv's tables for the two; table: where the rows of top come from"""
        if not 0 <= n <= 12: raise ValueError(f"read_skip = {n}: 0..12")
        if s.lean: raise ValueError("a prompt is being read")
        s.read_skip, s.first = n, 48 - n
        if n and n not in s.rooms: z = lambda *k: torch.zeros(*k, dtype=torch.int32, device="cuda"); full = [x for x in FULL if x == 32 or s.mixed]; s.rooms[n] = full, s.dense.thin(z(16), z(16), s.first), s.dense.twin(z(16), full[-1], s.first), (z(16, 8), z(16, 8)), z(full[-1], 4)
        if n: s.full, s.low, s.top, s.runs2, s.table = s.rooms[n]
    def _with(s, runs, f, *a, **k):
        """a call of kv that records another table of sequences than the launch's own"""
        old, s.kv.runs = s.kv.runs, runs
        try: f(*a, **k)
        finally: s.kv.runs = old
    def _skip_pass(s, g, j, m, full, S):
        d, b, (ra, rb) = s.dense, s.top, s.runs2; s.low.add_thin(g, j, m, **S); s._with(ra, s.kv.add_append, g, j, d.k, d.v, m)
        if not full: return
        if j == s.first: d.add_take(g, b, s.table, full, j)
        b.add_in(g, j, full, **S); s._with(rb, s.kv.add_attend, g, j, b.q, b.k, b.v, b.rel, b.sink, b.att, full); s._with(rb, s.kv.add_append, g, j, b.k, b.v, full); b.add_mid(g, j, full, **S); s.moe.add(g, j, b.x, b.moe, full); b.add_rest(g, j, s.table, full)
    def _cuts(s, n, rest):
        """a chat's n tokens in a launch, `rest` more of the same prompt in the next one or in the next call (-1: all in full) -> how many of them, from the first on, leave the passes out. The last KEEP are read in full (3 of them only lend their attention outputs), and what follows a launch without such rows has at least LEAST tokens"""
        return 0 if n < LEAST or rest < 0 else n if rest >= LEAST else n - KEEP
    def _run_skip(s, items, cuts, shared):
        """as _run (one chat) or _run_shared, cuts [rows that leave the passes out], not all 0 -> (first rows of the chats, their first rows in the second launch)"""
        from .kv_cache import B, W; up = lambda n: -(-n // 32) * 32; n = [(sl, len(t)) for sl, t in items]; left = [len(t) - c for (_, t), c in zip(items, cuts)]; at = np.cumsum([0] + [up(k) for _, k in n]).tolist(); to = np.cumsum([0] + [up(k) for k in left]).tolist(); full = 0 if not to[-1] else next(x for x in s.full if x >= to[-1]); m = next(x for x in (s.mixed if shared else s.sizes()) if x >= (at[-1] if shared else n[0][1]))
        for (sl, _), c in zip(n, cuts):
            if sl in s.lean and not c: raise ValueError(f"the prompt goes on with at least {LEAST} tokens")
        try: s.kv.begin(n, **(dict(rows=at[:-1]) if shared else dict(width=m)))
        except torch.cuda.OutOfMemoryError as e: raise EngineFull(str(e)[:200]) from e
        tok, tok2 = np.zeros((m, 4), np.int32), np.zeros((max(full, 1), 4), np.int32); tok[:, 3] = tok2[:, 3] = 1; table = np.full((max(full, 1), 4), -1, np.int32); table[:, 1] = 0; ids = np.zeros(m, np.int32); C = np.zeros((3, 16), np.int32); last = np.full((3, WIDTH), -1, np.int32); runs = np.zeros((2, 16, 8), np.int32); na = nb = 0; C[:, 1], C[:, 4], C[:, 8] = (m, m, full), int(shared), -1
        for i, ((sl, t), c, a, b) in enumerate(zip(items, cuts, at, to)):
            q = s.kv.seq[sl]; p, k, r = q["P"], len(t), len(t) - c; ids[a:a + k] = t; tok[a:a + k] = np.stack([np.full(k, sl), np.arange(p, p + k), np.full(k, a), np.zeros(k)], 1); last[0, i] = a + k - 1; E = q["E"] if not c else max(q["E"], (p + c - W) // B * B)
            if c: last[1, i] = a + c - 1; runs[0, na] = sl, p, q["E"], a, c, E, q["base"], q["low"]; na += 1
            if r: last[2, i] = b + r - 1; tok2[b:b + r] = np.stack([np.full(r, sl), np.arange(p + c, p + k), np.full(r, b), np.zeros(r)], 1); table[b:b + r, 0] = np.arange(a + c, a + k); table[b:b + LEND, 1] = int(c > 0); runs[1, nb] = sl, p + c, E, b, r, q["E2"], q["base"], q["low"]; nb += 1
            if not shared: C[:, 0], C[:, 1], C[:, 5] = (p, p, p + c), (k, c, r), sl
        for x, y in ((s.ctl, C[0]), (s.low.ctl, C[1]), (s.top.ctl, C[2]), (s.dense.ids, ids), (s.table, table), (s.runs2[0], runs[0]), (s.runs2[1], runs[1])) + (((s.dense.tok, tok), (s.top.tok, tok2), (s.dense.last, last[0]), (s.low.last, last[1]), (s.top.last, last[2])) if shared else ()): put(x, y)
        s.graph(m, shared=shared, full=full).launch(); s.kv.end(n); s.n["launches"] += 1
        for (sl, _), r in zip(n, left): (s.lean.discard if r else s.lean.add)(sl)
        return at[:-1], to[:-1]
    def _taps_skip(s, k, c, a, b, old):
        """as taps, for k tokens of a chat whose first c left the passes out: their last known state stands for the final one"""
        d, t, still = s.dense, s.top, s.dense.start(s.first); w, q, norm = s.fin[2], s.fin[0], s.fin[1]; H = lambda e, z, h, h18: ref.rms(ref.residual(q, torch.stack([e.E[z], e.H6[z], e.H12[2][z], h18], 1), h)) * norm; x, y = slice(a, a + c), slice(b, b + k - c); f, h18 = [], []
        if c: h = still[x]; v = d.H18[x] if s.first >= 42 else h; f.append(H(d, x, h, v)); h18.append(v)
        if c < k: v = t.H18[y]; f.append(H(t, y, t.R[y] + ref.conv(t.moe[y], torch.zeros_like(old) if c else old, w), v)); h18.append(v)
        z = slice(a, a + k); return torch.stack([d.F[0][z], d.F[1][z], torch.cat(h18), torch.cat(f)], 1)
    def _rested(s, i):
        if i in s.lean: raise ValueError("the last tokens of this sequence left passes out: its prompt must be read to an end first")
        return i
    def _reserve(s, items):
        """before the first launch of a call: room for all of them. Otherwise memory could run out between two launches, when the first tokens are already read"""
        try: s.kv.reserve(items)
        except torch.cuda.OutOfMemoryError as e: raise EngineFull(str(e)[:200]) from e
    # ---- sequences
    def _slot(s, h):
        if h not in s.slot: raise ValueError(f"no sequence {h}")
        return s.slot[h]
    def new(s, kv="auto"):
        if kv not in ("auto", s.mode) and MODE.get(kv) != MODE[s.mode]: raise ValueError(f"this engine was loaded with kv={s.mode}")
        if None not in s.kv.seq: raise EngineFull(f"all {s.chats} places for sequences are taken")
        s.slot[s.next] = s.kv.new(); s.next += 1; return s.next - 1
    def free(s, h): i = s._slot(h); s.kv.free(i); s.lean.discard(i); del s.slot[h]
    def length(s, h): return s.kv.length(s._slot(h))
    def _check(s, h, n):
        i = s._slot(h); q = s.kv.seq[i]; n and s._rested(i)
        if not (n == 0 or q["high"] - REWIND <= n <= q["P"]): raise ValueError(f"a sequence of {q['P']} tokens (longest {q['high']}) cannot go back to {n}")
        return i
    def fork(s, h, n):
        i = s._check(h, n)
        if n == 0: return s.new()
        if None not in s.kv.seq: raise EngineFull(f"all {s.chats} places for sequences are taken")
        t = s.kv.fork(i, n)
        for r in s.dense.ring.values(): [x[t].copy_(x[i]) for x in vars(r).values()]
        s.slot[s.next] = t; s.next += 1; return s.next - 1
    def _own(s, i, high): return s.kv.parts(i, high) + [x[i] for r in s.dense.ring.values() for x in vars(r).values()]
    def saved_size(s, h): i = s._slot(h); n = sum(v.nbytes for v in s._own(i, s.kv.seq[i]["high"])); return -(-n // CHUNK) * CHUNK
    def save(s, h):
        """the caller does not wait for the copies, and later launches of this sequence do not disturb them (one stream)"""
        i = s._rested(s._slot(h)); V = s._own(i, s.kv.seq[i]["high"]); r = s.kv.hold(i)
        try: b = Saved(r, sum(v.nbytes for v in V))
        except RuntimeError as e: s.kv.drop(r); raise EngineFull(f"no CPU memory for a snapshot: {str(e)[:200]}") from e
        try: b.move(V, True)
        except torch.cuda.OutOfMemoryError as e: s.kv.drop(r); raise EngineFull(f"no room for the work copy of a snapshot: {str(e)[:200]}") from e
        s.saved.add(b); return b
    def load(s, b, n):
        if b not in s.saved: raise ValueError("this blob was dropped")
        P, high = b.kv["P"], b.kv["high"]
        if not (0 < n <= P and n >= high - REWIND): raise ValueError(f"a sequence of {P} tokens (longest {high}) cannot go back to {n}")
        if None not in s.kv.seq: raise EngineFull(f"all {s.chats} places for sequences are taken")
        t = s.kv.seq.index(None)                                                                 # the place that take() will use
        try: s.kv.take(b.kv); b.move(s._own(t, high), False)
        except torch.cuda.OutOfMemoryError as e: s.kv.seq[t] is None or s.kv.free(t); raise EngineFull(f"no room for the work copy of a snapshot: {str(e)[:200]}") from e
        s.slot[s.next] = t; s.next += 1; n < P and s.kv.truncate(t, n); return s.next - 1
    def drop(s, b): s.saved.remove(b); s.kv.drop(b.kv)
    def truncate(s, h, n):
        i = s._check(h, n)
        if n == 0: s.kv.free(i); s.lean.discard(i); s.slot[h] = s.kv.new()
        else: s.kv.truncate(i, n)
    # ---- running
    def prefill(s, h, tokens, loop_exit=False, hidden=False, rest=0, wide=0):
        """rest: tokens of the same prompt that the next call brings, at least so many, before anything else is done with the sequence. Only read_skip needs it: with rest >= LEAST the logits mean nothing. -1: these tokens are read in full. wide: the largest launch allowed now, at most the engine's own `wide`: larger ones are faster, but nobody else gets a turn meanwhile. hidden=True: also [len(tokens), 4, 2304], the outputs of logical layers 17, 29, 41 and the final state of every token"""
        i = s._slot(h); n = len(tokens); tokens = [int(t) for t in tokens]
        if loop_exit: raise ValueError("loop_exit is not built into the graphs")
        if not 1 <= n <= PIECE: raise ValueError(f"{n} tokens: 1..{PIECE} in one call")
        if s.kv.length(i) + n > s.max_ctx: raise ValueError("the context is full")
        taps = []; w = [x for x in s.sizes()]; a = 0; s._reserve([(i, n, (n - 1) % w[-1] + 1)])
        while a < n:
            left = n - a; m = next((x for x in (2048, 1024) if x <= min(left, wide, s.wide)), None) or next((x for x in w if x >= left), w[-1]); k = min(left, m); last = a + k == n; old = s._before(i) if hidden else None
            if s.read_skip and (c := s._cuts(k, left - k if left > k and rest >= 0 else rest)) or i in s.lean:
                s._run_skip([(i, tokens[a:a + k])], [c], False); hidden and taps.append(s._taps_skip(k, c, 0, 0, old)); a += k; continue
            s._run([(i, tokens[a:a + k])], m, m, head=last)
            if hidden: taps.append(s.taps(k, old))
            a += k
        s.n["prefill_tokens"] += n; y = s.dense.head.logits[k - 1 if m <= 16 else 0].clone(); return (y, torch.cat(taps)) if hidden else y
    def prefill_many(s, items, hidden=False, rest=None):
        """pieces of several prompts in one launch (api.py). rest: for each what prefill's `rest` is. At most `piece` tokens each: prefill would read a longer one in two launches, and the place of the cut can change bits"""
        it = [(s._slot(h), [int(x) for x in t]) for h, t in items]; n = [len(t) for _, t in it]; rows = sum(-(-x // 32) * 32 for x in n)
        if not s.mixed or not 1 <= len(it) <= s.many or len({i for i, _ in it}) < len(it) or min(n) <= WIDTH or max(n) > s.piece or rows > s.mixed[-1]: raise ValueError(f"pieces of {n} tokens, {rows} rows: 1..{s.many} different sequences, {WIDTH + 1}..{s.piece} tokens each, at most {s.mixed[-1] if s.mixed else 0} rows")
        if any(s.kv.length(i) + len(t) > s.max_ctx for i, t in it): raise ValueError("the context is full")
        s._reserve([(i, len(t), len(t)) for i, t in it]); old = [s._before(i) for i, _ in it] if hidden else None; cuts = [s._cuts(x, r) for x, r in zip(n, rest or [0] * len(n))] if s.read_skip else []
        ends = sum(-(-(x - c) // 32) * 32 for x, c in zip(n, cuts)); mid = s.lean & {i for i, _ in it}
        if cuts and not mid and (2 * ends > next(x for x in s.mixed if x >= rows) or ends > s.full[-1]): cuts = []      # hardly a row less in the second launch: nothing to gain, so all in full
        if any(cuts) or mid:
            if len(it) > 1 and ends > s.full[-1]: k = len(it) // 2; r = rest or [0] * len(n); x, y = s.prefill_many(items[:k], hidden, r[:k]), s.prefill_many(items[k:], hidden, r[k:]); return (torch.cat([x[0], y[0]]), x[1] + y[1]) if hidden else torch.cat([x, y])      # too many rows at the ends of prompts for the second launch
            at, to = s._run_skip(it, cuts, True); s.n["prefill_tokens"] += sum(n); y = s.dense.head.logits[:len(it)].clone(); return (y, [s._taps_skip(k, c, a, b, o) for k, c, a, b, o in zip(n, cuts, at, to, old)]) if hidden else y
        at = s._run_shared(it); s.n["prefill_tokens"] += sum(n); y = s.dense.head.logits[:len(it)].clone()
        return (y, [s.taps(k, o, a) for a, k, o in zip(at, n, old)]) if hidden else y
    def sizes(s): return list(s.widths) + [x for x in (32, 64, 128, 192, 256, 320, 384, 448, 512, 1024, 2048) if x <= s.piece]      # rows of a launch for one prompt; every empty row costs time, every size a recorded graph
    def _before(s, i):
        """the expert outputs of layer 47 for the 3 tokens before the next one (its convolution needs them), read before a launch overwrites them"""
        p = s.kv.length(i); r = s.dense.ring[47].mlp[i]; return torch.stack([r[q % len(r)] if q >= 0 else torch.zeros_like(r[0]) for q in range(p - 3, p)])
    def taps(s, m, old=None, a=0):
        """outputs of layers 17, 29, 41 and the final state of the last launch, [m, 4, 2304], rows a .. a + m - 1. old: long pieces compute the final state of their last token only, so it is made here for all, in PyTorch, from the buffers that the launch left (_before)"""
        d, z = s.dense, slice(a, a + m); f = d.final[z] if old is None else None
        if old is not None: h = d.R[z] + ref.conv(d.moe[z], old, s.fin[2]); f = ref.rms(ref.residual(s.fin[0], torch.stack([x[z] for x in (d.E, d.H6, d.H12[2], d.H18)], 1), h)) * s.fin[1]
        return torch.stack([x[z] for x in (d.F[0], d.F[1], d.H18)] + [f], 1)
    def _groups(s, items):
        """splits a step into launches, the cheapest way for chats ordered by length: [(places in items, width, m)]. PRICE: rough cost of a launch of m tokens, only used to choose"""
        idx = sorted(range(len(items)), key=lambda i: -len(items[i][1])); up = lambda n: next(x for x in s.widths if x >= n); best = [(0., [])]
        for b in range(1, len(idx) + 1):
            o = []
            for a in range(b):
                w = up(len(items[idx[a]][1])); m = w * up(b - a)
                if m <= WIDTH: o.append((best[a][0] + PRICE[m], best[a][1] + [(sorted(idx[a:b]), w, m)]))
            best.append(min(o, key=lambda x: x[0]))
        return best[-1][1]
    def _how(s, rows, m):
        """rows {row of the launch: (temperature, key)} -> flags. The output layer then draws a token for the rows with a temperature above 0 and takes the best one for the others"""
        if not any(T > 0 for T, _ in rows.values()): return 0
        H, K = np.zeros((m, 4), np.float32), np.zeros((m, 2), np.uint32)
        for r, (T, k) in rows.items():
            if T > 0: H[r] = (1 / T, -1e30, 0, 0); K[r] = (k & 0xFFFFFFFF, k >> 32)
        put(s.dense.head.how, H); put(s.dense.head.seed, K); return 2
    def step(s, items, mask=None, budget=0, hidden=False, draw=None, logits=True):
        it = [(s._rested(s._slot(h)), [int(x) for x in t]) for h, t in items]; n = [len(t) for _, t in it]
        if not it or min(n) < 1 or sum(n) > WIDTH or len({i for i, _ in it}) < len(it): raise ValueError("1..16 tokens in all, every sequence once, no empty list")
        if 0 < budget < 8: raise ValueError("an expert budget must be 0 (exact) or at least 8")
        if any(s.kv.length(i) + len(t) > s.max_ctx for i, t in it): raise ValueError("the context is full")
        s._reserve([(i, len(t), len(t)) for i, t in it]); start = np.cumsum([0] + n); y = [None] * len(it); tap = [None] * len(it); ids = [None] * len(it)
        if draw is None and not logits or draw is not None and (len(draw) != sum(n) or not s.dense.card_draw): raise ValueError("draw: one entry for every token, in an engine loaded with card_draw; logits=False only with draw")
        for idx, w, m in s._groups(it):
            if mask is not None:
                M = torch.as_tensor(mask.astype(np.int64) if isinstance(mask, np.ndarray) else mask); M = torch.where(M >= 1 << 31, M - (1 << 32), M).int() if M.dtype == torch.int64 else M.view(torch.int32); [s.dense.head.mask[a * w:a * w + n[i]].copy_(M[start[i]:start[i + 1]]) for a, i in enumerate(idx)]
            pick = s._how({a * w + j: draw[start[i] + j] for a, i in enumerate(idx) for j in range(n[i])}, m) if draw is not None else 0
            s._run([it[i] for i in idx], m, w, budget=budget, flags=int(mask is not None) | pick | (0 if logits else 4))
            T = s.taps(m) if hidden else None; b = torch.bitwise_not(s.dense.head.best[:m].view(torch.int32)[::2]) if draw is not None else None      # low word of best = 2^32 - 1 - token
            for a, i in enumerate(idx):
                z = slice(a * w, a * w + n[i]); tap[i] = T[z] if hidden else None
                if logits: y[i] = s.dense.head.logits[z].clone()
                if draw is not None: ids[i] = b[z]
        s.n["steps"] += 1; s.n["step_tokens"] += sum(n); y = None if not logits else y[0] if len(y) == 1 else torch.cat(y)
        if draw is not None: return y, torch.cat(tap) if hidden else None, torch.cat(ids)
        return (y, torch.cat(tap)) if hidden else y
    def generate(s, h, token, n, temp=0., seed=0):
        """appends token and n - 1 more, each chosen on the GPU: the best one, or drawn from softmax(logits / temp) by (seed, place). -> n new token ids; the last one is not fed"""
        i = s._slot(h); out = []; hd = s.dense.head
        for k in range(n):
            if temp: put(hd.how, np.array([1 / temp, -1e30, 0, 0], np.float32)); put(hd.seed, np.array([seed, s.kv.length(i)], np.int32))
            s._run([(i, [token])], 1, 1, flags=4 | (2 if temp else 0)); token = hd.winners(1)[0]; out.append(token); s.n["steps"] += 1; s.n["step_tokens"] += 1
        return out
    # ---- facts
    def cost(s, n, kv="auto"): k = s.kv; per = sum(t[:, 0].numel() * t.element_size() for t in (k.ring, k.scale, k.hot, k.near)); return per + k.page * -(-max(0, n - 320) // 64)
    def stats(s):
        k = s.kv; per = sum(t[:, 0].numel() * t.element_size() for t in (k.ring, k.scale, k.hot, k.near)); used = per * len(s.slot) + k.page * int((k.refs > 0).sum()); free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        mine = {p for i in s.slot.values() for p in k.seq[i]["pages"]}; only = {p for b in s.saved for p in b.kv["pages"]} - mine
        return dict(s.n, saved=len(s.saved), saved_cpu=sum(b.cpu for b in s.saved), saved_card=len(only) * k.page, kv_used=used, kv_limit=per * s.chats + k.page * len(k.refs) + max(0, free - (300 << 20)), memory=dict(s.mem, kv=k.vram()), graphs=len(s.G))
    def timings(s, m=1, reps=30, context=64):
        """milliseconds of every kind of part in a step of m tokens (launched one by one, so without the graph's saving), of the whole chain launched directly and as a graph. Uses and clears one sequence of `context` tokens"""
        h = s.new(); i = s.slot[h]; ids = (list(range(1000, 9000)) * (context // 8000 + 1))[:context]; [s.prefill(h, ids[a:a + PIECE]) for a in range(0, context, PIECE)]; s._run([(i, list(range(2000, 2000 + m)))], m, m); s.kv.truncate(i, context); T = {}
        for _ in range(reps):
            s.kv.begin([(i, m)], width=m); E = []
            def stage(name, j): e = torch.cuda.Event(enable_timing=True); e.record(); E.append((name, e))
            s.chain(nv.Direct(), m, stage=stage); nv.sync(); one = {}
            for (name, a), (_, b) in zip(E, E[1:]): one[name] = one.get(name, 0.) + a.elapsed_time(b)
            [T.setdefault(k, []).append(v) for k, v in one.items()]
        out = {k: float(np.median(v)) for k, v in T.items()}; out["sum of parts"] = sum(out.values()); s.kv.begin([(i, m)], width=m); g = s.graph(m); out["graph"] = nv.time_ms(g.launch, reps, 3); s.free(h); return {k: round(v, 4) for k, v in out.items()}
def hot_list(raw, share):
    """at most this share of the experts, unpacked to 4 bits (code 9 of moe.py, exact), and only those whose measured time gets shorter by it (formats.choose_hot says so in one line). None = nothing is gained"""
    from . import formats; P = formats.choose_hot(raw, share); return (9, [sorted(e for l, e in P if l == k) for k in range(24)]) if P else None
def load_engine(path=None, ctx=32768, kv="auto", hot_experts=0., chats=8, cut=None, piece=512, exact=False, share=None, read_skip=0, wide=0, **test):
    """path: weights file or .ncut3; cut: file with a unit mask for it (loader.load_cut). hot_experts: share of experts kept unpacked (exact); 0 = none. share: see Model; None = 640 rows, or 0 where pieces do not have the usual 512 tokens. read_skip, wide: see Model"""
    if kv not in MODE: raise ValueError(f"kv={kv} is not in this release: only {', '.join(MODE)}")
    raw = loader.Raw(path or loader.SRC); return Model(raw, ctx=ctx, kv=kv, chats=chats, cut=loader.load_cut(cut) if cut else None, piece=piece, hot=hot_experts, exact=exact, share=(640 if piece == 512 else 0) if share is None else share, read_skip=read_skip, wide=wide, **test)
