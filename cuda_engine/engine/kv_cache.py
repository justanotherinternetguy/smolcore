"""kv_cache.py : the memory of the attention layers (keys and values of all earlier tokens) and the attention over it.
    kv = KV(bank, max_ctx=8192, mode="fp16", ring="fp16", slots=1)      # bank [24, 16, 1024]: the position-bias profiles of the 24 stored layers
    s = kv.new(); kv.begin([(s, m)])                                    # BEFORE every launch: m new tokens for sequence s (several pairs: several chats in one step). Fills kv.runs, gets pages, seals blocks
    kv.add_attend(g, j, q, k, v, rel, sink, out, m, chats=1)            # logical layer j: out [m, 24, 128]. m <= 16 also stores the new tokens. chats > 1: m / chats tokens each
    kv.add_append(g, j, k, v, m)                                        # only for prompt pieces (m > 16), after add_attend
    kv.end([(s, m)])                                                    # after the launch: the sequence is m tokens longer (host bookkeeping only)
    kv.truncate(s, n); t = kv.fork(s, n); kv.free(s); blob = kv.save(s); s = kv.load(blob); kv.drop(blob)
Layouts of q, k, v, rel, sink: csrc/kv_attention.cu. A graph is recorded once per width; it reads positions from kv.runs.
Modes: see plan(). Sealed blocks in fp16, or TurboQuant-like codes of 1 to 4.5 bits (csrc/kv_codec.cuh), bits chosen per layer and pass (LoopKV).
40 sliding layers: rings of 1,024 + 16 entries, fp16 / int8 / int4. 8 full layers: the first 64 tokens and the last 256..335 in fp16, everything between in sealed blocks of 64 tokens, one page a block for all 8 layers;
pages never change, so sequences share them (fork) and only the ring part (`state`) is copied. How far back a sequence can go: 16 tokens, or any length while it is under 1,040 tokens, or a `save`d point.
Layers with fp16 or int8 stores also keep what these lose of the newest tokens (`near`, 2 NEAR entries): a query reads the last NEAR tokens exactly. After truncate by more than NEAR tokens, or a fork that far back, these are missing before the cut:
the next NEAR - 1 tokens then read some near tokens from the plain store (fp16: error about 1e-4 instead of 1e-6, other bits than a sequence that never took the detour). Who needs equal bits goes back to a saved point."""
import json, os, torch, numpy as np
from cuda_engine import nv
B, W, SINK, RING, HOT, NEAR = 64, 256, 64, 1040, 336, 32; CODE = dict(fp16=0, int8=1, int4=2); VB = (256, 128, 64); KEEP = 268 << 20
FULL = [5, 11, 17, 23, 29, 35, 41, 47]; SLIDE = [j for j in range(48) if j not in FULL]      # logical layers
BOOKS = os.path.join(os.path.dirname(__file__), "../../results/ncore_kv_vq.pt")
def stored(j): return j if j < 6 else 6 + (j - 6) % 12 if j < 42 else j - 24
def split(b):
    """bits a number -> (coarse planes, half extra planes): 3 -> (2, 2), 2.5 -> (2, 1), 1 -> (1, 0)"""
    c = int(b); assert 1 <= b <= 4.5 and b * 2 == int(b * 2); return (1, 0) if b == 1 else (c - 1, 2) if b == c else (c, 1)
def vq_bytes(c, t): return t * B * 128 // c + 432                                                           # one head, 64 tokens, three passes, keys or values
def cell_bytes(b, est=0): c, f = split(b); return c * 1024 + f * 512 + 64 * (1 + est) + 80                 # one head, 64 tokens, keys or values
# ---- the same codes in plain PyTorch: the check for the kernels, and what the profiler puts into the whole model
SG = ((0x9E3779B9, 0x7F4A7C15, 0xF39CC060, 0x5CEDC834), (0x2545F491, 0x4F6CDD1D, 0xD1B54A32, 0xD192ED03))
LC = ((.7995,), (.4525, 1.5053), (.2446, .7536, 1.337, 2.1318), (.1282, .3872, .6547, .9384, 1.2492, 1.6057, 2.0472, 2.6899))
LF = ((.3794, 1.3651), (.2226, .6997, 1.2142, 1.9365), (.1217, .3699, .6231, .8932, 1.1829, 1.5158, 1.908, 2.479), (.064, .1927, .322, .4534, .587, .7245, .8661, 1.0141, 1.1692, 1.3348, 1.5126, 1.7092, 1.929, 2.1888, 2.5072, 2.9804))
LT = ((), (.9789,), (.4991, 1.0453, 1.7344), (.2577, .5209, .7966, 1.0938, 1.4275, 1.8265, 2.3686))
def rotation(which=0, dev="cpu"):
    """R [128, 128]: x -> x @ R.T is the rotation of the kernels"""
    i = torch.arange(128); a = i[:, None] & i[None]; par = sum((a >> b) & 1 for b in range(7)) & 1; sg = torch.tensor([1 - 2 * ((SG[which][c >> 5] >> (c & 31)) & 1) for c in range(128)]); return ((1 - 2 * par) * sg).float().to(dev) * 128 ** -.5
def len8(x): return torch.exp2((torch.log2(x.clamp(min=1e-6)) * 16).round().clamp(-128, 127) / 16)
def sim(x, bits, est=0, mean=True, fine=True):
    """x [n, heads, 128], n a multiple of 64, natural basis -> what the sealed blocks give back, natural basis"""
    C, F = split(bits); R = rotation(0, x.device); n, h, _ = x.shape; x = (x.float() @ R.T).view(n // B, B, h, 128); m = x.mean(1, keepdim=True) * mean; st = (m.square().mean(-1, keepdim=True).sqrt() * .3352).clamp(min=1e-6).half().float()
    m = st * ((m / st).floor().clamp(-8, 7) + .5) * mean; x = x - m; s = x.square().mean(-1, keepdim=True).sqrt().clamp(min=1e-6); t = (x / s).abs(); lc, lf = (torch.tensor(a[C - 1], device=x.device) for a in (LC, LF)); c = torch.bucketize(t, torch.tensor(LT[C - 1], device=x.device)); f = (t > lc[c]).long()
    l = lc[c]; has = torch.arange(128, device=x.device) < F * 64; l = torch.where(has, lf[2 * c + f], l) if not est else l; sg = torch.where(x >= 0, 1., -1.)
    if est: y = sg * l * len8(s); R2 = rotation(1, x.device); r = (x - y) @ R2.T; y = y + len8(1.2533141 * r.square().mean(-1, keepdim=True).sqrt()) * torch.where(r >= 0, 1., -1.) @ R2
    else: rho = len8(s * 128 / (t * l).sum(-1, keepdim=True)); y = sg * rho * (l if fine else lc[c])
    return ((y + m) @ R).view(n, h, 128)
def int8(x):
    """x [.., 128] -> what an int8 ring gives back"""
    s = (x.float().abs().amax(-1, keepdim=True) / 127).half().float(); return (s * (x.float() / s.clamp(min=1e-7)).round().clamp(-127, 127)).half().float()
# ---- LoopVQ: one code for the same token in all three passes of a stored layer
def vq_norm(x):
    """x [n, 3, 8, 128] (n a multiple of 64) -> unit-size rest, its length, block mean (as stored), each [n, 3, 8, .]"""
    n = len(x); x = x.float().view(n // B, B, 3, 8, 128); m = x.mean(1, keepdim=True); st = (m.square().mean(-1, keepdim=True).sqrt() * .3352).clamp(min=1e-6).half().float(); m = st * ((m / st).floor().clamp(-8, 7) + .5); r = len8((x - m).square().mean(-1, keepdim=True).sqrt())
    return ((x - m) / r).reshape(n, 3, 8, 128), r.reshape(n, 3, 8, 1), m.expand(-1, B, -1, -1, -1).reshape(n, 3, 8, 128)
def vq_group(y, c): n = len(y); return y.permute(0, 2, 3, 1).reshape(n, 8 * 128 // c, c, 3).permute(1, 0, 3, 2).reshape(8 * 128 // c, n, 3 * c)      # [codebooks, n, 3 c]: numbers of one codebook, pass by pass
def vq_ungroup(z, c): n = z.shape[1]; return z.view(8 * 128 // c, n, 3, c).permute(1, 2, 0, 3).reshape(n, 3, 8, 128)
def vq_near(z, cb, step=2048): return torch.cat([(z[:, a:a + step].square().sum(-1, keepdim=True) - 2 * z[:, a:a + step] @ cb.transpose(1, 2) + cb.square().sum(-1)[:, None]).argmin(-1) for a in range(0, z.shape[1], step)], 1)
def vq_train(x, c, stages=1, it=25, seed=0):
    """k-means of 256 entries for every group of c channels x 3 passes, stage after stage on what is left -> [stages, 8 * 128 / c, 256, 3 c]"""
    z = vq_group(vq_norm(x)[0], c); G, n, d = z.shape; g = torch.Generator(z.device).manual_seed(seed); out = []
    for _ in range(stages):
        cb = z[:, torch.randperm(n, device=z.device, generator=g)[:256]].clone()
        for _ in range(it):
            i = vq_near(z, cb); num = torch.zeros_like(cb).scatter_add_(1, i[..., None].expand(-1, -1, d), z); cnt = torch.zeros(G, 256, device=z.device).scatter_add_(1, i, torch.ones_like(i, dtype=torch.float)); far = z[torch.arange(G)[:, None], torch.randint(0, n, (G, 256), device=z.device, generator=g)]
            cb = torch.where(cnt[..., None] > 0, num / cnt[..., None].clamp(min=1), far)
        z = z - cb.gather(1, vq_near(z, cb)[..., None].expand(-1, -1, d)); out.append(cb)
    return torch.stack(out)
def vq_sim(x, cb):
    """x [n, 3, 8, 128] -> what the joint code gives back"""
    c = cb.shape[-1] // 3; y, r, m = vq_norm(x); z = vq_group(y, c); q = torch.zeros_like(z)
    for b in cb: q += b.gather(1, vq_near(z - q, b)[..., None].expand(-1, -1, 3 * c))
    return vq_ungroup(q, c) * r + m
def plan(mode):
    """mode -> 8 cells, one a full layer: None = fp16, or dict(k=bits, v=bits, est=0|1, dyn=0|1), or dict(share=f): reads the pages of full layer f and stores none, or dict(vq=g, p=pass, k=(c, s), v=(c, s)): LoopVQ with s codes of 8 bits for every c = 4 | 8 channels x 3 passes, one code for the three passes of looped layer g (g 0: cells 1 3 5, g 1: cells 2 4 6; always all three). mode: fp16 | tq<k>[,<v>] | a json file or list of cells
    | precise (uniform 4 bits) | balanced | compact: the plans found by the profiler (bench_phase2_kv.py plan), kept in engine/kv_plans.json together with the ring format they were made for (plan_ring)"""
    if isinstance(mode, list): return mode
    if mode == "fp16": return [None] * 8
    if mode.startswith("tq"): k, *v = mode[2:].split(","); return [dict(k=float(k), v=float(v[0] if v else k))] * 8
    if mode.endswith(".json"): return json.load(open(mode))
    return json.load(open(os.path.join(os.path.dirname(__file__), "kv_plans.json")))[mode]["cells"]
def plan_ring(mode):
    """ring format that a named plan was made for; fp16 for every other mode"""
    if mode == "fp16" or mode.startswith("tq"): return "fp16"
    return json.load(open(os.path.join(os.path.dirname(__file__), "kv_plans.json"))).get(mode, {}).get("ring", "fp16")
class KV:
    def __init__(s, bank, max_ctx=8192, mode="fp16", ring="fp16", slots=1, chunks=None, books=None, exact=False, many=1, dev="cuda"):
        """exact: steps with the slow fp32 kernel, the yardstick (always used for est and dyn). chunks: blocks that share the tokens of one step, sliding and full layers; None = (6, 12) for 16-bit history, the best of a sweep on 48 SMs (26 Dec), (10, 46) for the packed modes, not measured with fewer. Another number changes the last bits of steps, not of prompt pieces.
        many: most sequences that read prompt pieces in one launch (docs/PREFILL_MANY.md), at most 16"""
        chunks = chunks or ((6, 12) if (mode, ring) == ("fp16", "fp16") else (10, 46)); s.max_ctx, s.mode, s.slots, s.C, s.exact, s.many, s.dev, s.plan = max_ctx, mode, slots, chunks, exact, many, dev, plan(mode); s.codec = CODE[ring]; s.np = (max_ctx + B - 1) // B; s.bank = bank.to(dev).transpose(1, 2).half().contiguous(); s.bank32 = bank.to(dev).transpose(1, 2).float().contiguous() if exact or any(c and (c.get("est") or c.get("dyn")) for c in s.plan) else None
        s.ring = torch.zeros(40, slots, 2, 8, RING, VB[s.codec], dtype=torch.uint8, device=dev); s.scale = torch.zeros(40, slots, 2, 8, RING if s.codec else 1, dtype=torch.int16, device=dev)
        s.hot = torch.zeros(8, slots, 2, 8, SINK + HOT, 256, dtype=torch.uint8, device=dev); s.runs = torch.zeros(16, 8, dtype=torch.int32, device=dev)
        s.fine = [j for j in range(48) if (s.codec < 2 if j in SLIDE else s._store(j)[2]["TQ"] == 0)]; s.near = torch.zeros(max(1, len(s.fine)), slots, 2, 8, 2 * NEAR, 128, dtype=torch.half, device=dev)      # what the store loses of the last tokens, layers with fp16 or int8 stores
        s.pt = torch.zeros(slots, s.np, dtype=torch.int64, device=dev); s.part = torch.zeros(max(max(4, slots) * 8 * 16 * max(chunks), 16 * 24 * 16) * 130, device=dev); s.cnt = torch.zeros(16 * 8, dtype=torch.int32, device=dev)      # partial sums of a step: up to 4 groups of 16 rows for 2 chats with 8 tokens each
        s.off, s.page = [], 0                                                                                                                           # byte offsets of keys and values of each full layer in a page
        for c in s.plan:
            if c and "share" in c or c and c.get("p", 0) > 0: s.off.append(None); continue
            if c and "vq" in c: a, b = (8 * vq_bytes(*c[x]) for x in "kv"); s.off.append((s.page, s.page + a)); s.page += a + b; continue
            a, b = (8 * cell_bytes(c[x], c.get("est", 0)) if c else 8 * B * 256 for x in "kv"); s.off.append((s.page, s.page + a)); s.page += a + b
        s.off = [s.off[s.plan[f]["share"] if "share" in s.plan[f] else 1 + s.plan[f]["vq"]] if o is None else o for f, o in enumerate(s.off)]
        s.vq = {c["vq"]: c for c in s.plan if c and "vq" in c}; s.stage = {}; s.books = {}                                                              # LoopVQ codebooks [pass, all of a pass] fp16, order in kv_codec.cuh
        if s.vq and books is None: books = torch.load(BOOKS, weights_only=True)
        for g, c in s.vq.items(): s.books[g] = torch.cat([books[(g, x, *c[x])].view(c[x][1], 8, 128 // c[x][0], 256, 3, c[x][0]).permute(4, 1, 0, 2, 3, 5).flatten(1) for x in "kv"], 1).half().to(dev)
        s.pool, s.addr, s.refs, s.empty = [], np.zeros(0, np.int64), np.zeros(0, np.int32), []; s.seq = [None] * slots; s.M = {}
    # ---- kernels
    def _fn(s, file, name, **D):
        key = (file, *sorted(D.items()))
        if key not in s.M: s.M[key] = nv.Module(f"csrc/{file}.cu", D, ("-fmad=false",) if file != "kv_attention_fp32" and (D["CODEC"] or D["TQ"]) else ())      # packed history: the source alone says how it rounds; the 16-bit kernels keep the compiler's choices they were released with
        return s.M[key].fn(name)
    def _store(s, j):
        if j in FULL:
            f = FULL.index(j); c = s.plan[f]; c = s.plan[c["share"]] if c and "share" in c else c; D = dict(WIN=0, CODEC=0, TQ=0)
            if c and "vq" in c: D.update(TQ=2, KC=c["k"][0], KS=c["k"][1], VC=c["v"][0], VS=c["v"][1], VP=c["p"])
            elif c: (kc, kf), (vc, vf) = split(c["k"]), split(c["v"]); D.update(TQ=1, EST=c.get("est", 0), KC=kc, KF=kf, VC=vc, VF=vf)
            return s.hot[f], s.scale[0], D
        return s.ring[SLIDE.index(j)], s.scale[SLIDE.index(j)], dict(WIN=1, CODEC=s.codec, TQ=0)
    def _near(s, j, D):
        """layers with fp16 or int8 stores: the ring of what the store loses, and the kernels are told to use it"""
        if j not in s.fine: return s.near[0]
        D["NEAR"] = NEAR; return s.near[s.fine.index(j)]
    def _cb(s, f): c = s.plan[f]; return s.books[c["vq"]][c["p"]] if c and "vq" in c else s.scale[0]
    def add_attend(s, g, j, q, k, v, rel, sink, out, m, chats=1, shared=True):
        """m <= 16: a power of two; chats must divide m. Longer: prompt pieces, m a multiple of 32, of up to s.many sequences (rows and true lengths: begin(rows=)). shared=False: a graph that only ever reads one sequence, with a few empty blocks less; same bits"""
        st, sc, D = s._store(j); f = FULL.index(j) if j in FULL else 0; c = s.plan[f] if j in FULL else None; c = s.plan[c["share"]] if c and "share" in c else c or {}; w = m // chats; old = s.exact or c.get("est") or c.get("dyn")
        tail = [q, k, v, rel, sink, (s.bank32 if old and m <= 16 else s.bank)[stored(j)], out, s.runs, st, sc, s.pt, nv.i32(s.np), nv.i32(s.off[f][0]), nv.i32(s.off[f][1]), s._cb(f)]
        if not old or m > 16: tail.append(s._near(j, D))
        if m > 16: assert not c.get("est"), "est: steps only"; D.pop("EST", 0); return g.add(s._fn("kv_attention", "attend", PIECE=1, GP=1, CHUNKS=1, **D), ((3 * m + 127) // 128 + s._others(m, shared), 8, 1), (256, 1, 1), tail)
        if old: QT = min(w, 4); return g.add(s._fn("kv_attention_fp32", "attend", QT=QT, GP=w // QT, CHUNKS=16, APPEND=1, DYN=c.get("dyn", 0), **D), (m // QT, 16, 8), (256, 1, 1), tail + [s.part, s.cnt])
        D.pop("EST", 0); G = (3 * w + 15) // 16; C = s.C[j in FULL]; g.add(s._fn("kv_attention", "attend", PIECE=0, GP=G, ONE=int(w == 1), CHUNKS=C, **D), (G * chats, C, 8), (128, 1, 1), tail + [s.part, s.cnt])
    def _others(s, m, shared): return min(s.many, m // 32) - 1 if shared else 0             # more sequences than one that a launch of m rows can hold: each may leave its last block partly empty
    def add_append(s, g, j, k, v, m, shared=True):
        """prompt pieces: seal the blocks that become old enough, then store the last tokens"""
        st, sc, D = s._store(j); near = s._near(j, D)
        if j in FULL and s.plan[f := FULL.index(j)] and "vq" in s.plan[f]:                                # LoopVQ: hold passes 1 and 2 until pass 3 is there, then seal all three and store
            u = s.plan[f]["vq"]; st3 = s.stage[u, m] = s.stage[u, m] if (u, m) in s.stage else torch.zeros(3, 2, m, 8, 128, dtype=torch.half, device=s.dev); G = ((m + 7) // 8, 8, 2); g.add(s._fn("kv_turboquant", "hold", **D), G, (256, 1, 1), [k, v, s.runs, st3, nv.i32(m)])
            if s.plan[f]["p"] == 2:
                s._seal3(u, st3, m, m // B + 2, g)
                for r in range(3): st, _, D = s._store(FULL[1 + u + 2 * r]); g.add(s._fn("kv_turboquant", "unhold", **D), G, (256, 1, 1), [st3, s.runs, st, nv.i32(m)])
            return
        if j in FULL: s._pages_kernel("seal", FULL.index(j), k, v, m // B + 2 + s._others(m, shared), g)
        g.add(s._fn("kv_turboquant", "append", **D), ((m + 7) // 8, 8, 2), (256, 1, 1), [k, v, s.runs, st, sc, near])
    # ---- sequences
    def new(s):
        i = s.seq.index(None); s.seq[i] = dict(P=0, E=B, base=B, high=0, low=0, pages=[]); return i          # P tokens stored; low: tokens before it have no lost halves in `near`; base: tokens before it (after 64) have no plain copy any more, else the kernel reads the last 256..319 before each query from the plain store; blocks 1 .. E / 64 - 1 are sealed (block 0 = the first tokens, never sealed); high = most tokens ever written
    def length(s, i): return s.seq[i]["P"]
    def free(s, i): s._drop(s.seq[i], B); s.seq[i] = None
    def _drop(s, q, E):
        for p in q["pages"][E // B - 1:]:
            s.refs[p] -= 1
            if not s.refs[p]: s.empty.append(p)
        del q["pages"][E // B - 1:]; q["E"] = min(q["E"], E)
    def _pages(s, i, E):
        """pages for the sealed blocks up to token E; the pool grows by 16 pages (1,024 tokens) at a time"""
        q = s.seq[i]; a = len(q["pages"]); n = E // B - 1 - a
        if n <= 0: return
        while len(s.empty) < n: s._grow()
        new = [s.empty.pop() for _ in range(n)]; s.refs[new] = 1; q["pages"] += new; s._point(i, a)
    def _grow(s):
        """16 pages (32 MiB) more. KEEP always stays free on the card, since pages never go back to PyTorch and a step needs room for a moment: drawing 16 rows with top_p < 1 about 250 MB (estimate: 5 tables of 8-byte
        numbers, 3 more inside sort, the logits). KEEP + 32 MiB = the 300 MiB that Model.stats leaves out of kv_limit. PyTorch's own unused memory does not count, as it may lie in pieces that are too small"""
        need = 16 * s.page + KEEP; free = lambda: torch.cuda.mem_get_info()[0]
        if s.dev != "cpu" and free() < need:
            torch.cuda.empty_cache()
            if free() < need: raise torch.cuda.OutOfMemoryError(f"the memory for chats is used up ({len(s.addr)} pages); {KEEP >> 20} MiB stay free for the work of a step")
        t = torch.empty(16, s.page, dtype=torch.uint8, device=s.dev); s.pool.append(t); k = len(s.addr); s.addr = np.append(s.addr, t.data_ptr() + np.arange(16) * s.page); s.refs = np.append(s.refs, np.zeros(16, np.int32)); s.empty += range(k + 15, k - 1, -1)
    def reserve(s, items):
        """items [(sequence, new tokens of a whole call, tokens of its last launch)]: makes the pool large enough for all launches of the call (same rule as begin), so that a full card shows before the first launch, while nothing has changed"""
        need = 0
        for i, n, last in items: q = s.seq[i]; need += max(0, max(q["E"], (q["P"] + n - (last <= 16) - W) // B * B) // B - 1 - len(q["pages"]))
        while len(s.empty) < need: s._grow()
    def _point(s, i, a): p = s.seq[i]["pages"]; s.pt[i, a + 1:len(p) + 1] = torch.from_numpy(s.addr[p[a:]]).to(s.dev)
    def _pages_kernel(s, name, f, k, v, blocks, g=nv.Direct()):
        """seal or unseal blocks of full layer f as runs[0] says"""
        if name == "seal" and (c := s.plan[f]):
            if "share" in c or c.get("p", 0) > 0: return
            if "vq" in c: return s._seal3(c["vq"], s.scale[0], 1, blocks, g)
        st, sc, D = s._store(FULL[f]); g.add(s._fn("kv_turboquant", name, **D), (blocks, 8, 2), (256, 1, 1), [k, v, s.runs, st, sc, s.pt, nv.i32(s.np), nv.i32(s.off[f][0]), nv.i32(s.off[f][1])] + ([s._cb(f)] if name == "unseal" else []))
    def _seal3(s, u, stage, m, blocks, g):
        """LoopVQ: blocks of looped layer u, all three passes together"""
        f = 1 + u; D = s._store(FULL[f])[2]; g.add(s._fn("kv_turboquant", "seal3", **D), (blocks, 8, 2), (256, 1, 1), [stage, nv.i32(m), s.runs, *(s.hot[f + 2 * r] for r in range(3)), s.pt, nv.i32(s.np), nv.i32(s.off[f][0]), nv.i32(s.off[f][1]), s.books[u]])
    def _table(s, rows): t = torch.zeros(16, 8, dtype=torch.int32); t[:len(rows)] = torch.tensor(rows, dtype=torch.int32); s.runs.copy_(t.pin_memory(), non_blocking=True)
    def begin(s, items, width=1, rows=None):
        """items [(sequence, new tokens)]; with several, sequence i owns the rows i * width ... of q, k, v (width = tokens a chat in the recorded graph).
        rows: first row of every item in a launch of prompt pieces that several chats share (docs/PREFILL_MANY.md): multiples of 32, no overlap, 17 tokens or more each (up to 16 are read by the kernel for steps, which gives other bits).
        A chat gets the same bits as in a launch of its own, whatever stands beside it and however large m is"""
        if rows is not None:
            at = sorted((r, n) for r, (_, n) in zip(rows, items))
            if s.vq or not len(rows) == len(items) == len({i for i, _ in items}) <= s.many or min(n for _, n in items) < 17 or any(r % 32 for r in rows) or any(a + n > b for (a, n), (b, _) in zip(at, at[1:])): raise ValueError(f"{len(items)} chats cannot read in one launch like this (at most {s.many}, 17 tokens or more each, rows of their own from a multiple of 32 on, no LoopVQ)")
        table = []; k = s.cnt
        for x, (i, n) in enumerate(items):
            q = s.seq[i]; assert q["P"] + n <= s.max_ctx, "context is full"; E = max(q["E"], (q["P"] + (n - 1 if n <= 16 else 0) - W) // B * B)      # a step: up to what its last query reads from sealed blocks
            if E > q["E"]:                                                          # blocks that got old during single steps: from the plain store, before the launch that would overwrite them
                s._pages(i, E); s._table([(i, q["P"], q["E"], 0, 0, E, q["base"], 0)])
                for f in range(8): s._pages_kernel("seal", f, k, k, (E - q["E"]) // B)
                q["E"] = E
            q["E2"] = max(E, (q["P"] + n - W) // B * B) if n > 16 else E; s._pages(i, q["E2"]); table += [(i, q["P"], E, x * width if rows is None else rows[x], n, q["E2"], q["base"], q["P"] if s.exact else q["low"])]
        s._table(table)
    def end(s, items):
        for i, n in items: q = s.seq[i]; q["P"] += n; q["E"] = q["E2"]; q["high"] = max(q["high"], q["P"])
    def back(s, i):
        """the shortest length this sequence can return to without a saved point"""
        h = s.seq[i]["high"]; return 0 if h <= RING else h - RING + 1023
    def truncate(s, i, n):
        """forget everything after n tokens"""
        q = s.seq[i]; assert s.back(i) <= n <= q["P"], f"sequence of {q['P']} tokens cannot go back to {n}, only to {s.back(i)}"; E = max(B, n // B * B)
        if E < q["E"]:
            if n > E and E < q["high"] - HOT: s._table([(i, n, E, 0, 0, E + B, 0, 0)]); [s._pages_kernel("unseal", f, s.cnt, s.cnt, 1) for f in range(8)]      # the block that is only partly kept goes back to the plain store
            s._drop(q, E)
        if n < q["high"] - 16: q["base"] = q["E"]
        q["low"] = max(q["low"], min(n, q["P"] - 2 * NEAR)); q["P"] = n
    def _copy(s, a, b): [t[:, b].copy_(t[:, a]) for t in (s.ring, s.scale, s.hot, s.near)]
    def fork(s, i, n=None):
        """a new sequence with the first n tokens of sequence i: shares the pages, copies the ring part"""
        q = s.seq[i]; t = s.new(); s.seq[t] = dict(q, pages=list(q["pages"])); s.refs[q["pages"]] += 1; s.pt[t].copy_(s.pt[i]); s._copy(i, t); s.truncate(t, q["P"] if n is None else n); return t
    def parts(s, i, high):
        """the stores of sequence i that belong to it alone, as views; of a sequence that never was longer than `high` tokens only the used rows. near: always whole, since the counter `low`, which hold() copies, says what in it is valid"""
        return [t[l, i, :, :, :min(max(1, high), t.shape[4])] for t in (s.ring, s.scale) for l in range(len(t))] + [s.hot[f, i] for f in range(8)] + [t[i] for t in s.near]
    def hold(s, i): q = s.seq[i]; s.refs[q["pages"]] += 1; return dict(q, pages=list(q["pages"]))          # what parts() does not contain: the counters, and the sealed pages, which stay on the card until drop()
    def take(s, r): i = s.new(); q = s.seq[i]; q.update(r, pages=list(r["pages"])); s.refs[q["pages"]] += 1; s._point(i, 0); return i
    def save(s, i, pages=True):
        """a point to return to: the ring part in CPU memory; the pages too (pages=True, the blob is then self-contained), or they stay on the GPU, held by this blob until drop(blob)"""
        q = s.seq[i]; r = dict(P=q["P"], E=q["E"], base=q["base"], high=q["high"], low=q["low"], near=s.near[:, i].cpu(), ring=s.ring[:, i].cpu(), scale=s.scale[:, i].cpu(), hot=s.hot[:, i].cpu(), pages=list(q["pages"]))
        if pages: r["data"] = torch.stack([s._page(p).cpu() for p in q["pages"]]) if q["pages"] else None; del r["pages"]
        else: s.refs[q["pages"]] += 1
        return r
    def _page(s, p): return s.pool[p // 16][p % 16]
    def load(s, r):
        i = s.new(); q = s.seq[i]; [t[:, i].copy_(r[k]) for k, t in (("ring", s.ring), ("scale", s.scale), ("hot", s.hot), ("near", s.near))]
        if "pages" in r: q["pages"] = list(r["pages"]); s.refs[q["pages"]] += 1; s._point(i, 0)
        else: s._pages(i, r["E"]); [s._page(p).copy_(d) for p, d in zip(q["pages"], r["data"] if r["data"] is not None else [])]
        q.update(P=r["P"], E=r["E"], base=r["base"], high=r["high"], low=r["low"]); return i
    def drop(s, r): s._drop(dict(pages=r.pop("pages"), E=r["E"]), B)
    def vram(s): return sum(t.numel() * t.element_size() for t in (s.ring, s.scale, s.hot, s.near, s.bank, s.runs, s.pt, s.part, s.cnt, *s.pool, *s.books.values(), *s.stage.values()) if t is not None)
