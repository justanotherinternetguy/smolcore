"""test_model.py : the whole engine (engine/model.py) against engine/ref.py and against itself. Needs results/ncore_golden (tests/golden.py; kv16.pt in it: tests/test_ref.py floor).
The engine keeps K and V in fp16. The loop amplifies that rounding (some experts flip): ref.py itself moves by KL 1e-5 to 1e-3 when only its K and V are rounded so. Therefore the yardstick is ref.py WITH fp16 K and V, called "same 16-bit history"; the distance to ref.py in pure fp32 gets its own line, GATE, with its own verdict (decided by the lead, 26 Dec 2026).
  python -m cuda_engine.tests.test_model            # exactness: all checks below, last line MODEL-TEST-OK
  python -m cuda_engine.tests.test_model parts [n=4] [moe|kv|moe,kv|golden ...]   # which part is wrong, layer by layer, with steps of n tokens
  python -m cuda_engine.tests.test_model why        # where the distance to ref.py comes from: arithmetic, flipped experts, history in 16 bits
  python -m cuda_engine.tests.test_model stress     # all widths and chat counts at the start, over the ends of the rings and on the last places of a full context of 32,768
  python -m cuda_engine.tests.test_model memory     # GPU memory with 32,768 tokens of context and one chat, as the reference is run
  python -m cuda_engine.tests.test_model speed [hot=.15] [context=32000]      # tokens a second and milliseconds by part, on this card, alone
On the GPU: MEM=9G ./nrun.sh "bash gpu.sh 240 'python -m cuda_engine.tests.test_model'" """
import sys, time, torch
from cuda_engine import nv
from cuda_engine.engine import loader as L, model, ref
from cuda_engine.tests import golden
OK = True
def kl(a, b): p, q = torch.log_softmax(b.float(), -1), torch.log_softmax(a.float(), -1); return (p.exp() * (p - q)).sum(-1)
def say(name, ok, text): global OK; OK &= bool(ok); print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)
def close(name, a, b, limit=1e-4):
    k = kl(a, b.cuda()); a, b = torch.atleast_2d(a), torch.atleast_2d(b.cuda()); say(name, float(k.mean()) < limit and torch.isfinite(k).all(), f"KL mean {float(k.mean()):.2e} largest {float(k.max()):.2e} | same best token {int((a.argmax(-1) == b.argmax(-1)).sum())} of {len(a)} | limit {limit:.0e}")
def feed(e, s, ids, w): return torch.cat([e.step([(s, ids[i:i + w])]) for i in range(0, len(ids), w)])
def yard(p, name="logits"): return torch.load(golden.OUT / f"p{p}/kv16.pt", weights_only=True)[name]
FP32 = []
def ref_check(name, y, p, rows=slice(None)): close(name + " with the same 16-bit history", y, yard(p)[rows]); FP32.append(kl(y, golden.load(48, "logits", p)[rows].cuda()).flatten())
def fp32_gate(limit=1e-4):
    """the plan's gate: distance to ref.py in pure fp32. Its own verdict, not part of MODEL-TEST-OK"""
    k = torch.cat(FP32); print(f"GATE distance to ref.py in pure fp32: KL mean {float(k.mean()):.2e} largest {float(k.max()):.2e} over {len(k)} tokens | limit {limit:.0e} | {'met' if float(k.mean()) < limit else 'NOT MET'}")
def exact():
    t0 = time.time(); e = model.load_engine(ctx=4096, chats=4); print("loaded in", round(time.time() - t0, 1), "s |", e.stats()["memory"], "| warm", warm := e.warm(), flush=True); T = [golden.tokens(p).tolist() for p in range(4)]
    for p in range(3): s = e.new(); y = e.prefill(s, T[p]); ref_check(f"prompt {p} read at once, last token, against ref.py", y, p, -1); e.truncate(s, 0); ref_check(f"prompt {p} in steps of 16, every token, against ref.py", feed(e, s, T[p], 16), p); e.free(s)
    s = e.new(); y, h = e.prefill(s, T[3], hidden=True); ref_check("1,500 tokens read in pieces, last token, against ref.py", y, 3, -1); g = yard(3, "taps").cuda(); r = (h[-32:] - g).norm(dim=(0, 2)) / g.norm(dim=(0, 2)); say("hidden taps of the last 32 tokens", float(r.max()) < 1e-2 and float(((h[-32:, 3] - g[:, 3]).norm(dim=1) / g[:, 3].norm(dim=1)).max()) < 5e-2, "relative errors " + " ".join(f"{float(x):.1e}" for x in r) + f" (layers 17, 29, 41, final); worst single row of the final state {float(((h[-32:, 3] - g[:, 3]).norm(dim=1) / g[:, 3].norm(dim=1)).max()):.1e}")
    base = T[0]; a = e.new(); one = feed(e, a, base, 1); ref_check("one token at a time against ref.py", one, 0)
    for w in (2, 4, 8): b = e.new(); close(f"steps of {w} against steps of 1", feed(e, b, base, w), one); e.free(b)
    f = e.fork(a, 34); e.step([(a, [11, 12, 13, 14, 15, 16, 17, 18, 19, 20])]); e.truncate(a, 40); e.truncate(a, 34); close("10 wrong guesses taken back, then the right tokens", feed(e, a, base[34:], 1), one[34:]); close("a fork that shares 34 tokens", feed(e, f, base[34:], 2), one[34:]); e.free(f)
    e.truncate(s, 1490); close("back 10 tokens after 1,500 and read again", e.step([(s, T[3][1490:])]), e_last(e, s, T[3])); q = [e.new() for _ in range(2)]; e.truncate(a, 0); e.prefill(a, T[1][:30]); [e.prefill(x, T[2][:n]) for x, n in zip(q, (30, 41))]
    y = e.step([(a, T[1][30:33]), (q[0], T[2][30:31]), (q[1], T[2][41:43])]); g1, g2 = yard(1), yard(2); close("three chats with 3, 1 and 2 tokens in one step, against ref.py", y, torch.cat([g1[30:33], g2[30:31], g2[41:43]])); [e.free(x) for x in q]
    say("warm() recorded every graph that was needed", len(e.G) == warm["graphs"], f"{len(e.G)} graphs"); e.truncate(a, 0); n = 200; first = int(e.prefill(a, T[2]).argmax()); out = [first] + e.generate(a, first, n - 1); text = T[2] + out; r = ref.Ref(L.Raw(device="cuda")); y = r.run(text[:-1], last=n); best = y.argmax(-1).tolist(); bad = [i for i in range(n) if best[i] != out[i]]; m = y.topk(2).values; say(f"greedy text of {n} tokens is ref.py's own", not bad, f"{n - len(bad)} of {n} places equal" + "".join(f" | place {i}: gap between the two best logits {float(m[i, 0] - m[i, 1]):.4f}" for i in bad[:5])); return OK
def parts(swap="", p=0, n=16):
    """finds the part that is wrong: runs the first n tokens of a golden prompt launch by launch and compares every buffer with the stored values. swap: "moe", "kv" or "moe,kv" = use ref.py in place of that part; "golden" = give every part the stored input instead of what the parts before it produced"""
    swap = swap.split(","); e = model.load_engine(ctx=1024, chats=1, piece=16, no_moe="moe" in swap); d, kv = e.dense, e.kv; g = nv.Direct(); R = ref.Ref(L.Raw(device="cuda")) if "moe" in swap else None; bank = kv.bank.transpose(1, 2); i = kv.new(); ids = golden.tokens(p)[:n]; m = next(w for w in e.widths if w >= n)
    model.put(e.ctl, torch.tensor([0, n, 0, 0, 0, i, 0, 0], dtype=torch.int32).numpy()); d.ids[:n].copy_(ids); kv.begin([(i, n)], width=m); G = lambda j, k: golden.load(j, k, p)[:n].cuda(); worst = {}
    def see(j, name, x, y): x = x[:n].flatten(1).float(); y = y.flatten(1).float(); r = float((x - y).norm() / y.norm()); a = worst.setdefault(name, [0., None, None]); a[0] = max(a[0], r); a[1] = j if a[1] is None and not r < 1e-2 else a[1]; x.isfinite().all() or a.__setitem__(2, j)
    d.add_embed(g, m); see(0, "embed", d.E, G(0, "h_in"))
    for j in range(48):
        if "golden" in swap:
            d.blocks_from({(a, b): golden.load(a, b, p) for a, b in [(0, "h_in"), (6, "h_in"), (12, "h_in"), (24, "h_in"), (36, "h_in"), (42, "h_in"), (17, "h_out"), (29, "h_out"), (j, "h_in")]}, j, 0, n) if hasattr(d, "blocks_from") else None
            if j: d.moe[:n] = G(j - 1, "moe"); l = ref.layer(j - 1); d.R[:n] = G(j - 1, "att_conv") + (0 if l % 6 == 0 else G(j - 1, "h_in"))
        d.add_in(g, j, m); [see(j, k, getattr(d, k), G(j, k)) for k in ("q", "k", "v", "rel", "sink")]
        if "golden" in swap: [getattr(d, k)[:n].copy_(G(j, k)) for k in ("q", "k", "v", "rel", "sink")]
        if "kv" in swap: d.att[:n] = ref.attend(d.q[:n], d.k[:n], d.v[:n], d.rel[:n], d.sink[:n], bank[ref.layer(j)], torch.arange(n, device="cuda"), not ref.full(j)).view(n, 24, 128)
        else: kv.add_attend(g, j, d.q, d.k, d.v, d.rel, d.sink, d.att, m)
        see(j, "att", d.att, G(j, "att_raw")); d.att[:n] = G(j, "att_raw").view(n, 24, 128) if "golden" in swap else d.att[:n]; d.add_mid(g, j, m); see(j, "x (input of experts)", d.x, G(j, "moe_in")); d.x[:n] = G(j, "moe_in") if "golden" in swap else d.x[:n]
        if "moe" in swap: d.moe[:n] = R.moe(ref.layer(j), d.x[:n])
        else: e.moe.add(g, j, d.x, d.moe, m); same = (e.moe.ids[j, :n].long().sort(-1).values == G(j, "moe_ids").sort(-1).values).float().mean(); a = worst.setdefault("experts not the same (share)", [0., None, None]); a[0] = max(a[0], 1 - float(same)); a[1] = j if a[1] is None and same < 1 else a[1]
        see(j, "moe", d.moe, G(j, "moe"))
    if "golden" in swap: d.moe[:n] = G(47, "moe"); d.R[:n] = G(47, "att_conv") + G(47, "h_in")
    d.add_head(g, m); see(48, "final", d.final, G(48, "final")); see(48, "logits", d.head.logits, G(48, "logits")); [print(f"  {k:30s} largest relative error {a:.2e}" + (f" | first layer over the limit {b}" if b is not None else "") + (f" | not finite from layer {c}" if c is not None else "")) for k, (a, b, c) in worst.items()]
def why():
    """prompts 0, 1, 2 in steps of 16 through the engine's own launches, against ref.py in pure fp32; one thing swapped at a time: the experts forced to ref.py's choice, K and V in fp32 / fp16 / bf16 (plain PyTorch attention), the engine's own attention"""
    e = model.load_engine(ctx=1024, chats=1, piece=16); add, attend, bank, H, now = e.moe.add, e.kv.add_attend, [e.raw.side(f"layers.{l}.self_attn.relative_position_bias.proj").cuda() for l in range(24)], {}, {}
    def pick(g, j, sel, sig, ids, w, m): t = golden.load(j, "moe_ids", now["p"])[now["a"]:now["a"] + now["n"]].cuda().long(); x = sig[:len(t)].gather(1, t); ids[:len(t)] = t.int(); w[:len(t)] = 8 * x / x.sum(1, keepdim=True)
    def plain(cast):
        def f(g, j, q, k, v, rel, sink, out, m, chats=1):
            n = now["n"]; new = [cast(x[:n], j).float() for x in (k, v)]; H[j] = [torch.cat(z) for z in zip(H[j], new)] if now["a"] else new; out[:n] = ref.attend(q[:n], *H[j], rel[:n], sink[:n], bank[ref.layer(j)], torch.arange(now["a"], now["a"] + n, device="cuda"), not ref.full(j)).view(n, 24, 128)
        return f
    def int16(x, j): a = x.abs().amax(-1, keepdim=True) / 32767; return (x / a).round() * a                                             # 16 whole bits with one size per token and head
    e.graph = lambda m, c, head, budget: type("X", (), dict(launch=lambda s: e.chain(nv.Direct(), m)))()
    for name, force, att in (("arithmetic only (experts forced, K V fp32)", 1, plain(lambda x, j: x.clone())), ("plus flips (own experts, K V fp32)", 0, plain(lambda x, j: x.clone())), ("plus fp16 history (the engine as it is)", 0, attend), ("  the same with plain fp16 attention", 0, plain(lambda x, j: x.half())), ("  fp16 only in the 8 full layers", 0, plain(lambda x, j: x.half() if ref.full(j) else x.clone())), ("  fp16 only in the 40 sliding layers", 0, plain(lambda x, j: x.clone() if ref.full(j) else x.half())), ("  int16 with a size per token and head", 0, plain(int16)), ("  fp16 history, experts forced", 1, attend), ("  bf16 history instead, own experts", 0, plain(lambda x, j: x.bfloat16())), ("  bf16 history, experts forced", 1, plain(lambda x, j: x.bfloat16()))):
        e.kv.add_attend = att; e.moe.add = (lambda g, j, x, o, m, pick=None: add(g, j, x, o, m, pick=now["f"])); now["f"] = pick if force else None; out = []; flips = []
        for p in range(3):
            ids = golden.tokens(p).tolist(); s = e.new(); y = []
            for a in range(0, len(ids), 16): now.update(p=p, a=a, n=len(ids[a:a + 16])); y.append(e.step([(s, ids[a:a + 16])])); flips += [float((e.moe.ids[j, :now["n"]].long().sort(-1).values != golden.load(j, "moe_ids", p)[a:a + 16].cuda().long().sort(-1).values).float().mean()) for j in range(48)]
            e.free(s); out.append(kl(torch.cat(y), golden.load(48, "logits", p).cuda()))
        a = torch.cat(out); print(f"{name:46s} KL mean {float(a.mean()):.2e} largest {float(a.max()):.2e} | by prompt " + " ".join(f"{float(x.mean()):.1e}" for x in out) + f" | experts changed {sum(flips) / len(flips):.2%}", flush=True)
def stress(ctx=32768, chats=4):
    """looks for accesses out of bounds: every width and chat count at the start, across the end of the 1,024-token rings and on the last places of a full context. A wrong address stops the run; numbers must stay finite and repeat"""
    e = model.load_engine(ctx=ctx, chats=chats); e.warm(); ids = (golden.tokens(3).tolist() * (ctx // 1500 + 1))[:ctx]; full = e.new(); n = 0
    def widths(at, label):
        """from a chat with `at` tokens: the next 16 tokens (fewer near the end) in steps of every width, alone and with forks beside it, taken back each time"""
        want = None; room = min(16, ctx - at)
        for w in e.widths:
            y = torch.cat([e.step([(full, ids[at + i:at + min(i + w, room)])]) for i in range(0, room, w)]); e.truncate(full, at); say(f"{label}, steps of {w}", bool(y.isfinite().all()), f"largest KL to steps of 1 {float(kl(y, want).max()) if want is not None else 0:.1e}"); want = y if want is None else want
        f = [e.fork(full, at) for _ in range(chats - 1)]
        for k in (1, 2, 4):
            if k <= room: y = e.step([(h, ids[at:at + k]) for h in (full, *f)]); say(f"{label}, {chats} chats with {k} tokens each", torch.equal(y[:k], y[-k:]) and bool(y.isfinite().all()), "chats equal"); [e.truncate(h, at) for h in (full, *f)]
        [e.free(h) for h in f]
    for stop in (1, 5, 63, 317, 1017, 1040, 2101, ctx - 16, ctx - 1):
        while n < stop: k = min(2048, stop - n); e.prefill(full, ids[n:n + k]); n += k
        widths(n, f"at {n}")
    nv.sync(); print("GPU memory of PyTorch, peak", torch.cuda.max_memory_allocated() >> 20, "MiB"); return OK
def e_last(e, s, ids):
    """logits of the last 10 tokens of a text read in one go up to there"""
    t = e.new(); e.prefill(t, ids[:1490]); y = feed(e, t, ids[1490:], 1); e.free(t); return y
def used(): f, a = torch.cuda.mem_get_info(); return round((a - f) / 2 ** 20)
def memory(ctx=32768):
    """MiB used on the card (as nvidia-smi counts) before, after loading, with the graphs and with a full context"""
    torch.cuda.init(); a = used(); e = model.load_engine(ctx=ctx, chats=1); b = used(); s = e.new(); ids = (golden.tokens(3).tolist() * 24)[:ctx - 200]; [e.graph(m) for m in e.widths]; c = used(); t = time.perf_counter()
    for i in range(0, len(ids), 2048): e.prefill(s, ids[i:i + 2048])
    nv.sync(); t = time.perf_counter() - t; y = e.generate(s, 100, 128); u = time.perf_counter(); e.generate(s, y[-1], 32); u = time.perf_counter() - u
    print(f"memory on the card, MiB: before {a}, loaded {b}, graphs of all widths {c}, {len(ids)} tokens read {used()} | by part {({k: round(v / 2 ** 20) for k, v in e.stats()['memory'].items()})} | peak of PyTorch {torch.cuda.max_memory_allocated() >> 20} | reading {len(ids) / t:.0f} tokens a second, writing at the end {32 / u:.1f}")
def speed(hot=0., context=64):
    e = model.load_engine(ctx=max(4096, context + 64), chats=1, hot_experts=hot); s = e.new(); ids = golden.tokens(3).tolist(); e.prefill(s, ids[:512]); nv.sync(); print("memory", e.stats()["memory"], "all", round(torch.cuda.memory_allocated() / 1e6), "MB allocated,", round((torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 1e6), "MB used on the card")
    e.truncate(s, 0); nv.sync(); t = time.perf_counter(); e.prefill(s, ids); nv.sync(); t = time.perf_counter() - t; print(f"reading {len(ids)} tokens: {len(ids) / t:.0f} tokens a second")
    e.truncate(s, 0); e.prefill(s, ids[:200]); e.generate(s, 100, 16)
    for _ in range(3): t = time.perf_counter(); e.generate(s, 100, 128); t = time.perf_counter() - t; print(f"writing, one chat, greedy: {128 / t:.1f} tokens a second")
    e.free(s)
    for m in e.widths: print(f"step of {m} tokens, {context} tokens of history, ms:", e.timings(m, context=context), flush=True)
if __name__ == "__main__":
    if sys.argv[1:2] == ["speed"]: speed(**{k: type_(v) for k, v in (x.split("=") for x in sys.argv[2:]) for type_ in [float if k == "hot" else int]}); print("MODEL-SPEED-DONE")
    elif sys.argv[1:] == ["memory"]: memory(); print("MODEL-MEMORY-DONE")
    elif sys.argv[1:] == ["stress"]: ok = stress(); print("MODEL-STRESS-OK" if ok else "MODEL-STRESS-FAILED"); sys.exit(not ok)
    elif sys.argv[1:] == ["why"]: why(); print("MODEL-WHY-DONE")
    elif sys.argv[1:2] == ["parts"]: n = [int(x[2:]) for x in sys.argv[2:] if x[:2] == "n="] or [16]; [(print(f"parts, {k} tokens, swapped:", x or "nothing", flush=True), parts(x, n=k)) for k in n for x in ([x for x in sys.argv[2:] if x[:2] != "n="] or ["golden", ""])]; print("MODEL-PARTS-DONE")
    else: ok = exact(); fp32_gate(); print("MODEL-TEST-OK" if ok else "MODEL-TEST-FAILED"); sys.exit(not ok)
