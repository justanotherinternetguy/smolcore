"""test_release.py : points 1 and 3 of docs/RELEASE_RULE.md (point 2 is tests/test_widths.py). Texts: practice answers of results/ncore_spec_texts.pt, part "tune", never exams: 8 kinds x 4 texts a block, 512 tokens each
(consecutive answers joined until 512 are there); compared are the 256 predictions after tokens 255..510.
  python -m cuda_engine.tests.test_release yard [BLOCK]           # once per block: ref.py in fp32, all texts layer by layer -> results/ncore_release/yard_BLOCK.pt (final states)
  python -m cuda_engine.tests.test_release side steps|pieces [input|parts|experts] [FIRST LAST]   # once: ref.py's side of point 1 (final states, chosen experts, distance of the 8th and 9th); with a word: ref.py disturbed by
      one rounding step (6e-8) at its input, by one in every attention and expert output, or by 4e-5 in every expert output, random draws FIRST..LAST, and how far its logits move from that
  python -m cuda_engine.tests.test_release arith steps1|steps8|steps16|pieces|chats   # point 1: the engine with its history in fp32 (attention in plain PyTorch) against ref.py. First with ref.py's choice of experts forced (the
      condition), then with its own choice (old point 1: printed, with the first ties; a first tie wider than 1e-5 blocks); last line ARITH-OK or ARITH-FAILED
  python -m cuda_engine.tests.test_release many TAG [BLOCK] [first|second] [sliding32] [nudge1|nudge2|nudge3]  # point 3: the engine as it is -> results/ncore_release/TAG_BLOCK.pt (halves: TAG_BLOCKa.pt, TAG_BLOCKb.pt); sliding32: history of the 40 sliding layers in fp32;
      nudgeN: control, random draw N, the 2,304 factors of the embedding moved by one rounding step
  python -m cuda_engine.tests.test_release table TAG...                  # every set on its own: mean KL and changed first choices with 95 % intervals over the texts
  python -m cuda_engine.tests.test_release compare NEW OLD        # the OLD point 3, one run each: paired bootstrap over texts, needs no GPU; last line NOT-WORSE, WORSE or UNCLEAR
  python -m cuda_engine.tests.test_release chats NEW OLD          # point 3, needs no GPU: runs NEW, NEW_n1, NEW_n2, NEW_n3 (made by many TAG_nN ... nudgeN) against the same of OLD; or lists of runs: A,B C,D; last line as above
Each use of the card stays under 120 s."""
import math, sys, time, torch
from cuda_engine import nv
from cuda_engine.engine import loader as L, model, ref
OUT = L.SIDE.parent / "ncore_release"; KINDS = "general reasoning hardmath code hardcode languages instructions tools".split(); N, FROM = 512, 256
def texts(block=0, n=N, each=4):
    T = torch.load(L.SIDE.parent / "ncore_spec_texts.pt", weights_only=True)["tune"]; out = []
    for k in KINDS:
        docs = iter(d for d, _ in T[k]); made = []
        while len(made) < (block + 1) * each:
            x = []
            while len(x) < n: x += next(docs)
            made.append(x[:n])
        out += [(k, x) for x in made[block * each:]]
    return out
@torch.no_grad()
def states(raw, docs, seen=None, disturb=None, seeds=None):
    """final states of several texts by ref.py, one layer of decoded weights in memory at a time -> [tensor [n, 2304]]. seen: list that receives per text ids int16 [48, n, 8] and gap fp32 [48, n] (score of the 8th expert minus the 9th).
    disturb: input | parts | experts, see above; seeds: the random draw for each text (texts of one draw share a generator)"""
    R = [ref.Ref(raw) for _ in docs]; keep = {}; seeds = seeds or [1] * len(docs); gen = {x: torch.Generator(device=raw.dev).manual_seed(x) for x in seeds}; I = [[] for _ in docs]; A = [[] for _ in docs]
    def tap_of(t):
        G = gen[seeds[t]]
        def tap(j, name, x):
            if name == "moe_in" and seen is not None: q = (torch.sigmoid(x @ R[0].side(f"layers.{ref.layer(j)}.mlp.gate.weight").T) + raw.bias[ref.layer(j)]).topk(9, -1).values; A[t].append((q[:, 7] - q[:, 8]).cpu())
            if name == "moe_ids" and seen is not None: I[t].append(x.short().cpu())
            if disturb == "parts" and name in ("att", "moe"): x.mul_(1 + 6e-8 * torch.randn(x.shape, generator=G, device=x.device).sign())
            if disturb == "experts" and name == "moe": x.add_(4e-5 * x.square().mean(-1, keepdim=True).sqrt() * torch.randn(x.shape, generator=G, device=x.device))
        return tap
    for r in R: r.keep = keep; r.room = 1e18
    mq = R[0].side("message_input.query").view(12, 4, ref.D); pos = [torch.arange(len(d), device=raw.dev) for d in docs]; h = [ref.rms(raw.vocab_rows("embed", d)) * R[0].side("embed_tokens.embed_norm.weight") for d in docs]; b = [x.new_zeros(len(x), 0, ref.D) for x in h]; start = before = None
    if disturb == "input": h = [x * (1 + 6e-8 * torch.randn(x.shape, generator=G, device=x.device).sign()) for x, G in zip(h, (gen[x] for x in seeds))]
    for j in range(48):
        [keep.pop(k) for k in list(keep) if isinstance(k, tuple)]
        if j == 6: start = list(zip(h, b))
        if j in (18, 30): before = [(y[:, 2:], x) for x, y in zip(h, b)]; h, b = map(list, zip(*start))
        for t, r in enumerate(R): h[t], b[t] = r.block(j, h[t], b[t], ref.residual(mq[ref.layer(j) - 6], *before[t]) if 18 <= j < 42 else None, pos[t], tap_of(t)); r.kv[j] = None; r.hist[j] = {}
    if seen is not None: seen += [(torch.stack(i), torch.stack(a)) for i, a in zip(I, A)]
    r = R[0]; return [ref.rms(ref.residual(r.side("final_input.query"), y, x)) * r.side("norm.weight") for x, y in zip(h, b)]
class Yard:
    """logits of ref.py from stored final states"""
    def __init__(s, raw): s.W = torch.cat([raw.vocab_rows("head", range(a, min(a + 16384, L.V))) for a in range(0, L.V, 16384)])
    def __call__(s, h): return ref.softcap(h.cuda() @ s.W.T, 30.)
def kl(a, b): p, q = torch.log_softmax(b.float(), -1), torch.log_softmax(a.float(), -1); return (p.exp() * (p - q)).sum(-1)
def fp32_history(e, sliding_only=False):
    """replaces the engine's attention by ref.attend; K and V kept in fp32 (sliding_only: in fp16 in the 8 full layers), per chat and layer. Launches go out one by one instead of as a graph"""
    H, now = {}, {}; bank = [e.raw.side(f"layers.{l}.self_attn.relative_position_bias.proj").cuda() for l in range(24)]; run = e._run
    def attend(g, j, q, k, v, rel, sink, out, m, chats=1):
        for slot, row, at, n in now["rows"]:
            r = slice(row, row + n); new = [(x[r].half().float() if sliding_only and ref.full(j) else x[r].clone()) for x in (k, v)]; h = H[slot, j] = [torch.cat([y[:at], x]) for x, y in zip(new, H[slot, j])] if at else new
            out[r] = ref.attend(q[r], *h, rel[r], sink[r], bank[ref.layer(j)], torch.arange(at, at + n, device="cuda"), not ref.full(j)).view(n, 24, 128)
    def _run(items, m, width, **k): now["rows"] = [(sl, i * width, e.kv.length(sl), len(t)) for i, (sl, t) in enumerate(items)]; run(items, m, width, **k)
    e.kv.add_attend, e._run = attend, _run; e.graph = lambda m, c=1, head=True, budget=False: type("X", (), dict(launch=lambda s: e.chain(nv.Direct(), m, c, head, budget)))()
@torch.no_grad()
def yard(block):
    raw = L.Raw(device="cuda"); T = texts(block); t = time.time(); h = states(raw, [x for _, x in T]); OUT.mkdir(exist_ok=True); torch.save(dict(kind=[k for k, _ in T], ids=torch.tensor([x for _, x in T]), h=torch.stack([x[FROM - 1:N - 1] for x in h]).cpu()), OUT / f"yard_{block}.pt"); print(f"{len(T)} texts in {time.time() - t:.0f} s, peak {torch.cuda.max_memory_allocated() >> 20} MiB")
    from cuda_engine.tests import golden
    ids = golden.tokens(2).tolist(); a = states(raw, [ids])[0]; g = golden.load(48, "final", 2).cuda(); print(f"check: golden prompt 2 by this loop, relative error of the final state {float((a - g).norm() / g.norm()):.1e}")
def arith_docs(kind): return [x for _, x in (texts(0, 2112, 1)[0:8:4] if kind == "pieces" else texts(0)[0:32:8])]
@torch.no_grad()
def side(kind, disturb=None, first=1, last=1):
    raw = L.Raw(device="cuda"); D = arith_docs(kind); n = len(D); draws = range(int(first), int(last) + 1); seen = []; h = states(raw, D * len(draws), seen, disturb, [x for x in draws for _ in D]); f = OUT / f"side_{kind}.pt"; OUT.mkdir(exist_ok=True)
    if not disturb: torch.save([dict(ids=d, h=x.cpu(), experts=i, gap=a) for d, x, (i, a) in zip(D, h, seen)], f); return print("stored", f.name, "| share of choices whose 8th and 9th expert are closer than 1e-7, 1e-6, 1e-5, 1e-4:", [f"{float((torch.cat([a.flatten() for _, a in seen]) < x).float().mean()):.1e}" for x in (1e-7, 1e-6, 1e-5, 1e-4)])
    torch.cuda.empty_cache(); Z = torch.load(f, weights_only=True); Y = Yard(raw); at = slice(FROM, FROM + 64) if kind == "steps" else slice(2047, 2112); M = []
    for x, draw in enumerate(draws):
        i = slice(x * n, x * n + n); K = torch.cat([kl(Y(y[at]), Y(z["h"][at])) for y, z in zip(h[i], Z)]); F = torch.cat([(e.sort(-1).values != z["experts"].sort(-1).values).any(-1).flatten() for (e, _), z in zip(seen[i], Z)]); M.append((float(K.mean()), float(K.max())))
        print(f"ref.py disturbed ({disturb}, draw {draw}) against ref.py, the places of point 1 ({kind}): KL mean {float(K.mean()):.1e} largest {float(K.max()):.1e}, {int((K > 1e-4).sum())} of {len(K)} places over 1e-4 | expert choices changed {int(F.sum())} of {len(F)}")
    print(f"{disturb}, {kind}: {len(M)} draws, mean over limit 1e-6 in {sum(a >= 1e-6 for a, _ in M)}, largest over limit 1e-4 in {sum(b >= 1e-4 for _, b in M)}, average of the means {sum(a for a, _ in M) / len(M):.1e}, their range {min(M)[0]:.1e} to {max(M)[0]:.1e}")
@torch.no_grad()
def arith(what):
    """point 1. steps: 4 texts, 64 places after 256 tokens, 1, 8 or 16 tokens a step; pieces: 2 texts of 2,112 tokens, 65 places after pieces of 512 or 2,048; chats: 3 texts at once with 3, 1 and 2 tokens a step"""
    raw = L.Raw(device="cuda"); OK, wide, forced = True, [], True; Z = torch.load(OUT / f"side_{'pieces' if what == 'pieces' else 'steps'}.pt", weights_only=True); D, h = [z["ids"] for z in Z], [z["h"] for z in Z]; Y = Yard(raw); lim = 1e-6, 1e-4
    e = model.load_engine(ctx=4096, chats=4, piece=2048 if what == "pieces" else 16); fp32_history(e); doc, now, mine, run, add = {}, {}, {}, e._run, e.moe.add
    def _run(items, m, width, **k):
        now["rows"] = [(doc[sl], i * width, e.kv.length(sl), len(t)) for i, (sl, t) in enumerate(items)]; run(items, m, width, **k)
        for t, row, at, n in now["rows"]: mine[t, at] = e.moe.ids[:, row:row + n].short().cpu()
    def pick(g, j, sel, sig, ids, w, m):
        for t, row, at, n in now["rows"]: r = slice(row, row + n); i = Z[t]["experts"][j, at:at + n].cuda().long(); x = sig[r].gather(1, i); ids[r] = i.int(); w[r] = 8 * x / x.sum(1, keepdim=True)
    e._run = _run; e.moe.add = lambda g, j, x, o, m, pick_=None, **k: add(g, j, x, o, m, pick=pick if forced else None)
    def open_(t): s = e.new(); doc[e._slot(s)] = t; return s
    def say(name, K):
        nonlocal OK, wide; k = torch.cat(list(K.values())).cpu(); ok = float(k.mean()) < lim[0] and float(k.max()) < lim[1]; OK &= ok or not forced; print(f"{'ok  ' if ok else 'FAIL' if forced else 'over'} {name}{', experts FORCED' if forced else ', own choice (old point 1, no limit now)'}: KL to ref.py in fp32 mean {float(k.mean()):.1e} largest {float(k.max()):.1e}, {int((k > 1e-4).sum())} of {len(k)} places over 1e-4 | limits {lim[0]:.0e}, {lim[1]:.0e}", flush=True)
        for t, z in enumerate(Z):
            P = sorted((at, x) for (u, at), x in mine.items() if u == t)
            if not P: continue
            x = torch.cat([x for _, x in P], 1); n = x.shape[1]; f = (x.sort(-1).values != z["experts"][:, :n].sort(-1).values).any(-1); G = z["gap"][:, :n]; first = f & (f.int().cumsum(0).cumsum(1) == 1)       # first: no other choice differs in this or an earlier layer at this or an earlier token
            if not forced: wide += [(name, t, int(j), int(p), float(G[j, p])) for j, p in first.nonzero() if G[j, p] > 1e-5]
            if forced and not f.any(): continue
            worst = torch.cat([K[u] for u in K if u == t]).cpu() if t in K else torch.zeros(1); print(f"      text {t}: {int(f.sum())} of {f.numel()} choices differ" + (f"; the first cause(s) (layer, token, distance of 8th and 9th): {[(int(j), int(p), float(f'{float(G[j, p]):.1e}')) for j, p in first.nonzero()[:4]]}; largest distance among all that differ {float(G[f].max()):.1e}" if f.any() else "") + f"; KL mean {float(worst.mean()):.1e} largest {float(worst.max()):.1e}", flush=True)
        mine.clear()
    def feed(s, ids, w): return torch.cat([e.step([(s, ids[a:a + w])]) for a in range(0, len(ids), w)])
    for forced in (True, False):
        if what[:5] == "steps":
            K, w = {}, int(what[5:])
            for t, d in enumerate(D): s = open_(t); feed(s, d[:FROM], 16); K[t] = kl(feed(s, d[FROM:FROM + 64], w), Y(h[t][FROM:FROM + 64])); e.free(s)
            say(f"steps of {w}", K)
        if what == "pieces":
            for m in (512, 2048):
                K = {}
                for t, d in enumerate(D):
                    s = open_(t)
                    for a in range(0, 2048, m): e._run([(e._slot(s), d[a:a + m])], m, m, head=True)
                    K[t] = kl(torch.cat([e.dense.head.logits[:1].clone(), feed(s, d[2048:], 16)]), Y(h[t][2047:])); e.free(s)
                say(f"pieces of {m}, their last token and 64 more", K)
        if what == "chats":
            S = [open_(t) for t in range(3)]; [feed(s, d[:FROM], 16) for s, d in zip(S, D)]; at = [FROM] * 3; K = {}; n = 3, 1, 2
            for _ in range(32):
                y = e.step([(s, d[a:a + k]) for s, d, a, k in zip(S, D, at, n)]).split(n)
                for t in range(3): x = kl(y[t], Y(h[t][at[t]:at[t] + n[t]])); K[t] = torch.cat([K[t], x]) if t in K else x; at[t] += n[t]
            say("3 chats with 3, 1 and 2 tokens in one step", K); [e.free(s) for s in S]
    print("first ties wider than 1e-5 (kind, text, layer, token, distance; they block until explained):", wide or "none"); return OK and not wide
def nudge_embedding(n): old = L.Raw.side; L.Raw.side = lambda s, name: (lambda x: x * (1 + 6e-8 * torch.randn(x.shape, generator=torch.Generator().manual_seed(n)).sign().to(x.device)) if name == "embed_tokens.embed_norm.weight" else x)(old(s, name))
@torch.no_grad()
def many(tag, block, sliding, half="", nudge=0):
    if nudge: nudge_embedding(nudge)
    raw = L.Raw(device="cuda"); Z = torch.load(OUT / f"yard_{block}.pt", weights_only=True); p = dict(a=slice(0, 16), b=slice(16, 32)).get(half, slice(None)); Z = dict(kind=Z["kind"][p], ids=Z["ids"][p], h=Z["h"][p]); Y = Yard(raw); e = model.load_engine(ctx=1024, chats=1); fp32_history(e, True) if sliding else e.warm(); w = 8 if sliding else 1; K, F = [], []; t = time.time()
    for d, h in zip(Z["ids"].tolist(), Z["h"]):
        s = e.new(); y = torch.cat([e.prefill(s, d[:FROM])[None]] + [e.step([(s, d[a:min(a + w, N - 1)])]) for a in range(FROM, N - 1, w)]); b = Y(h); K.append(kl(y, b).cpu()); F.append((y.argmax(-1) != b.argmax(-1)).cpu()); e.free(s)
    K, F = torch.stack(K), torch.stack(F); torch.save(dict(kind=Z["kind"], kl=K, flip=F), OUT / f"{tag}_{block}{half}.pt"); print(f"{tag}, block {block}{half}: {len(K)} texts x {K.shape[1]} places in {time.time() - t:.0f} s | KL to ref.py in fp32 mean {float(K.mean()):.2e}, median of the texts {float(K.mean(1).median()):.2e}, largest text {float(K.mean(1).max()):.2e} | first choice changed {float(F.float().mean()):.2%}")
def blocks(tag):
    """the complete blocks of 32 texts that exist for a run: {block: [files]} (one file, or halves a and b)"""
    F = {b: sorted(OUT.glob(f"{tag}_{b}.pt")) or sorted(OUT.glob(f"{tag}_{b}[ab].pt")) for b in range(4)}; return {b: f for b, f in F.items() if len(f) == (1 if f and f[0].stem[-1].isdigit() else 2)}
def get(tag, only=None):
    """-> KL per text, share of changed first choices per text; only: these blocks"""
    B = blocks(tag); B = [torch.load(f, weights_only=True) for b in sorted(B) if only is None or b in only for f in B[b]]; assert B, f"no run {tag}"; return torch.cat([x["kl"] for x in B]).double().mean(1), torch.cat([x["flip"] for x in B]).double().mean(1)
def common(tags): B = set.intersection(*(set(blocks(t)) for t in tags)); assert B, f"no block that all of {tags} have"; return sorted(B)
def table(tags, draws=10000):
    q = torch.tensor([.025, .975], dtype=torch.double)
    for tag in tags: k, f = get(tag); i = torch.randint(len(k), (draws, len(k)), generator=torch.Generator().manual_seed(0)); a, b = k[i].mean(1).quantile(q), f[i].mean(1).quantile(q); print(f"{tag}: {len(k)} texts, KL to ref.py {float(k.mean()):.2e} (95 %: {float(a[0]):.2e} to {float(a[1]):.2e}), median text {float(k.median()):.2e} | first choice changed {float(f.mean()):.2%} ({float(b[0]):.2%} to {float(b[1]):.2%})")
def compare(new, old, draws=10000):
    B = common([new, old]); (a, fa), (b, fb) = get(new, B), get(old, B); assert len(a) == len(b); i = torch.randint(len(a), (draws, len(a)), generator=torch.Generator().manual_seed(0)); q = torch.tensor([.025, .975], dtype=torch.double); r = (a[i].mean(1) / b[i].mean(1)).quantile(q); f = ((fa[i] - fb[i]).mean(1) * 100).quantile(q)
    print(f"{new} against {old}, blocks {B}, {len(a)} texts: mean KL {float(a.mean()):.2e} against {float(b.mean()):.2e}, ratio {float(a.mean() / b.mean()):.2f} (95 %: {float(r[0]):.2f} to {float(r[1]):.2f}, limit 1.25) | first choices changed {float(fa.mean()):.2%} against {float(fb.mean()):.2%}, difference {float((fa - fb).mean()) * 100:+.2f} points (95 %: {float(f[0]):+.2f} to {float(f[1]):+.2f}, limit +0.3)")
    return "NOT-WORSE" if r[1] <= 1.25 and f[1] <= .3 else "WORSE" if r[0] > 1.25 or f[0] > .3 else "UNCLEAR"
def runs(name): return name.split(",") if "," in name else [name, *(f"{name}_n{n}" for n in (1, 2, 3))]
def chats(new, old, draws=10000):
    """point 3 of the rule of 26 Dec 06:11 UTC. Per text the mean of log KL over the runs of an engine; what counts is exp(mean difference over the texts)"""
    B = common(runs(new) + runs(old)); V, R = ([get(x, B) for x in runs(name)] for name in (new, old)); (v, fv), (r, fr) = ((torch.stack([k for k, _ in E]), torch.stack([f for _, f in E])) for E in (V, R)); n = v.shape[1]; assert n == r.shape[1], "not the same texts"
    i = torch.randint(n, (draws, n), generator=torch.Generator().manual_seed(0)); q = torch.tensor([.025, .975], dtype=torch.double)
    d = v.log().mean(0) - r.log().mean(0); low, high = d[i].mean(1).quantile(q).exp().tolist(); f = (fv.mean(0) - fr.mean(0)) * 100; flow, fhigh = f[i].mean(1).quantile(q).tolist(); plain = (v.mean(0)[i].mean(1) / r.mean(0)[i].mean(1)).quantile(q).tolist()
    bad = [t for t in range(n) if int((v[:, t] > 5 * r[:, t].max()).sum()) >= math.ceil(.75 * len(v))]; far = d.abs().argsort(descending=True)[:5].tolist()
    print(f"{runs(new)} against {runs(old)}, blocks {B}, {n} texts")
    print("mean KL of each run:", " ".join(f"{x:.2e}" for x in v.mean(1).tolist()), "|", " ".join(f"{x:.2e}" for x in r.mean(1).tolist()))
    print(f"exp(mean difference of log KL) {float(d.mean().exp()):.3f} (95 %: {low:.3f} to {high:.3f}, limit 1.25) | first choices changed {float(fv.mean()):.2%} against {float(fr.mean()):.2%}, {float(f.mean()):+.2f} points (95 %: {flow:+.2f} to {fhigh:+.2f}, limit +0.3)")
    print(f"without a limit: ratio of the plain mean KL {float(v.mean() / r.mean()):.2f} (95 %: {plain[0]:.2f} to {plain[1]:.2f}) | texts that differ most (text: factor):", " ".join(f"{t}: {float(d[t].exp()):.2f}" for t in far), "| texts over 5x the worst run of the old engine in 3 of 4 runs (block):", bad or "none")
    return "WORSE" if low > 1.25 or flow > .3 else "NOT-WORSE" if high <= 1.25 and fhigh <= .3 and not bad else "UNCLEAR"
if __name__ == "__main__":
    c, *a = sys.argv[1:]; block = next((int(x) for x in a if x.isdigit()), 0)
    if c == "yard": yard(block); print("YARD-DONE")
    if c == "side": side(*a[:4]); print("SIDE-DONE")
    if c == "arith": ok = arith(a[0]); print("ARITH-OK" if ok else "ARITH-FAILED"); sys.exit(not ok)
    if c == "many": many(a[0], block, "sliding32" in a, "a" if "first" in a else "b" if "second" in a else "", next((int(x[5:]) for x in a if x[:5] == "nudge"), 0)); print("MANY-DONE")
    if c == "table": table(a)
    if c == "compare": print(compare(*a[:2]))
    if c == "chats": print(chats(*a[:2]))
