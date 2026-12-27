"""test_forced.py : the extra test beside docs/RELEASE_RULE.md. The engine as it is (16-bit history, its own attention kernels) with ref.py's choice of experts forced: no flipped choice adds luck, so a loss of
accuracy in one part shows. Point 1 cannot see the attention kernels, because its history runs through PyTorch.
  python -m cuda_engine.tests.test_forced ref [BLOCK]          # once: ref.py's chosen experts for the 32 texts and its input of the experts at 32 places a text -> results/ncore_release/experts32_BLOCK.pt
  python -m cuda_engine.tests.test_forced run TAG [BLOCK] [exact] [nudgeN] [piece]   # -> forced_TAG_BLOCK.pt: KL per text and place, relative error of the experts' input [text, layer, place]. exact: load_engine(exact=True); nudgeN as in test_release;
      piece: all 512 tokens as ONE prompt piece, measured at 32 places inside it -> forced_TAGpiece_BLOCK.pt (compare them as TAGpiece); no limit was set for it
  python -m cuda_engine.tests.test_forced compare NEW OLD [BLOCK]            # last line FORCED-OK or FORCED-FAILED (exit 1)
Measured: e(text) = mean over the 48 layers and 15 places of |x - x_ref| / |x_ref|, x = input of the experts. Ratio = mean over the texts of e(NEW) / mean over the texts of e(OLD), texts drawn again 10,000 times in pairs.
LIMIT: upper end of the 95 % interval at most 1.05. The ratio of every layer and the KL are printed beside it, without a limit.
What the places go through: tokens 0..255 as one prompt piece, then steps of 16; the last token of every step is measured (15 places). The 16 places inside the first
piece are measured too and printed apart (`inside`)."""
import sys, time, torch
from cuda_engine.engine import loader as L, model, ref
from cuda_engine.tests import test_release as R
from cuda_engine import nv
FROM, N, OUT = R.FROM, R.N, R.OUT; AT = torch.arange(15, N, 16); STEPS = slice(16, 31)                                 # 0..15: inside the first piece; 16..30: the last token of every step of 16
@torch.no_grad()
def make(block):
    raw = L.Raw(device="cuda"); T = torch.load(OUT / f"yard_{block}.pt", weights_only=True); D = T["ids"].tolist(); I, X = [[] for _ in D], [[] for _ in D]; old = ref.Ref.moe; n = [0]
    def moe(s, l, z, tap, j):
        t = n[0] % len(D); n[0] += 1; X[t].append(z[AT.cuda()].cpu())
        return old(s, l, z, lambda j, name, x: I[t].append(x.short().cpu()) if name == "moe_ids" else tap(j, name, x), j)
    ref.Ref.moe = moe; h = R.states(raw, D); same = float(max((a[FROM - 1:N - 1].cpu() - b).abs().max() for a, b in zip(h, T["h"])))
    torch.save(dict(ids=torch.stack([torch.stack(i) for i in I]), x=torch.stack([torch.stack(x) for x in X])), OUT / f"experts32_{block}.pt"); print("stored", tuple(torch.stack(I[0]).shape), "final states against the stored ones: largest difference", same)
@torch.no_grad()
def run(tag, block, exact, nudge, piece):
    if nudge: R.nudge_embedding(nudge)
    raw = L.Raw(device="cuda"); T = torch.load(OUT / f"yard_{block}.pt", weights_only=True); E = torch.load(OUT / f"experts32_{block}.pt", weights_only=True); Y = R.Yard(raw); e = model.load_engine(ctx=1024, chats=1, piece=512, exact=exact); now = {}; go, add = e._run, e.moe.add; K, F, S = [], [], []; t0 = time.time()
    def _run(items, m, width, **k): (sl, t), = items; now.update(at=e.kv.length(sl), n=len(t)); go(items, m, width, **k)
    def pick(g, j, sel, sig, ids, w, m): r = slice(0, now["n"]); i = now["I"][j, now["at"]:now["at"] + now["n"]].long(); x = sig[r].gather(1, i); ids[r] = i.int(); w[r] = 8 * x / x.sum(1, keepdim=True)
    def moe(g, j, x, o, m, pick_=None, **k):
        q = [i for i, p in enumerate(AT.tolist()) if now["at"] <= p < now["at"] + now["n"]]
        if q: a, b = x[AT[q].cuda() - now["at"]], now["X"][j, q]; now["S"][j, q] = (a - b).norm(dim=1) / b.norm(dim=1)
        add(g, j, x, o, m, pick=pick)
    e._run, e.moe.add = _run, moe; e.graph = lambda m, c=1, head=True, budget=False: type("X", (), dict(launch=lambda s: e.chain(nv.Direct(), m, c, head, budget)))()
    for t, (d, h) in enumerate(zip(T["ids"].tolist(), T["h"])):
        now.update(I=E["ids"][t].cuda(), X=E["x"][t].cuda(), S=torch.zeros(48, len(AT), device="cuda")); s = e.new()
        if piece: e._run([(e._slot(s), d)], N, N); S.append(now["S"].cpu()); e.free(s); continue
        y = torch.cat([e.prefill(s, d[:FROM])[None]] + [e.step([(s, d[a:min(a + 16, N - 1)])]) for a in range(FROM, N - 1, 16)]); b = Y(h); K.append(R.kl(y, b).cpu()); F.append((y.argmax(-1) != b.argmax(-1)).cpu()); S.append(now["S"].cpu()); e.free(s)
    S = torch.stack(S)
    if piece: torch.save(dict(kind=T["kind"], err=S), OUT / f"forced_{tag}piece_{block}.pt"); return print(f"{tag}, block {block}, experts forced, one piece of {N}: error of the experts' input {float(S.mean()):.3e} | {time.time() - t0:.0f} s")
    K, F = torch.stack(K), torch.stack(F); torch.save(dict(kind=T["kind"], kl=K, flip=F, err=S[:, :, STEPS], inside=S[:, :, :16]), OUT / f"forced_{tag}_{block}.pt")
    print(f"{tag}, block {block}, experts forced: KL mean {float(K.mean()):.3e}, median of the texts {float(K.mean(1).median()):.3e}, largest text {float(K.mean(1).max()):.3e}, largest place {float(K.max()):.1e} | first choice changed {float(F.float().mean()):.3%} | {time.time() - t0:.0f} s")
def compare(new, old, block):
    a, b = (torch.load(OUT / f"forced_{x}_{block}.pt", weights_only=True) for x in (new, old)); n = len(a["err"]); i = torch.randint(n, (10000, n), generator=torch.Generator().manual_seed(0)); q = torch.tensor([.025, .975], dtype=torch.double)
    def ratio(x, y): z = (x[i].mean(1) / y[i].mean(1)).quantile(q); return float(x.mean() / y.mean()), float(z[0]), float(z[1])
    A, B = a["err"].double().mean(2), b["err"].double().mean(2); m = ratio(A.mean(1), B.mean(1)); per = [ratio(A[:, j], B[:, j]) for j in range(48)]
    print(f"{new} against {old}, block {block}, {n} texts, experts forced: error of the experts' input {float(A.mean()):.3e} against {float(B.mean()):.3e}, ratio {m[0]:.3f} (95 %: {m[1]:.3f} to {m[2]:.3f}, limit 1.05)")
    if "kl" in a: k = ratio(a["kl"].double().mean(1), b["kl"].double().mean(1)); print(f"KL {float(a['kl'].double().mean()):.2e} against {float(b['kl'].double().mean()):.2e}, ratio {k[0]:.2f} ({k[1]:.2f} to {k[2]:.2f})")
    if "inside" in a and "inside" in b: k = ratio(a["inside"].double().mean((1, 2)), b["inside"].double().mean((1, 2))); print(f"inside the first piece of 256: {float(a['inside'].double().mean()):.3e} against {float(b['inside'].double().mean()):.3e}, ratio {k[0]:.3f} ({k[1]:.3f} to {k[2]:.3f}), no limit")
    print("ratio per layer:", " ".join(f"{j}:{x[0]:.2f}" for j, x in enumerate(per)), "| layers whose whole interval is above 1.05:", [j for j, x in enumerate(per) if x[1] > 1.05]); return m[2] <= 1.05
if __name__ == "__main__":
    c, *a = sys.argv[1:]; block = next((int(x) for x in a if x.isdigit()), 0)
    if c == "ref": make(block); print("FORCED-REF-DONE")
    if c == "run": run(a[0], block, "exact" in a, next((int(x[5:]) for x in a if x[:5] == "nudge"), 0), "piece" in a); print("FORCED-RUN-DONE")
    if c == "compare": ok = compare(a[0], a[1], block); print("FORCED-OK" if ok else "FORCED-FAILED"); sys.exit(not ok)
