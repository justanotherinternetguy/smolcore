"""test_forced.py : the extra test beside docs/RELEASE_RULE.md. The engine as it is (16-bit history, its own attention kernels) with ref.py's choice of experts forced: no flipped choice adds luck, so a loss of
accuracy in one part shows. Point 1 cannot see the attention kernels, because its history runs through PyTorch.
  python -m cuda_engine.tests.test_forced ref [BLOCK]          # once: ref.py's chosen experts for the 32 texts and its input of the experts at 32 places a text -> results/ncore_release/experts32_BLOCK.pt
  python -m cuda_engine.tests.test_forced run TAG [BLOCK] [exact] [nudgeN] [piece|pieceP]   # -> forced_TAG_BLOCK.pt: KL per text and place, relative error of the experts' input [text, layer, place]. exact: load_engine(exact=True); nudgeN as in test_release;
      piece | pieceP: the 512 tokens as a prompt read in launches of P tokens (piece = 512), P a multiple of 32, the last one shorter; measured at the 32 places -> forced_TAGpieceP_BLOCK.pt (compare them as TAGpieceP). An engine without a launch of P rows reads the same tokens in the next larger one it has, as it would by itself. Several prompts in one launch are not covered here: test_pieces many shows equal bits for them
        LIMIT (docs/RELEASE_RULE.md, fixed by the lead, written here 27 Dec 2026, 00:50 UTC): from released-5 on 1.05 against released-4 here too, at every piece size of the server, each for itself. The file may be run from outside the folder of an older release, with that folder first in PYTHONPATH: the first line of the log names the folder and its fingerprint
      skipN: load_engine(read_skip=N), read by prefill as the server does (docs/READ_SKIP.md). A place inside the prompt that left layer j out has no input of the experts there: not measured, and `compare` leaves the same (layer, place) out of OLD. Only for a file whose run says skipN and only in the last N layers; any other place without a number is a failure. At least one measured place a layer
  python -m cuda_engine.tests.test_forced compare NEW OLD [BLOCK]            # last line FORCED-OK or FORCED-FAILED (exit 1)
Measured: e(text) = mean over the 48 layers and 15 places of |x - x_ref| / |x_ref|, x = input of the experts. Ratio = mean over the texts of e(NEW) / mean over the texts of e(OLD), texts drawn again 10,000 times in pairs.
LIMIT: upper end of the 95 % interval at most 1.05. The ratio of every layer and the KL are printed beside it, without a limit.
What the places go through: tokens 0..255 as one prompt piece, then steps of 16; the last token of every step is measured (15 places). The 16 places inside the first
piece are measured too and printed apart (`inside`)."""
import sys, time, torch
from pathlib import Path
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
def run(tag, block, exact, nudge, piece, skip=0):
    from cuda_engine import bench_vs_fermion as B; print(f"engine: {Path(model.__file__).parents[1]}, fingerprint {B.files()}", flush=True)
    if nudge: R.nudge_embedding(nudge)
    raw = L.Raw(device="cuda"); T = torch.load(OUT / f"yard_{block}.pt", weights_only=True); E = torch.load(OUT / f"experts32_{block}.pt", weights_only=True); Y = R.Yard(raw); e = model.load_engine(ctx=1024, chats=1, piece=512, exact=exact, **(dict(read_skip=skip) if skip else {})); now = {}; go, add = e._run, e.moe.add; K, F, S = [], [], []; used = set(); t0 = time.time()
    def _run(items, m, width, **k): (sl, t), = items; now.update(at=e.kv.length(sl), n=len(t), cut=None); go(items, m, width, **k)
    def _run_skip(items, cuts, shared, old=getattr(e, "_run_skip", None)): (sl, t), = items; now.update(at=e.kv.length(sl), n=len(t), cut=cuts[0]); return old(items, cuts, shared)
    if skip: e._run_skip = _run_skip
    def rows(x):
        """first token and number of tokens in the rows of x, and how many of the first ones only lend their attention output"""
        if now["cut"] is None or x is not e.top.x: return now["at"], now["n"], 0
        return now["at"] + now["cut"], now["n"] - now["cut"], model.LEND
    def pick(g, j, sel, sig, ids, w, m): r = slice(0, now["part"][1]); i = now["I"][j, now["part"][0]:sum(now["part"])].long(); x = sig[r].gather(1, i); ids[r] = i.int(); w[r] = 8 * x / x.sum(1, keepdim=True)
    def moe(g, j, x, o, m, pick_=None, **k):
        first, n, lent = rows(x); now["part"] = first, n; q = [i for i, p in enumerate(AT.tolist()) if first + lent <= p < first + n]
        if q: a, b = x[AT[q].cuda() - first], now["X"][j, q]; now["S"][j, q] = (a - b).norm(dim=1) / b.norm(dim=1)
        add(g, j, x, o, m, pick=pick)
    e._run, e.moe.add = _run, moe; e.graph = lambda m, c=1, head=True, budget=False, **k: type("X", (), dict(launch=lambda s: e.chain(nv.Direct(), m, c, head, budget, **k)))()
    for t, (d, h) in enumerate(zip(T["ids"].tolist(), T["h"])):
        now.update(I=E["ids"][t].cuda(), X=E["x"][t].cuda(), S=torch.zeros(48, len(AT), device="cuda")); s = e.new()
        if piece and skip: P = [d[a:a + piece] for a in range(0, N, piece)]; [e.prefill(s, p, rest=len(q)) for p, q in zip(P, P[1:] + [[]])]; S.append(now["S"].cpu()); e.free(s); continue
        if piece:
            for a in range(0, N, piece): m = next(x for x in e.sizes() if x >= len(d[a:a + piece])); used.add(m); e._run([(e._slot(s), d[a:a + piece])], m, m, head=a + piece >= N)      # as prefill does: the output layer only with the last one
            S.append(now["S"].cpu()); e.free(s); continue
        y = torch.cat([e.prefill(s, d[:FROM])[None]] + [e.step([(s, d[a:min(a + 16, N - 1)])]) for a in range(FROM, N - 1, 16)]); b = Y(h); K.append(R.kl(y, b).cpu()); F.append((y.argmax(-1) != b.argmax(-1)).cpu()); S.append(now["S"].cpu()); e.free(s)
    S = torch.stack(S)
    if skip:
        left = (S == 0).all(0); left[:, STEPS.stop if not piece else N:] = False                       # with steps place 31 is never read (see below)
        assert not left[:48 - skip].any() and not left[:, :STEPS.stop if not piece else N].all(1).any(), "a layer without a measured place"; S[:, left] = float("nan"); print(f"left out by read_skip={skip}: {int(left.sum())} of {left.numel()} (layer, place)")
    must = S if piece else S[:, :, :STEPS.stop]      # with steps the last token of a text (place 31) is never read, and never judged
    if (must == 0).any(): print(f"FORCED-RUN-BROKEN: {int((must == 0).sum())} of {must.numel()} places were never written, no file"); sys.exit(1)
    if piece: torch.save(dict(kind=T["kind"], err=S, skip=skip), OUT / f"forced_{tag}piece{piece if piece < N else ""}_{block}.pt"); return print(f"{tag}, block {block}, experts forced, pieces of {piece} tokens in launches of {sorted(used)} rows, {len(S)} texts: error of the experts' input {float(S.nanmean()):.3e} | {time.time() - t0:.0f} s")
    K, F = torch.stack(K), torch.stack(F); torch.save(dict(kind=T["kind"], kl=K, flip=F, err=S[:, :, STEPS], inside=S[:, :, :16], skip=skip), OUT / f"forced_{tag}_{block}.pt")
    print(f"{tag}, block {block}, experts forced: KL mean {float(K.mean()):.3e}, median of the texts {float(K.mean(1).median()):.3e}, largest text {float(K.mean(1).max()):.3e}, largest place {float(K.max()):.1e} | first choice changed {float(F.float().mean()):.3%} | {time.time() - t0:.0f} s")
def compare(new, old, block):
    a, b = (torch.load(OUT / f"forced_{x}_{block}.pt", weights_only=True) for x in (new, old)); n = len(a["err"]); i = torch.randint(n, (10000, n), generator=torch.Generator().manual_seed(0)); q = torch.tensor([.025, .975], dtype=torch.double)
    def ratio(x, y): z = (x[i].mean(1) / y[i].mean(1)).quantile(q); return float(x.mean() / y.mean()), float(z[0]), float(z[1])
    for k in ("err", "inside"):
        if k in a and k in b and (gone := a[k].isnan().any(0)).any():                                    # skipN: only what NEW computes, the same places of OLD. The run must say that it was one, and nothing is missing in a pass that it did not leave out
            n_skip = a.get("skip", 0)
            if not n_skip or gone[:48 - n_skip].any() or gone.all(1).any(): print(f"FORCED-BROKEN: {k}: NEW has no number at {int(gone.sum())} of {gone.numel()} (layer, place), layers {gone.any(1).nonzero()[:, 0].tolist()}, and was run with read_skip={n_skip}"); return False
            print(f"{k}: {int(gone.sum())} of {gone.numel()} (layer, place) are left out, NEW does not compute them"); a[k], b[k] = (torch.where(gone, float("nan"), x[k]) for x in (a, b)); a[k], b[k] = (x[k].double().nanmean(2, keepdim=True) for x in (a, b))
    A, B = a["err"].double().mean(2), b["err"].double().mean(2); m = ratio(A.mean(1), B.mean(1)); per = [ratio(A[:, j], B[:, j]) for j in range(48)]
    print(f"{new} against {old}, block {block}, {n} texts, experts forced: error of the experts' input {float(A.mean()):.3e} against {float(B.mean()):.3e}, ratio {m[0]:.3f} (95 %: {m[1]:.3f} to {m[2]:.3f}, limit 1.05)")
    if "kl" in a: k = ratio(a["kl"].double().mean(1), b["kl"].double().mean(1)); print(f"KL {float(a['kl'].double().mean()):.2e} against {float(b['kl'].double().mean()):.2e}, ratio {k[0]:.2f} ({k[1]:.2f} to {k[2]:.2f})")
    if "inside" in a and "inside" in b: k = ratio(a["inside"].double().mean((1, 2)), b["inside"].double().mean((1, 2))); print(f"inside the first piece of 256: {float(a['inside'].double().mean()):.3e} against {float(b['inside'].double().mean()):.3e}, ratio {k[0]:.3f} ({k[1]:.3f} to {k[2]:.3f}), no limit")
    print("ratio per layer:", " ".join(f"{j}:{x[0]:.2f}" for j, x in enumerate(per)), "| layers whose whole interval is above 1.05:", [j for j, x in enumerate(per) if x[1] > 1.05]); return m[2] <= 1.05
if __name__ == "__main__":
    c, *a = sys.argv[1:]; block = next((int(x) for x in a if x.isdigit()), 0)
    if c == "ref": make(block); print("FORCED-REF-DONE")
    if c == "run": run(a[0], block, "exact" in a, next((int(x[5:]) for x in a if x[:5] == "nudge"), 0), next((int(x[5:] or N) for x in a if x[:5] == "piece"), 0), next((int(x[4:]) for x in a if x[:4] == "skip"), 0)); print("FORCED-RUN-DONE")
    if c == "compare": ok = compare(a[0], a[1], block); print("FORCED-OK" if ok else "FORCED-FAILED"); sys.exit(not ok)
