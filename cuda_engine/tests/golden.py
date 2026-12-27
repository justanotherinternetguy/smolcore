"""golden.py : inputs and outputs of every part of every logical layer, made once by engine/ref.py, for the tests of the fast parts.
    from cuda_engine.tests import golden
    golden.load(j, name, p=0)     # tensor fp32 [positions, ...] of logical layer j; p = prompt 0, 1, 2 (short, every position) or 3 (1,500 tokens, last 32 positions)
    golden.tokens(p) ; golden.first(p)            # token ids; position of the first stored row (0 for the short ones)
Names (engine/ref.py, PARTS):
  h_in      [n, 2304]     state entering the layer (the embedding for j = 0)            blocks   [n, k, 2304]  block states the layer sees before it adds its own
  msg       [n, 4, 2304]  messages for q, k, v, mlp (j = 18..41 only)                   xq xk xv [n, 2304]     normed inputs of the projections (the same in sliding layers of pass 1 and outside the loop)
  k_lin v_lin [n, 1024]   products before the convolution                              q [n, 24, 128]  k v [n, 8, 128]  rel [n, 24, 16]  sink [n, 24]: finished, as attention uses them
  att_raw   [n, 3072]     attention output before gate and output matrix               att      [n, 2304]     after the output matrix         att_conv [n, 2304] after its convolution
  moe_in    [n, 2304]     normed input of router and experts                           moe_ids moe_w [n, 8]    chosen experts (int64, best score + bias first), weights (sum 8)      moe [n, 2304]
  h_out     [n, 2304]     state after the layer
  k_hist v_hist [3, 1024], att_hist moe_hist [3, 2304]  convolution inputs of the 3 positions before the first stored one (zeros for the short prompts)
  K V       (p = 3 only) [all positions, 8, 128] for full-attention layers, [last 1,055, 8, 128] for sliding layers: what attention at the 32 stored positions needs, their own rows included
  j = 48: final [n, 2304] normed final state, logits [n, 200058] (p = 3: last 4 rows), taps [n, 4, 2304] (layers 17, 29, 41, final)
Make: MEM=7G ./nrun.sh "bash gpu.sh 300 'python -m cuda_engine.tests.golden'" -> results/ncore_golden/p{p}/{j}.pt (about 2 GB). ("cpu P": prompt P on the CPU, slow.) Texts: data/wikitext_train.parquet, data/mbpp.jsonl (training part), data/gsm8k_train.jsonl; none is an exam question."""
import json, sys, time, functools, torch
from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "results/ncore_golden"; TAIL = 32
@functools.lru_cache(3)
def _file(p, j): return torch.load(OUT / f"p{p}/{j}.pt", weights_only=True, mmap=True)
def tokens(p): return _file(p, "tokens")["ids"]
def first(p): return _file(p, "tokens")["first"]
def load(j, name, p=0):
    if name == "h_in": return _file(p, 0)["embed"] if j == 0 else load({18: 5, 30: 5}.get(j, j - 1), "h_out", p)
    if name == "blocks":
        l = j if j < 6 else 6 + (j - 6) % 12 if j < 42 else j - 24; a = [0] if j else []; a += [6] if l > 6 else []; a += [12 if j < 18 else 24 if j < 30 else 36] if l > 12 else []; a += [42] if l > 18 else []; h = load(j, "h_in", p); return torch.stack([load(i, "h_in", p) for i in a], 1) if a else h.new_zeros(len(h), 0, 2304)
    return _file(p, j)[name]
def texts():
    import pyarrow.parquet as pq; from fermion._neutrino2.runtime import NeutrinoTokenizer
    tk = NeutrinoTokenizer(); root = OUT.parents[1] / "data"; wiki = "".join(pq.read_table(root / "wikitext_train.parquet")["text"].to_pylist()[2000:2400]); w = tk.tok.encode(wiki, add_special_tokens=False).ids
    code = [d for d in map(json.loads, open(root / "mbpp.jsonl")) if d["task_id"] > 600][3]; math = json.loads(open(root / "gsm8k_train.jsonl").readline())
    chat = tk.encode_messages([dict(role="user", content=math["question"])], reasoning_effort="medium"); c = tk.tok.encode(f"# {code['text']}\n{code['code']}\n", add_special_tokens=False).ids; return [w[:40], c[:70], list(chat)[:100], w[300:1800]]
def make(dev="cuda", which=range(4)):
    from cuda_engine.engine import loader as L, ref
    raw = L.Raw(device=dev); r = ref.Ref(raw, keep_gb=4. if dev == "cuda" else 1.); t0 = time.time()
    for p, ids in enumerate(texts()):
        if p not in which: continue
        d = OUT / f"p{p}"; d.mkdir(parents=True, exist_ok=True); long = len(ids) > 200; n = TAIL if long else len(ids); r.reset(); part = {}
        cut = lambda x: x[-n:].cpu().clone() if long else x.cpu()
        def tap(j, name, x):
            if name in ("h_in", "blocks"):
                if name == "h_in" and j == 0: part["embed"] = cut(x)
                return
            if name == "logits": part[name] = (x[-4:] if long else x).cpu().clone(); return
            if name in ("xk", "xv") and torch.equal(x, tap.xq): part[name] = part["xq"]; return              # shares memory with xq in the file
            if name == "xq": tap.xq = x
            part[name] = cut(x)
            h = {"k_lin": "k_hist", "v_lin": "v_hist", "att": "att_hist", "moe": "moe_hist"}.get(name)
            if h: part[h] = x[-n - 3:-n].cpu().clone() if long else torch.zeros(3, x.shape[1])
            if long and name in ("k", "v"): part[name.upper()] = (x if ref.full(j) else x[-n - 1023:]).cpu().clone()
            if name == "h_out": torch.save(dict(part), d / f"{j}.pt"); part.clear()
        r.run(ids, tap); part["taps"] = cut(r.taps); torch.save(dict(part), d / "48.pt"); torch.save(dict(ids=torch.tensor(ids), first=len(ids) - n), d / "tokens.pt"); print(f"prompt {p}: {len(ids)} tokens, rows stored {n}, {sum(f.stat().st_size for f in d.iterdir()) / 1e6:.0f} MB, {time.time() - t0:.0f}s", flush=True); torch.cuda.empty_cache()
def check():
    """the stored parts fit together: every layer's output follows from its own stored pieces"""
    bad = 0.
    for p in range(4):
        for j in range(48):
            h, a, m = load(j, "h_in", p), load(j, "att_conv", p), load(j, "moe", p); assert all(torch.isfinite(load(j, k, p)).all() for k in ("q", "k", "v", "att_raw", "h_out", "blocks")); l = j if j < 6 else 6 + (j - 6) % 12 if j < 42 else j - 24; y = a if l % 6 == 0 else h + a; assert len(h) == len(m) and abs(float(load(j, "moe_w", p).sum(1).mean()) - 8) < 1e-4
            from cuda_engine.engine import loader as L; w = check.raw.side(f"layers.{l}.post_mlp_convolution.conv1d.weight")[:, 0]; from cuda_engine.engine import ref; y = y + ref.conv(m, load(j, "moe_hist", p), w); bad = max(bad, float((y - load(j, "h_out", p)).norm() / y.norm()))
    print("largest relative error when h_out is rebuilt from the stored parts", f"{bad:.1e}"); return bad < 1e-5
if __name__ == "__main__":
    from cuda_engine.engine import loader
    if sys.argv[1:2] == ["cpu"]: make("cpu", [int(x) for x in sys.argv[2:]]); sys.exit()
    if "check" not in sys.argv: make()
    check.raw = loader.Raw(); ok = check(); print("GOLDEN-TEST-OK" if ok else "GOLDEN-TEST-FAILED"); sys.exit(not ok)
