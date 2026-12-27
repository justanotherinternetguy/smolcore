"""pack_cut.py : a unit mask and the original weights file -> a smaller weights file (.ncut3) that the server loads with --model. Processor only, about 4 GB to write.
  python -m cuda_engine.pack_cut pack MASK.pt OUT.ncut3 [ORIGINAL]    writes the file, never over an existing one
  python -m cuda_engine.pack_cut check MASK.pt FILE.ncut3 [ORIGINAL]  reads it back with loader.Raw: every stored byte against the original, and for all 24 layers the tables that moe.py sends to the card, from the file and from
                                                                      the mask on the original: they must be equal in every byte. Then the engine computes the same numbers either way. Last line PACK-OK, or exit 1
MASK.pt: bool [24, 128, 1152], or dict(mask, levels) with levels all 0. Nothing is fitted or rounded: rows of removed gate and up units and the output tables of emptied experts are left out, all else is copied as it is.
The columns of removed units stay inside the output tables of kept experts (their trellis code runs over whole rows); the engine does not use them.
A cut with re-compressed output tables (levels above 0) needs its tables as well: repack2.py pack3. The result is a changed copy of Neutrino-2 and falls under the licence of the weights."""
import json, struct, sys, time, zlib, numpy as np, torch
from pathlib import Path
from .engine import loader as L


def lines(keep, rates, scope, name):
    """which lines of one entry stay, and the bytes of a line; None = the entry is copied whole. gu: 2,304 rows an expert, first all gates, then all ups; dn: the rows of every expert that has units left"""
    if not scope.startswith("L") or name.split("::")[-1] == "rates" or "::" not in name: return None
    side, a = name.split("::"); k = keep[int(scope[1:])]; rows = np.concatenate([k, k], 1) if side == "gu" else np.repeat(k.any(1)[:, None], L.D, 1)
    if a == "alpha": return rows.reshape(-1), 2
    assert a.startswith("p_r"), name; r = int(a[3:]); return rows[rates[scope, side] == r].reshape(-1), 18 * r * (4 if side == "gu" else 2)


def stored(raw, keep):
    """-> (scope, name, bytes to store) for every entry of the original, in the order of the file"""
    rates = {(f"L{l:02d}", s): raw.rates(l, s).numpy() for l in range(24) for s in ("gu", "dn")}
    for (scope, name), e in raw.E.items():
        b = raw.map[e.off:e.off + e.nb]; w = lines(keep, rates, scope, name) if e.nb else None
        if w is not None: assert len(b) == len(w[0]) * w[1], (scope, name, len(b), len(w[0]), w[1]); b = b.view(len(w[0]), w[1])[torch.from_numpy(w[0])].flatten()
        yield scope, name, b


def pack(mask, out, source=L.SRC):
    keep = L.load_cut(mask).numpy(); raw = L.Raw(source); assert not raw.cut, "the source must be the original weights file"; out = Path(out); assert not out.exists(), f"{out} exists already"
    head = dict(raw.head, cut_rates={f"L{l:02d} {s}": raw.rates(l, s).tolist() for l in range(24) for s in ("gu", "dn")}, tuned=[]); hd = zlib.compress(json.dumps(head).encode(), 9)
    bits = zlib.compress(np.packbits(keep).tobytes() + bytes(24 * L.E), 9); tmp = out.with_name(out.name + ".part"); t = time.time()
    with open(tmp, "wb") as f:
        f.write(b"NCUT0003" + struct.pack("<II", len(hd), len(bits)) + raw.map[:44].numpy().tobytes() + hd + bits)
        for _, _, b in stored(raw, keep): f.write(b.numpy().data)
    tmp.rename(out); print(f"{out}: {out.stat().st_size:,} bytes, original {len(raw.map):,}; {int(keep.sum()):,} of {keep.size:,} units kept, {int((~keep.any(2)).sum())} experts emptied; {time.time() - t:.0f} s", flush=True)


def tables(raw, l, keep):
    """what MoE keeps on the card of layer l, made on the processor: all tensors of both sides, and the bias"""
    from .engine import moe
    m = moe.MoE.__new__(moe.MoE); m.hot, m.base, m.dev = None, raw.native("lut", "exp_lut_i8"), "cpu"
    if raw.mask is not None: k = torch.from_numpy(raw.mask[l]); keep = k if keep is None else k & keep
    b = raw.bias[l].float().clone(); b[~keep.any(1)] -= 1e6; return [*m._side(raw, l, "gu", keep), *m._side(raw, l, "dn", keep), b, *raw.q8(f"layers.{l}.mlp.gate.weight")]


def check(mask, path, source=L.SRC):
    keep = L.load_cut(mask); org, cut = L.Raw(source), L.Raw(path); bad = []; n = 0
    if not (cut.cut and np.array_equal(cut.mask, keep.numpy()) and not cut.levels.any()): bad.append("mask")
    for scope, name, b in stored(org, keep.numpy()):
        e = cut.E[scope, name]; n += len(b)
        if len(b) != e.nb or not torch.equal(b, cut.map[e.off:e.off + e.nb]): bad.append((scope, name))
    if set(cut.E) != set(org.E): bad.append("entries")
    print(f"{n:,} stored bytes compared with the original, entries that differ: {bad or 'none'}", flush=True); size = 0
    for l in range(24):
        a, b = tables(org, l, keep[l]), tables(cut, l, None); same = len(a) == len(b) and all(x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b)); size += sum(x.numel() * x.element_size() for x in a)
        if not same: bad.append(f"layer {l}")
    print(f"tables of the experts for the card, 24 layers, {size:,} bytes: {'equal' if not any(str(x).startswith('layer') for x in bad) else bad}"); print("PACK-OK" if not bad else "PACK-FAILED"); return not bad


if __name__ == "__main__":
    torch.set_num_threads(4); what, *a = sys.argv[1:]
    if what == "pack": pack(*a)
    else: sys.exit(not check(*a))
