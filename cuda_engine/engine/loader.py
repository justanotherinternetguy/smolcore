"""loader.py : every tensor of the Neutrino-2 weights file by our own code (docs/FORMAT.md has the formulas). No `fermion` import.
In : the original file (~/.fermion/models/neutrino-2-server.weights) or a cut (.ncut3 of repack2.py), and results/ncore_side.pt (rotations and level tables, made once by tests/extract_rot.py).
Out: native bytes as torch views of the memory map (no copy), decoded matrices on any device.
    raw = Raw()                                                     # or Raw("models/x8_377.ncut3")
    raw.native("L00", "gu::alpha")                                  # any entry as it lies in the file
    raw.packed(l, side), raw.tiles(l, side, e), raw.alpha(l, side)  # expert bytes; side = "gu" | "dn"
    raw.expert(l, side, e, rotated=True)                            # decoded: stored (rotated) or true weights
    raw.nf(l, key), raw.attn(l, key, rotated=False)                 # key = q k v o gate rel ; packed parts / decoded matrix
    raw.vocab("embed"), raw.vocab_rows("head", ids)                 # packed tiers / decoded rows for a list of tokens
    raw.side("layers.0.mlp.gate.weight"), raw.q8(name), raw.router(l), raw.bias[l]
    raw.rot(kind, l) -> sign, O ; rotate(x, sign, O) = Q^T x ; unrotate_rows(S, sign, O) = S Q^T
Run "python -m cuda_engine.tests.test_loader" for the comparison with the reference."""
import json, math, struct, zlib, numpy as np, torch
from pathlib import Path
from types import SimpleNamespace as NS
from . import codebook
SRC = Path.home() / ".fermion/models/neutrino-2-server.weights"; SIDE = Path(__file__).resolve().parents[2] / "results/ncore_side.pt"
E, U, D, V = 128, 1152, 2304, 200058                                # experts, units of an expert, hidden size, vocabulary
ATTN = dict(q="q_proj.linear", k="k_proj.linear", v="v_proj.linear", o="o_proj.linear", gate="o_proj.gate_proj", rel="relative_position_bias.linear")
KIND = dict(gu="gu", dn="dn", q="attn", k="attn", v="attn", gate="attn", rel="attn", o="o", embed="embed", head="head")  # which rotation belongs to a matrix
DT = {"<f2": torch.float16, "<f4": torch.float32, "|u1": torch.uint8, "|i1": torch.int8}

HAD = {}
def hadamard(h, dev="cpu", dtype=torch.float32):
    """Sylvester Hadamard matrix / sqrt(h)"""
    if (h, str(dev), dtype) not in HAD:
        H = torch.ones(1, 1, dtype=dtype, device=dev)
        while len(H) < h: H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)])
        HAD[h, str(dev), dtype] = H / math.sqrt(h)
    return HAD[h, str(dev), dtype]
def fwht(x, h):
    """last dimension in blocks of h (a power of 2): block @ H / sqrt(h). As a matrix product: simple, and faster here than the butterfly"""
    return (x.reshape(-1, h) @ hadamard(h, x.device, x.dtype)).reshape(x.shape)
def rotate(x, sign, O):
    """x [..., n] -> y = x @ Q = Q^T x: what a stored (rotated) matrix must be multiplied with. sign [n], O [b, b], n = b h"""
    b = len(O); h = x.shape[-1] // b; return torch.einsum("...ah,ab->...bh", fwht(x * sign, h).unflatten(-1, (b, h)), O).flatten(-2)
def unrotate_rows(S, sign, O):
    """S [rows, n] stored -> S @ Q^T, the true matrix"""
    b = len(O); h = S.shape[-1] // b; return fwht(torch.einsum("...bh,ab->...ah", S.unflatten(-1, (b, h)), O).flatten(-2), h) * sign
def windows(b, r):
    """tiles uint8 [N, 18 r] -> the 144 windows of 16 bits, int64 [N, 144]. Step t ends at bit (t + 1) r (first bit = highest bit of byte 0); before the tile stand its own last bits (tail-biting)"""
    p = torch.arange(1, 145, device=b.device) * r; i = p >> 3; z = torch.cat([b[:, -2:], b, b[:, :1]], 1).int(); return (((z[:, i] << 16 | z[:, i + 1] << 8 | z[:, i + 2]) >> (8 - (p & 7))) & 0xFFFF).long()
def low_bits(q, bits, cols):
    """codes of `bits` bits, least significant bit first within the row, row [cols bits / 8] bytes -> uint8 [rows, cols]"""
    if bits == 4: return torch.stack([q & 15, q >> 4], 2).flatten(1)
    k = torch.arange(cols * bits, device=q.device); return (((q[:, k >> 3] >> (k & 7)) & 1).view(-1, cols, bits) << torch.arange(bits, device=q.device, dtype=torch.uint8)).sum(-1).to(torch.uint8)

def find_side(path):
    """smolcore_side.pt (rotations and level tables, part of the smoltrino download): next to the weights file, else SIDE"""
    near = Path(path).absolute().parent / "smolcore_side.pt"
    if near.is_file(): return near
    if SIDE.is_file(): return SIDE
    raise FileNotFoundError(f"{near} is missing. It comes with the smoltrino weights: huggingface.co/therodentcompany/smoltrino")
class Raw:
    def __init__(s, path=SRC, device="cpu", side=None):
        side = side or find_side(path)
        s.path, s.dev = Path(path), torch.device(device); s.map = torch.from_numpy(np.memmap(s.path, np.uint8, "c")); s.mask = s.levels = None  # "c": writes stay in memory, never reach the file
        rd = lambda a, n: bytes(s.map[a:a + n].numpy()); s.cut = rd(0, 8) == b"NCUT0003"; tuned = {}
        if s.cut:
            nh, nb = struct.unpack("<II", rd(8, 8)); s.head = json.loads(zlib.decompress(rd(60, nh))); z = np.frombuffer(zlib.decompress(rd(60 + nh, nb)), "u1"); s.mask = np.unpackbits(z[:24 * E * 144]).reshape(24, E, U).astype(bool); s.levels = z[24 * E * 144:].reshape(24, E).copy(); off = 60 + nh + nb; tuned = {k: tuple(sh) for k, _, _, sh in s.head["tuned"]}
            s._rates = {tuple(k.split(" ")): np.array(v, "i1") for k, v in s.head["cut_rates"].items()}
        else: n = struct.unpack("<I", rd(8, 4))[0]; s.head = json.loads(zlib.decompress(rd(44, n))); off = s.head["header_bytes"]
        s.E = {}
        for (scope, name, kind, *rest), nb, _ in s.head["entries"]:
            meta = rest[-1]; full = nb
            if s.cut:
                if scope == "side" and name in tuned: nb = 2 * math.prod(tuned[name]); meta = dict(meta, mode="native", dtype="torch.bfloat16")
                elif scope[0] == "L" and "::" in name and nb: nb = int(s._lines(int(scope[1:]), name).sum()) * (2 if name.endswith("alpha") else 18 * int(name.split("p_r")[1]) if "p_r" in name else 1) if ("alpha" in name or "p_r" in name) else nb
            s.E[scope, name] = NS(off=off, nb=nb, full=full, kind=kind, meta=meta, dtype=rest[0]); off += nb
        s.tab = {}
        if s.cut:
            for l in range(24):
                for e in np.flatnonzero(s.levels[l]).tolist(): k, c = int(s.levels[l, e]), int(s.mask[l, e].sum()); m = D * c; nb = -(-m // 5) if k == 3 else -(-(-(-m // 3) * 7) // 8) if k == 5 else -(-m * {2: 1, 4: 2, 8: 3}[k] // 8); s.tab[l, e] = (off, nb, k, c); off += nb + 2 * D
        assert off == len(s.map), ("the file is longer or shorter than its header says", off, len(s.map))
        s.cb = {k: torch.from_numpy(codebook.table(s.native("lut", n).numpy().astype(np.int64))).to(s.dev, torch.float32) * codebook.SCALE for k, n in (("expert", "exp_lut_i8"), ("vocab", "vocab_lut_i8"))}; s.bias = s.native("bias", "e_score_correction_bias").to(s.dev)
        s.sidefile = torch.load(side, weights_only=True) if Path(side).exists() else None; s._voc = {}
    # native bytes
    def native(s, scope, name):
        """one entry as a view of the file: arrays with their shape and type, constants as Python values"""
        e = s.E[scope, name]
        if e.kind == "const": return e.meta
        b = s.map[e.off:e.off + e.nb]
        if e.kind == "vocab" or e.kind.startswith("side") and e.meta["mode"] != "native": return b
        t = getattr(torch, e.meta["dtype"][6:]) if e.kind.startswith("side") else DT[e.dtype]; shape = e.meta["shape"] if e.kind.startswith("side") else e.meta
        if e.off % t.itemsize: b = b.clone()                       # torch cannot view unaligned numbers (only in cut files)
        return b.view(t).view(shape if e.nb == e.full or name not in ("gu::alpha", "dn::alpha") and "p_r" not in name else [-1] + shape[1:] * ("p_r" in name))
    def rot(s, kind, l=0):
        """sign float32 [n], O float32 [b, b] of Q = diag(sign) (O kron H) / sqrt(h); kind = gu dn attn (2304 inputs) o (3072 inputs), by layer; embed head: one each"""
        r = s.sidefile[kind]; i = l if len(r["O"]) > 1 else 0; return r["sign"][i].to(s.dev, torch.float32), r["O"][i].to(s.dev, torch.float32)
    # experts
    def rates(s, l, side): return torch.from_numpy(s._rates[f"L{l:02d}", side].copy()) if s.cut else s.native(f"L{l:02d}", f"{side}::rates")
    def _lines(s, l, name):
        """cut files: which lines of an expert array are stored (bool per line)"""
        side, a = name.split("::"); k = s.mask[l]
        if side == "dn": k = k.copy(); k[s.levels[l] > 0] = False
        rows = np.concatenate([k, k], 1) if side == "gu" else np.repeat(k.any(1)[:, None], D, 1)
        if a == "alpha": return rows.reshape(-1)
        if a == "rates": return np.ones(E, bool)
        return np.repeat(rows[s._rates[f"L{l:02d}", side] == int(a[3:])].reshape(-1), 4 if side == "gu" else 2)
    def rows(s, l, side, e):
        """which of the 2,304 rows of this matrix are stored: indices int64 (all of them in the original file; gate/up rows of kept units in a cut)"""
        if not s.cut: return torch.arange(D)
        k = s.mask[l, e]; return torch.from_numpy(np.flatnonzero(np.concatenate([k, k]) if side == "gu" else np.full(D, k.any() and not s.levels[l, e])))
    def packed(s, l, side):
        """all tiles of one side of a layer: (uint8 view, byte offset of each expert int64 [128], bytes per stored row int64 [128]). An expert is [stored rows][4 (gu) or 2 (dn) tiles][18 r bytes]"""
        r = s.rates(l, side).long(); t = 4 if side == "gu" else 2; per = r * 18 * t; n = torch.tensor([len(s.rows(l, side, e)) for e in range(E)]); off = torch.zeros(E, dtype=torch.long); names = [f"{side}::p_r{q}" for q in range(4, 9) if (f"L{l:02d}", f"{side}::p_r{q}") in s.E]; a = s.E[f"L{l:02d}", names[0]].off; p = 0
        for q in range(4, 9):
            for e in (r == q).nonzero().flatten().tolist(): off[e] = p; p += int(n[e] * per[e])
        assert sum(s.E[f"L{l:02d}", x].nb for x in names) == p and all(s.E[f"L{l:02d}", x].off >= a for x in names); return s.map[a:a + p], off, per
    def tiles(s, l, side, e): b, off, per = s.packed(l, side); n = len(s.rows(l, side, e)); return b[off[e]:off[e] + n * per[e]].view(n, 4 if side == "gu" else 2, -1)
    def alpha(s, l, side):
        """row sizes fp16 [128, 2304]; rows that a cut removed are 0"""
        a = s.native(f"L{l:02d}", f"{side}::alpha")
        if not s.cut: return a
        out = torch.zeros(E * D, dtype=torch.half); out[torch.from_numpy(s._lines(l, f"{side}::alpha"))] = a; return out.view(E, D)
    def expert(s, l, side, e, rotated=False):
        """one decoded matrix fp32, output rows first: gu [2304, 2304] (rows 0..1151 gate, 1152.. up), dn [2304, 1152]. rotated=True: as stored"""
        c = D if side == "gu" else U; W = torch.zeros(D, c, device=s.dev)
        if s.cut and side == "dn" and s.levels[l, e]: W = s.table(l, e); return rotate(W, *s.rot("dn", l)) if rotated else W
        i = s.rows(l, side, e).to(s.dev)
        if len(i): b = s.tiles(l, side, e).flatten(0, 1).to(s.dev); r = b.shape[1] // 18; W[i] = s.cb["expert"][windows(b, r)].view(len(i), c) * s.alpha(l, side)[e].to(s.dev, torch.float32)[i][:, None]
        return W if rotated else unrotate_rows(W, *s.rot(side, l))
    def table_parts(s, l, e):
        """a re-compressed output table of a cut: (digit bytes, row sizes fp16 [2304], number of levels, kept units int64, signs of the kept units)"""
        o, nb, k, c = s.tab[l, e]; z = s.map[o + nb:o + nb + 2 * D].clone().view(torch.half); return s.map[o:o + nb], z, k, torch.from_numpy(np.flatnonzero(s.mask[l, e])), torch.from_numpy(np.random.default_rng(1000 * l + e).integers(0, 2, c).astype(np.float32) * 2 - 1)
    def digits(s, l, e):
        b, _, k, u, _ = s.table_parts(l, e); n = D * len(u); a = b.numpy()
        if k == 3: v = (a[:, None].astype(np.int32) // np.array([1, 3, 9, 27, 81])) % 3
        elif k == 5: m = -(-n // 3); v = ((np.unpackbits(a)[:m * 7].reshape(m, 7) << np.arange(7)).sum(1)[:, None] // np.array([1, 5, 25])) % 5
        else: w = {2: 1, 4: 2, 8: 3}[k]; v = (np.unpackbits(a)[:n * w].reshape(n, w) << np.arange(w)).sum(1)
        return torch.from_numpy(v.reshape(-1)[:n].astype(np.uint8)).view(D, -1)
    def table(s, l, e):
        """decoded output table of a cut, true weights fp32 [2304, 1152], zero where units are gone: ((level[digit] x row size) @ DCT-II) x sign"""
        _, sd, k, u, sg = s.table_parts(l, e); n = len(u); i = torch.arange(n, device=s.dev, dtype=torch.float); C = torch.cos(math.pi / n * (i + .5)[None] * i[:, None]) * math.sqrt(2 / n); C[0] /= math.sqrt(2)
        W = torch.zeros(D, U, device=s.dev); W[:, u.to(s.dev)] = ((s.sidefile["ternary"][k].to(s.dev)[s.digits(l, e).long().to(s.dev)] * sd.to(s.dev, torch.float32)[:, None]) @ C) * sg.to(s.dev); return W
    # attention
    def nf(s, l, key):
        """packed parts of an attention matrix: q uint8 [rows, bytes], sc fp16 [rows, cols / g], bits, g, shape, A, B (low-rank part or None), rot (sign, O), lev fp32 [2^bits]"""
        a = f"L{l}.self_attn.{ATTN[key]}"; g = lambda n: s.native(a, n); r, c = g("shape"); lo = (a, "eora_A") in s.E; return NS(q=g("q").view(r, -1), sc=g("sc"), bits=g("bits"), g=g("gsize"), shape=(r, c), A=g("eora_A") if lo else None, B=g("eora_B") if lo else None, rot=s.rot(KIND[key], l), lev=s.sidefile["nf"][g("bits")].to(s.dev))
    def attn(s, l, key, rotated=False):
        """decoded fp32 [out, in]. rotated=True: the 4/5-bit part as stored, WITHOUT the low-rank part (which acts on the un-rotated input)"""
        p = s.nf(l, key); W = p.lev[low_bits(p.q.to(s.dev), p.bits, p.shape[1]).long()] * p.sc.to(s.dev, torch.float32).repeat_interleave(p.g, 1)
        if rotated: return W
        W = unrotate_rows(W, *p.rot); return W if p.A is None else W + p.A.to(s.dev, torch.float32) @ p.B.to(s.dev, torch.float32)
    # vocabulary
    def vocab(s, which):
        """packed parts of "embed" or "head": tier uint8 [200000] (0 = 4 bit, 1 = 3 bit, 2 = trellis), rank int64 (row inside its tier), q4 s4 q3 s3 (codes and fp16 sizes, groups of 128), tail uint8 [n, 4, 18 r], alpha fp16 [n], r, extra bf16 [58, 2304] = tokens 200000.. as they are"""
        if which in s._voc: return s._voc[which]
        b = s.native(which, "vocab_v51"); m = s.E[which, "vocab_v51"].meta; n4, n3, nt, r = m["n_q4"], m["n_q3"], m["n_tail"], m["tail_r"]; p = 0; out = []
        for n, t, sh in ((50000, torch.uint8, [-1]), (n4 * 1152, torch.uint8, [n4, 1152]), (n4 * 36, torch.half, [n4, 18]), (n3 * 864, torch.uint8, [n3, 864]), (n3 * 36, torch.half, [n3, 18]), (nt * 72 * r, torch.uint8, [nt, 4, 18 * r]), (nt * 2, torch.half, [nt]), (58 * 4608, torch.bfloat16, [58, D])):
            x = b[p:p + n]; p += n; x = x.clone() if x.data_ptr() % 2 else x; out.append(x.view(t).view(sh))
        assert p == len(b); tier = ((out[0][:, None] >> torch.tensor([0, 2, 4, 6])) & 3).flatten(); rank = torch.empty(200000, dtype=torch.long)
        for t, n in enumerate((n4, n3, nt)): i = (tier == t).nonzero().flatten(); assert len(i) == n; rank[i] = torch.arange(n)
        s._voc[which] = NS(tier=tier, rank=rank, q4=out[1], s4=out[2], q3=out[3], s3=out[4], tail=out[5], alpha=out[6], r=r, extra=out[7], rot=s.rot(which)); return s._voc[which]
    def vocab_rows(s, which, ids, rotated=False):
        """decoded rows fp32 [len(ids), 2304] in the order asked; true weights, or all in the rotated space"""
        v = s.vocab(which); ids = torch.as_tensor(ids).long().cpu(); W = torch.zeros(len(ids), D, device=s.dev); t = torch.full((len(ids),), 3); low = ids < 200000; t[low] = v.tier[ids[low]].long(); f = lambda x, i: x[i].to(s.dev)
        for k in range(3):
            j = (t == k).nonzero().flatten(); i = v.rank[ids[j]]
            if not len(j): continue
            if k < 2: S = s.sidefile["nf"][4 - k].to(s.dev)[low_bits(f((v.q4, v.q3)[k], i), 4 - k, D).long()] * f((v.s4, v.s3)[k], i).float().repeat_interleave(128, 1)
            else: S = s.cb["vocab"][windows(f(v.tail, i).flatten(0, 1), v.r)].view(len(j), D) * f(v.alpha, i).float()[:, None]
            W[j.to(s.dev)] = S if rotated else unrotate_rows(S, *v.rot)
        j = (t == 3).nonzero().flatten(); X = f(v.extra, ids[j] - 200000).float(); W[j.to(s.dev)] = rotate(X, *v.rot) if rotated and len(j) else X; return W
    # small tensors
    def q8(s, name):
        """8-bit tensor: q uint8 [rows, cols], sc fp16 [rows, cols / 64]; value = (q - 127) x sc"""
        m = s.E["side", name].meta; b = s.native("side", name); r, c = m["shape"]; z = b[m["q_len"]:]; return b[:m["q_len"]].view(r, c), (z.clone() if z.data_ptr() % 2 else z).view(torch.half).view(r, -1)
    def has(s, name): return ("side", name) in s.E
    def side(s, name):
        """decoded fp32"""
        if s.E["side", name].meta["mode"] == "native": return s.native("side", name).to(s.dev, torch.float32)
        q, sc = s.q8(name); return (q.to(s.dev, torch.float32) - 127) * sc.to(s.dev, torch.float32).repeat_interleave(64, 1)
    def router(s, l): return s.side(f"layers.{l}.mlp.gate.weight")
def load_mask(path):
    """a cut's unit mask bool [24, 128, 1152] and levels int [24, 128] (0 = output table not re-compressed) from results/*.pt"""
    k = torch.load(path, weights_only=True); return (k["mask"].bool(), k["levels"].int()) if isinstance(k, dict) else (k.bool(), torch.zeros(24, E, dtype=torch.int))
def load_cut(path):
    """a unit mask for the original weights: bool [24, 128, 1152]. Refuses a cut whose output tables were re-compressed: the mask alone would be another model than the one that was cut and examined"""
    k, lv = load_mask(path)
    if tuple(k.shape) != (24, E, U): raise ValueError(f"{path}: a unit mask has the shape [24, {E}, {U}], this one {list(k.shape)}")
    if (lv > 0).any(): raise ValueError(f"{path}: {int((lv > 0).sum())} output tables of this cut were re-compressed and are not in this file. Pack it (repack2.py pack3) and load the .ncut3 file")
    if (k.any(2).sum(1) < 8).any(): raise ValueError(f"{path}: a layer has fewer than 8 experts left, every token needs 8")
    return k
