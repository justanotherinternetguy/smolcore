"""formats.py : the other expert formats: converters, plain decoders, descriptors, files, the kernels' launcher, and the choice of hot experts.
A "side" is one matrix of an expert: 2304 rows x N stored (rotated) inputs, N = 2304 (gate + up) or 1152 (down). FORMATS: name -> (number in csrc/formats_gemv.cu, bits a weight without row sizes, exact?).
    v = values(raw, l, "gu", e)                    # whole numbers -127..127 [2304, N]; weight = v / 36 * alpha
    blob, scale = encode("w16", raw, l, "gu", e)   # bytes in warp order + row sizes fp16 [2304]; decode(name, blob, N, r, n) is the plain way back
    G = Gemv("w16", 2304, M=1); G(blob, off, scale, x)                 # test and timing kernel
    save(path, items, meta) / load(path)           # .3inst / .hot files: header, descriptors, bytes, sha256 of every piece
    pick(calls, size, budget, gain)                # which experts deserve a budget of memory
Descriptor = 8 x int32: format number, live inputs, rate, N, byte offset (low, high), index of the first row size, 0."""
import hashlib, json, math, struct, numpy as np, torch
from pathlib import Path
from . import codebook
ROWS = 2304
FORMATS = dict(hyb=(0, None, True), inst3=(1, None, False), i8=(2, 8., True), w16=(3, 4., True), fp4=(4, 4.25, False), nv4=(5, 4.5, False), tern_lut=(6, 1.6, True), tern=(7, 1.6, True))
E2M1 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
BASE = Path(__file__).resolve().parents[2] / "results/ncore_codebook.pt"
def base(dev="cpu"): return torch.load(BASE, weights_only=True).to(dev)
def base_words(dev): return torch.from_numpy(base().numpy().copy().view("<i4")[:, 0].copy()).to(dev)
def u32(b):
    """uint8 [..., 4 k] -> int32 view of the same bytes"""
    return b.contiguous().view(torch.int32)

# ---------- plain decoders (window -> weights) ----------
def windows(t, r):
    """tiles uint8 [N, 18 r] -> the 16-bit window of each of the 144 steps, int64; own copy so that this file tests independently of the loader"""
    k = torch.arange(144 * r, device=t.device); b = ((t[:, k >> 3] >> (7 - (k & 7))) & 1).long(); b = torch.cat([b[:, -16:], b], 1); w = torch.zeros(len(t), 144, dtype=torch.long, device=t.device); at = torch.arange(1, 145, device=t.device) * r
    for i in range(16): w = (w << 1) | b[:, at + i]
    return w
def hyb_table(): return torch.from_numpy(codebook.table(base().numpy().astype(np.int64)).astype(np.int8))
def inst3_table():
    """the 3INST code of csrc/trellis_3inst.cuh for all 65,536 windows: fp16 [65536, 4]"""
    s = np.arange(65536, dtype=np.uint64); f = lambda a, b: ((((s * a + b) & 0xFFFFFFFF) & 0x8FFF8FFF) ^ 0x3B603B60).astype(np.uint32).view(np.float16).reshape(-1, 2)
    x, y = f(89226354, 64248484), f(0x9E3779B1, 0x7F4A7C15); return torch.from_numpy(np.stack([x[:, 0] + x[:, 1], y[:, 0] + y[:, 1], x[:, 0] - x[:, 1], y[:, 0] - y[:, 1]], 1))
def w16_codes(win):
    """16-bit windows -> table number | signs << 10 | rotation << 14, no sign on a value that is 0"""
    s = win; s = s ^ (s >> 8); s = (s * 0x88B5) & 0xFFFF; s = s ^ (s >> 7); s = (s * 0xDB2D) & 0xFFFF; h = s ^ (s >> 9); b = base(win.device); k = torch.arange(4, device=win.device)
    v = b[h & 1023].gather(-1, (k + (h >> 14)[..., None]) & 3); sg = ((((h[..., None] >> (10 + k)) & 1) * (v != 0)) << k).sum(-1); return (h & 1023) | (sg << 10) | (h >> 14 << 14)
def w16_values(c):
    k = torch.arange(4, device=c.device); v = base(c.device)[c & 1023].gather(-1, (k + (c >> 14)[..., None]) & 3); return torch.where((c[..., None] >> (10 + k)) & 1 == 1, -v, v)
def tiles_values(tiles, r, table):
    """tiles uint8 [2304, T, 18 r] -> [2304, 576 T] values of a window table"""
    w = windows(tiles.reshape(-1, 18 * r), r); return table.to(tiles.device)[w].reshape(len(tiles), -1)

# ---------- warp order: 144 groups of 16 rows; lane = 4 (row & 7) + quarter of the row; the two rows of a lane (row, row + 8) side by side ----------
def lanes(a):
    """[2304, 4 quarters, K, ...] -> [144, K, 32 lanes, 2 rows, ...]"""
    s = a.shape; return a.reshape(144, 2, 8, 4, *s[2:]).movedim(4, 1).movedim(2, 4).flatten(2, 3)
def unlanes(a):
    s = a.shape; return a.reshape(144, s[1], 8, 4, 2, *s[4:]).movedim(4, 2).movedim(1, 4).reshape(2304, 4, s[1], *s[4:])
def raw8(t):
    return t.contiguous().view(torch.uint8).flatten()
def words(n, r): return -(-r * n // (16 * 32))                             # 32-bit words of one lane's stream: a quarter of a row = n / 16 steps
def stream_warp(tiles, r, n):
    """trellis bits for FMT 0 and 1: every quarter row right-aligned in its words (free bits hold the bits before it), words as numbers, first bit on top"""
    k = torch.arange(144 * r, device=tiles.device); bit = (tiles[..., k >> 3] >> (7 - (k & 7))) & 1; W = words(n, r); L = r * n // 16; q = n // 576; i = torch.arange(-(32 * W - L), L, device=tiles.device)
    o = torch.arange(4 // q, device=tiles.device) * L; b = bit[..., (o[:, None] + i) % (144 * r)].reshape(ROWS, 4, W, 4, 8)      # [rows, quarters, words, bytes (first = highest), bits]
    y = (b << torch.arange(7, -1, -1, device=tiles.device)).sum(-1).to(torch.uint8).flip(-1); return raw8(lanes(y))
def stream_tiles(blob, r, n):
    """the way back: uint8 [2304, T, 18 r]"""
    W = words(n, r); y = unlanes(blob.view(144, W, 32, 2, 4)).flip(-1); b = ((y[..., None] >> torch.arange(7, -1, -1, device=blob.device)) & 1).flatten(2)[:, :, -(r * n // 16):].reshape(ROWS, n // 576, -1, 8)
    return (b << torch.arange(7, -1, -1, device=blob.device)).sum(-1).to(torch.uint8)
def i8_warp(v): n = v.shape[1]; return raw8(lanes(v.to(torch.int8).reshape(ROWS, 4, n // 32, 2, 4)).movedim(3, 4))                 # lane: row a low 4, row b low 4, row a high 4, row b high 4
def i8_plain(b, n): return unlanes(b.view(torch.int8).view(144, n // 32, 32, 2, 2, 4).movedim(4, 3)).reshape(ROWS, n)
def w16_warp(c): n = c.shape[1] * 4; return raw8(lanes(c.to(torch.int32).reshape(ROWS, 4, n // 32, 2)).to(torch.uint16))
def w16_plain(b, n): return w16_values(unlanes(b.view(torch.uint16).to(torch.int32).view(144, n // 32, 32, 2, 2)).reshape(ROWS, -1).long()).reshape(ROWS, n)
def nib(q):
    """codes [..., 2 k] -> bytes [..., k], first code in the low half"""
    q = q.to(torch.uint8); return q[..., ::2] | (q[..., 1::2] << 4)
def unnib(b): return torch.stack([b & 15, b >> 4], -1).flatten(-2)
def fp4_warp(q, s):
    n = q.shape[1]; K = n // 128; w = lanes(nib(q).reshape(ROWS, 4, K, 4, 4)).movedim(4, 2).flatten(2); z = lanes(s.reshape(ROWS, 4, K, 2)); return raw8(torch.cat([w, nib(z).flatten(2)], 2))
def fp4_plain(b, n):
    K = n // 128; b = b.view(144, K, 34 * 32); q = unnib(unlanes(b[..., :1024].reshape(144, K, 4, 32, 2, 4).movedim(2, 4)).reshape(ROWS, -1)); s = unlanes(unnib(b[..., 1024:]).view(144, K, 32, 2, 2)).reshape(ROWS, -1)
    return q, s
def nv4_warp(q, s):
    n = q.shape[1]; K = n // 64; w = nib(q).reshape(144, 2, 8, K, 2, 4, 4).permute(0, 3, 2, 5, 4, 1, 6).flatten(2); return raw8(torch.cat([w, s.to(torch.uint8).reshape(144, 16, K, 4).movedim(2, 1).flatten(2)], 2))
def nv4_plain(b, n):
    K = n // 64; b = b.view(144, K, 576); return unnib(b[..., :512].reshape(144, K, 8, 4, 2, 2, 4).permute(0, 5, 2, 1, 4, 3, 6).reshape(ROWS, -1)), b[..., 512:].reshape(144, K, 16, 4).movedim(1, 2).reshape(ROWS, -1)
def signed(q): return E2M1.to(q.device)[(q & 7).long()] * torch.where(q >= 8, -1., 1.)
def ue4m3(c): c = c.float(); return torch.where(c < 8, c / 8 * 2. ** -6, (1 + (c % 8) / 8) * 2. ** ((c // 8) - 7))
TORD = dict(tern=[[4 * d + i for d in range(5)] for i in range(4)], tern_lut=[[4 * i + d for d in range(4)] + [16 + i] for i in range(4)])   # TORD[i][d]: which of 20 weights is digit d of byte i
def tern_bytes(q, way, step):
    """digits 0..2 [2304, n] -> [2304, ceil(n / step) step / 20, 4 bytes]; missing inputs get the digit 1 (weight 0)"""
    n = q.shape[1]; m = -(-n // step) * step; p = torch.ones(ROWS, m, dtype=torch.int32, device=q.device); p[:, :n] = q; p = p.view(ROWS, -1, 20)[:, :, torch.tensor(TORD[way], device=q.device)]
    v = (p * torch.tensor([81, 27, 9, 3, 1], device=q.device)).sum(-1); return ((v * 256 + 242) // 243).to(torch.uint8)
def tern_warp(q, way): b = tern_bytes(q, way, 80); return raw8(lanes(b.reshape(ROWS, -1, 4, 4).movedim(2, 1)))
def tern_digits(b):
    b = b.to(torch.int32); o = []
    for _ in range(5): b = b * 3; o.append(b >> 8); b = b & 255
    return torch.stack(o, -1)
def tern_plain(b, n, way):
    Q = -(-n // 80); d = tern_digits(unlanes(b.view(144, Q, 32, 2, 4)).movedim(1, 2).reshape(ROWS, -1, 4)); o = torch.empty(ROWS, d.shape[1], 20, dtype=torch.int32, device=b.device); o[:, :, torch.tensor(TORD[way], device=b.device)] = d; return o.reshape(ROWS, -1)[:, :n]

# ---------- lossy fits: least squares ----------
def codes_for(v, s):
    """nearest E2M1 code of v / s (never minus zero)"""
    x = (v / s).abs(); c = torch.bucketize(x, torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.], device=v.device)); return c + 8 * ((v < 0) & (c > 0))
def best_scale(v, cand):
    """v [B, 16], cand [S] or [B, S] scales -> (index of the least-squares best, codes)"""
    err = torch.full((len(v),), float("inf"), device=v.device); ix = torch.zeros(len(v), dtype=torch.long, device=v.device)
    for j in range(cand.shape[-1]): s = cand[..., j:j + 1]; e = (signed(codes_for(v, s)) * s - v).pow(2).sum(1); m = e < err; err = torch.where(m, e, err); ix = torch.where(m, j, ix)
    s = cand[ix][:, None] if cand.dim() == 1 else cand.gather(1, ix[:, None]); return ix, codes_for(v, s)
def fp4_fit(v):
    """v fp32 [2304, N] -> codes, block scales 1..10, row unit u: v ~ 2 E2M1 * scale * u"""
    n = v.shape[1]; b = v.reshape(-1, 16); best = None; k = torch.arange(1., 11, device=v.device)
    for div in (120., 100., 84.):
        u = v.abs().amax(1).clamp_min(1e-9) / div
        for _ in range(3): i, q = best_scale(b, (2 * u.repeat_interleave(n // 16))[:, None] * k); y = (2 * signed(q) * k[i][:, None]).reshape(ROWS, n); u = (y * v).sum(1) / y.pow(2).sum(1).clamp_min(1e-9)
        e = (y * u[:, None] - v).pow(2).sum(1)
        if best is None: best = [e, q.reshape(ROWS, n), (i + 1).reshape(ROWS, -1), u]
        else: m = e < best[0]; best = [torch.where(m.view(-1, *[1] * (a.dim() - 1)), z, a) for z, a in zip((e, q.reshape(ROWS, n), (i + 1).reshape(ROWS, -1), u), best)]
    return best[1:]
def nv4_fit(v):
    """v fp32 [2304, N] (size up to 127) -> codes, UE4M3 scale bytes: v ~ E2M1 * ue4m3"""
    c = torch.arange(48, 100, device=v.device); i, q = best_scale(v.reshape(-1, 16), ue4m3(c)); return q.reshape(v.shape), c[i].reshape(ROWS, -1)
def int4_error(v):
    """for comparison only: whole numbers -7..7 with a free real scale per 16 weights (searched), relative squared error"""
    b = v.reshape(-1, 16); a = b.abs().amax(1, keepdim=True).clamp_min(1e-9); e = torch.stack([((b / (a * f)).round().clamp(-7, 7) * a * f - b).pow(2).sum(1) for f in torch.linspace(.09, .16, 15, device=v.device)]); return float(e.amin(0).sum() / b.pow(2).sum())

# ---------- from the weights file ----------
def tiles(raw, l, side, e, dev="cpu"): t = raw.tiles(l, side, e); return t.reshape(ROWS, 4 if side == "gu" else 2, -1).to(dev)
def values(raw, l, side, e, dev="cpu"): t = tiles(raw, l, side, e, dev); return tiles_values(t, t.shape[-1] // 18, hyb_table())
def encode(name, t, alpha, n=None):
    """trellis tiles [2304, T, 18 r] of a side + its row sizes -> (bytes in warp order, row sizes fp16 for the kernel). For 3INST the tiles must already be 3INST bits (reencode_3inst.py)"""
    r, N = t.shape[-1] // 18, t.shape[1] * 576
    if name in ("hyb", "inst3"): return stream_warp(t, r, N), alpha
    if name == "w16": return w16_warp(w16_codes(windows(t.reshape(-1, 18 * r), r)).reshape(ROWS, -1)), alpha
    v = tiles_values(t, r, hyb_table())
    if name == "i8": return i8_warp(v), alpha
    if name == "fp4": q, s, u = fp4_fit(v.float()); return fp4_warp(q, s), (alpha.float() * u / 36).half()
    q, s = nv4_fit(v.float()); return nv4_warp(q, s), (alpha.float() / 36).half()
def decode(name, b, n, r=0, live=0):
    """bytes in warp order -> values fp32 [2304, n] in units of the row size (plain PyTorch, no kernel code)"""
    if name in ("hyb", "inst3"): v = tiles_values(stream_tiles(b, r, n), r, hyb_table() if name == "hyb" else inst3_table()).float(); return v / 36 if name == "hyb" else v
    if name == "i8": return i8_plain(b, n).float() / 36
    if name == "w16": return w16_plain(b, n).float() / 36
    if name == "fp4": q, s = fp4_plain(b, n); return 2 * signed(q) * s.repeat_interleave(16, 1)
    if name == "nv4": q, s = nv4_plain(b, n); return signed(q) * ue4m3(s).repeat_interleave(16, 1)
    return tern_plain(b, live, name).float() - 1
def signbits(sg):
    """+-1 [n] -> uint32 [36], bit set = minus"""
    z = torch.zeros(1152, dtype=torch.long); z[:len(sg)] = (sg < 0).long(); return (z.view(36, 32) << torch.arange(32)).sum(1).to(torch.uint32).view(torch.int32)
def dct(n, dev="cpu"): i = torch.arange(n, device=dev, dtype=torch.double); c = torch.cos(math.pi / n * (i + .5)[None] * i[:, None]) * math.sqrt(2 / n); c[0] /= math.sqrt(2); return c

# ---------- kernels ----------
class Gemv:
    """one side of several experts x M vectors. warp=False: the common one-row-per-lane decoder interface (rows() layout), rowb = bytes of a row"""
    def __init__(s, name, N, M=1, r=4, warp=True):
        from .. import nv
        s.nv, s.name, s.N, s.M, s.warp = nv, name, N, M, warp; old = nv.SM
        if name == "nv4": nv.SM = nv.arch().rstrip("af") + "a"              # block-scaled E2M1 products exist only in the card's own target
        try: s.mod = nv.Module("csrc/formats_gemv.cu", dict(FMT=FORMATS[name][0], COLS=N, TOKENS=M, RATE=r if name in ("hyb", "inst3") else 4))
        finally: nv.SM = old
        s.fn = s.mod.fn("warp_gemv" if warp else "simt_gemv"); s.tab = base_words("cuda")
    def launch(s, g, blob, off, scale, x, y, cnt, xs=0, rowb=0):
        g.add(s.fn, (len(off), 18, 1), (256, 1, 1), [blob, off, scale, x, y, s.tab, cnt, s.nv.i32(xs)] + ([] if s.warp else [s.nv.i32(rowb)]))
    def __call__(s, blob, off, scale, x, cnt=None, xs=0, rowb=0):
        y = torch.zeros(len(off), s.M, ROWS, device="cuda"); s.launch(s.nv.Direct(), blob, off, scale, x, y, cnt if cnt is not None else torch.full((len(off),), s.N, dtype=torch.int32, device="cuda"), xs, rowb); return y
def rows(name, t=None, q=None):
    """bytes of one side in file (row) order for the common interface, and bytes per row"""
    if name in ("hyb", "inst3"): return raw8(t), t.shape[1] * t.shape[2]
    if name.startswith("tern"): b = tern_bytes(q, "tern", 20); return raw8(b), b[0].numel()
    r = t.shape[-1] // 18
    if name == "w16": c = w16_codes(windows(t.reshape(-1, 18 * r), r)).reshape(ROWS, -1); return raw8(c.to(torch.int32).to(torch.uint16)), 2 * c.shape[1]
    v = tiles_values(t, r, hyb_table())
    if name == "i8": return raw8(v), v.shape[1]
    a, s, _ = fp4_fit(v.float()); b = torch.cat([nib(a), nib(s)], 1); p = -b.shape[1] % 4; b = torch.nn.functional.pad(b, (0, p)); return raw8(b), b.shape[1]

# ---------- files ----------
def desc(name, live, r, N, off, soff): return [FORMATS[name][0], live, r, N, off & 0x7FFFFFFF, off >> 31, soff, 0]
def save(path, items, meta):
    """items: [((layer, side, expert), name, live, rate, N, blob uint8, row sizes fp16)] -> magic NCFMT001, header length, json header {meta, keys, desc, sha}, then every blob and its row sizes. Written under another name and renamed"""
    path = Path(path); D, K, H, off, so = [], [], [], 0, 0
    for k, name, live, r, N, b, sc in items: D.append(desc(name, live, r, N, off, so)); K.append(list(k)); H.append(hashlib.sha256(raw8(b).cpu().numpy().tobytes() + raw8(sc).cpu().numpy().tobytes()).hexdigest()); off += b.numel(); so += sc.numel()
    h = json.dumps(dict(meta=meta, keys=K, desc=D, sha=H, blob=off, scales=so)).encode(); t = path.with_suffix(path.suffix + ".part")
    with open(t, "wb") as f:
        f.write(b"NCFMT001" + struct.pack("<I", len(h)) + h)
        for i in items: f.write(raw8(i[5]).cpu().numpy().tobytes())
        for i in items: f.write(raw8(i[6]).cpu().numpy().tobytes())
    t.rename(path); return path.stat().st_size
def load(path, check=True):
    """-> dict(meta, keys, desc int32 [n, 8], blob uint8, scales fp16); raises if a piece does not match its sha256"""
    a = np.fromfile(path, np.uint8); assert a[:8].tobytes() == b"NCFMT001", "not one of our format files"; n = struct.unpack("<I", a[8:12].tobytes())[0]; h = json.loads(a[12:12 + n].tobytes()); o = 12 + n; b = a[o:o + h["blob"]]; s = a[o + h["blob"]:]; assert len(s) == 2 * h["scales"], "file cut short"
    D = np.array(h["desc"], np.int64).reshape(-1, 8); O = D[:, 4] + (D[:, 5] << 31); E = np.append(O[1:], h["blob"]); S = np.append(D[1:, 6], h["scales"])
    if check:
        for i, sha in enumerate(h["sha"]):
            if hashlib.sha256(b[O[i]:E[i]].tobytes() + s[2 * D[i, 6]:2 * S[i]].tobytes()).hexdigest() != sha: raise ValueError(f"{path}: piece {h['keys'][i]} is damaged")
    return dict(meta=h["meta"], keys=[tuple(k) for k in h["keys"]], desc=torch.from_numpy(D.astype(np.int32)), offsets=torch.from_numpy(O), blob=torch.from_numpy(b.copy()), scales=torch.from_numpy(s.copy()).view(torch.float16))

def ncut3_items(raw, way="tern"):
    """all 3-level tables of a .ncut3 file (raw = loader.Raw(path)) for save(): level size folded into the row sizes, only live units; live width 0..1152. The kept units are the mask's, their signs come from the seed"""
    from repack_cut import CODE
    for l, e in sorted(raw.tab):
        _, sd, k, u, _ = raw.table_parts(l, e); assert k == 3, "only 3-level tables"; yield (l, "dn", e), way, len(u), 0, 1152, tern_warp(raw.digits(l, e).to(torch.int32), way), (sd.float() * float(CODE[3][0][2])).half()
def hot_items(raw, picked, name, dev="cpu"):
    """both sides of the picked experts for save(); name = "w16" or "i8" (exact), "fp4" or "nv4" (lossy)"""
    for l, e in picked:
        for side, N in (("gu", 2304), ("dn", 1152)): b, a = encode(name, tiles(raw, l, side, e, dev), raw.alpha(l, side)[e].to(dev)); yield (l, side, e), name, N, 0, N, b.cpu(), a.cpu()

# ---------- hot experts ----------
def side_bytes(name, N): return int(ROWS * N * FORMATS[name][1] / 8) + 2 * ROWS
def expert_bytes(name): return side_bytes(name, 2304) + side_bytes(name, 1152)
def calls(lab="results"):
    """calls of every expert per token [24, 128] (sums to 8 x passes per layer): practice counts of the audit (results/phase0_audit.json) when they are there, else the older per-layer counts (stats2_*_0.pt: wiki, reasoning, code, languages)"""
    p = Path(lab) / "phase0_audit.json"; P = json.loads(p.read_text()).get("popularity", {}).get("practice") if p.exists() else None
    if P is not None:
        c = np.array(P["calls"] if isinstance(P, dict) else P, float); assert c.shape == (48, 128); a = np.zeros((24, 128))
        for j in range(48): a[j if j < 6 else 6 + (j - 6) % 12 if j < 42 else j - 24] += 8 * c[j] / c[j].sum()
        return a, "phase0_audit.json practice"
    c = sum((lambda t: (t / t.sum(1, keepdim=True)).numpy())(torch.load(f, weights_only=True)["ct"].double()) for f in sorted(Path(lab).glob("stats2_*_0.pt"))); k = np.where((np.arange(24) >= 6) & (np.arange(24) < 18), 3, 1)[:, None]; return 8 * k * c / c.sum(1, keepdims=True), "stats2_*_0.pt"
def pick(calls, size, budget, gain):
    """hot experts for a memory budget. calls [24, 128] per token, size = extra bytes of a hot copy (number or [24, 128]), gain = microseconds saved per call against the trellis (number or [24, 128]; must come from a measurement).
    -> list of (layer, expert), most saved time per byte first, and the microseconds saved per token. An expert that saves nothing is never picked: if the hot format is not faster the answer is the empty list"""
    g = calls * np.broadcast_to(gain, calls.shape); z = np.broadcast_to(np.asarray(size, float), calls.shape); out, used, won = [], 0., 0.
    for i in np.argsort(-(g / z).ravel(), kind="stable"):
        l, e = divmod(int(i), calls.shape[1])
        if g[l, e] <= 0: break
        if used + z[l, e] <= budget: out.append((l, e)); used += z[l, e]; won += g[l, e]
    return out, won
# microseconds of one expert side, 8 experts in a launch, one token, RTX 5070, tests/bench_formats.py warp (26 Dec 2026): trellis by rate, hot formats at any rate
US = dict(trellis=dict(gu={4: 2.99, 5: 3.01, 6: 3.12, 7: 3.02, 8: 3.06}, dn={4: 1.72, 5: 1.68, 6: 1.66, 7: 1.73, 8: 1.73}), w16=dict(gu=4.64, dn=2.45), i8=dict(gu=8.83, dn=4.43), fp4=dict(gu=4.82, dn=2.51), nv4=dict(gu=5.81, dn=3.32))
def gains(raw, name="w16", us=US):
    """microseconds saved per call of every expert [24, 128] if it is kept in the hot format `name`, from the measured times; negative = the unpacked copy is slower"""
    t = lambda s: np.stack([[us["trellis"][s][int(r)] for r in raw.rates(l, s)] for l in range(24)]) - us[name][s]; return t("gu") + t("dn")
def choose_hot(raw, share, name="w16", us=US, say=print):
    """what --hot-experts SHARE should keep unpacked: at most share x 3,072 experts, only those that save time. -> [(layer, expert)]; says why when nothing is picked"""
    n, _ = calls(BASE.parent); g = gains(raw, name, us); P, won = pick(n, expert_bytes(name), share * n.size * expert_bytes(name), g)
    if P: say(f"hot experts: {len(P)} kept unpacked ({len(P) * expert_bytes(name) / 1e9:.2f} GB), about {won:.0f} us a token saved by the measured times")
    elif share > 0: say(f"hot experts: none kept unpacked. By our measurements an unpacked expert ({FORMATS[name][1]:g} bits a weight) is {-g.max():.1f} to {-g.min():.1f} us slower per call than decoding the packed one: it reads {expert_bytes(name) / 1e6:.1f} MB instead of about 1.3 MB")
    return P
if __name__ == "__main__":
    # python -m cuda_engine.engine.formats hot BUDGET_GB GAIN_US FORMAT OUT.hot  |  tern CUT.ncut3 OUT.tern
    import sys; from .loader import Raw; c, *a = sys.argv[1:]
    if c == "hot":
        n, src = calls(); P, us = pick(n, expert_bytes(a[2]), float(a[0]) * 1e9, float(a[1])); print(f"{len(P)} experts, {sum(n[p] for p in P) / n.sum():.1%} of all calls ({src}), {us:.0f} us a token saved if the gain is right")
        if P: it = list(hot_items(Raw(), P, a[2], "cuda" if torch.cuda.is_available() else "cpu")); print(a[3], save(a[3], it, dict(what="hot experts", format=a[2], calls=src)), "bytes")
    else: it = list(ncut3_items(Raw(a[0]))); print(len(it), "tables", save(a[1], it, dict(what="3-level output tables", source=Path(a[0]).name)), "bytes")
