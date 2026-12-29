"""moe.py : the expert part of every layer (router, 8 of 128 experts, weighted sum) on trellis-coded weights that stay packed in GPU memory.
    moe = MoE(raw, cut=None, hot=None, layers=None, widths=(1, 2, 4, 8))    # raw = loader.Raw(...); cut = unit mask bool [24, 128, 1152]: cut units and emptied experts take no memory and no work
    moe.add(g, j, x, out, m, pick=None)                           # appends the launches of logical layer j to g (nv.Direct() or nv.Graph()); x, out fp32 [m, 2304]
    moe.ids int32 [48, max m, 8], moe.w fp32 [48, max m, 8]       # chosen experts and weights of the last step; moe.vram() = bytes
hot = (code, [expert numbers per stored layer]): these experts are kept unpacked, exactly: code 9 = 4 bits, 10 = 8 bits per weight (csrc/trellis_hyb.cuh).
pick(g, j, sel, sig, ids, w, m) may append a kernel between router and experts. A pick with .ctl (speculator.BudgetPick) is not called for m in widths: moe_topk_budget applies the same rule together with the top 8,
all tokens at once (the separate kernel handles them one after another and cost more than the budget saved at C = 28).
bytes = 2 or 3 digits per activation (default: BYTES below); both come from the same source, the packed weights do not depend on it.
once = widths for which moe_hrot rotates every hidden vector once instead of every SM the ones it needs (measured: 2 % faster at m = 8, slower at 1, 2, 4). Same bits either way.
Tile layout: `interleave` below and the comment in csrc/trellis_hyb.cuh. Kernels: csrc/fused_moe_gemv.cu."""
import ctypes, numpy as np, torch
from cuda.bindings import driver as d
from .. import nv
from . import codebook
E, U, D = 128, 1152, 2304; WORDS = {r: (72 * r + 31) // 32 for r in range(4, 9)} | {9: 36, 10: 72}      # 32-bit words of one lane for one [16 rows][tile]
REGS = "-maxrregcount=%d"                                                             # an SM has 65,536 registers for all threads of a block
SMS = 46                                                                              # used only without a GPU; the real number is asked from the driver
BYTES = 3                                                                             # bytes per activation in every product of new MoE objects: 3 (24-bit fixed point) or 2 (16-bit: faster, relative error 6e-5 instead of about 1e-6)
PIECE_BYTES = None                                                                    # the same for prompt pieces (more than 16 tokens); None = BYTES
MANY = {3: ((48, 1, 16, 128, 2),) * 2, 2: ((64, 1, 16, 128, 2),) * 2}      # regime 2, gate and up side, output side: users per decoded tile, halves of a tile, warps per block, registers, copies of the decoder's table
def layer(j): return j if j < 6 else 6 + (j - 6) % 12 if j < 42 else j - 24
def interleave(b):
    """tiles as in the file, uint8 [16 n rows, T, 18 r] in mma row order -> uint8 [n, T, 128 W]: 32 lanes, words 0..3 of all lanes, then 4..7, ..."""
    R, T, s = b.shape; r = s // 18; n = R // 16; W = WORDS[r]; k = torch.stack([b >> 4, b & 15], -1).reshape(n, 2, 8, T, 4, 9 * r)                       # nibbles: block, row pair, group, tile, lane of the group, 36 steps
    k = k.permute(0, 3, 2, 4, 1, 5).reshape(n, T, 32, 18 * r); k = torch.cat([k, k.new_zeros(n, T, 32, 8 * W - 18 * r)], -1).view(n, T, 32, W, 4, 2)
    w = (k[..., 0] << 4 | k[..., 1]).flip(-1)                                                                                                              # bytes of a word, lowest first
    return torch.cat([w[:, :, :, i:i + 4].reshape(n, T, -1) for i in range(0, W, 4)], -1)
def trits(d):
    """3-level table, digits uint8 [2304, n] in {0, 1, 2} -> uint8 [144 blocks of 16 rows, 256 nw], nw = ceil(n / 80): columns in runs of 560 (7 words a lane), inside a run lane q of a group owns 20 x words columns; byte = ceil(256 v / 243)"""
    n = d.shape[1]; nw = -(-n // 80); d = torch.cat([d, d.new_ones(D, 80 * nw - n)], 1).view(144, 2, 8, 80 * nw); out = []
    for a in range(0, nw, 7):
        f = min(7, nw - a); x = d[..., 80 * a:80 * (a + f)].reshape(144, 2, 8, 4, f, 5, 4).flip(-1).permute(0, 4, 1, 2, 3, 6, 5).int(); v = (x * torch.tensor([81, 27, 9, 3, 1], device=d.device)).sum(-1); out.append(((v * 256 + 242) // 243).to(torch.uint8).reshape(144, -1))
    return torch.cat(out, 1)
def unpack(b, base, code):
    """trellis tiles uint8 [16 n rows, T, 18 r] -> the exact hot formats, same block layout: code 9 = 16 bits per step (window after its hash), 10 = 4 signed bytes per step"""
    R, T, s = b.shape; r = s // 18; n = R // 16; b = b.reshape(-1, s); i = torch.arange(144 * r, device=b.device); sym = (((b[:, i >> 3] >> (7 - (i & 7))) & 1).view(-1, 144, r).int() << torch.arange(r - 1, -1, -1, device=b.device)).sum(-1); k = -(-16 // r)
    x = torch.cat([sym[:, -k:], sym], 1); w = sum(x[:, k - q:k - q + 144] << (r * q) for q in range(k)) & 0xFFFF; w = w ^ (w >> 8); w = (w * 0x88B5) & 0xFFFF; w = w ^ (w >> 7); w = (w * 0xDB2D) & 0xFFFF
    w = w.view(n, 2, 8, T, 4, 36).permute(0, 3, 2, 4, 1, 5).reshape(n, T, 32, 72)                                                                         # block, tile, lane, its 2 x 36 steps
    if code == 9: o = (w[..., ::2] << 16 | w[..., 1::2]).to(torch.uint32 if w.dtype == torch.int64 else torch.int32)
    else: o = torch.from_numpy(codebook.table(base.cpu().numpy().astype(np.int64))[:, ::-1].astype(np.int8).copy()).to(b.device)[UNMIX.to(b.device)[w.long()]].view(torch.int32)[..., 0]
    o = o.contiguous().view(torch.uint8).view(n, T, 32, WORDS[code], 4); return torch.cat([o[:, :, :, i:i + 4].reshape(n, T, -1) for i in range(0, WORDS[code], 4)], -1)
def _unmix():
    s = np.arange(65536); w = s ^ (s >> 8); w = (w * 0x88B5) & 0xFFFF; w ^= w >> 7; w = (w * 0xDB2D) & 0xFFFF; o = np.empty(65536, np.int64); o[w] = s; return torch.from_numpy(o)
UNMIX = _unmix()                                                                                                                                          # hashed window -> window
def table(base, lookup=0):
    """base int8 [1024, 4] -> what the kernel looks up: 0, 1: {g, -g} as 8 bytes; 2: all 65,536 windows as 4 bytes, order reversed (the plan's full table in 8 bits)"""
    b = base.cpu().numpy().astype(np.int64); full = codebook.table(b)
    v = full[:, ::-1] if lookup == 2 else np.concatenate([b, -b], 1); return torch.from_numpy(v.astype(np.int8).copy())
def router_layout(q, sc):
    """router bytes uint8 [128, 2304] (weight = (q - 127) x size) -> int8 in mma order [8 sets of 16 experts, 72, 32 lanes, 16 bytes], byte order reversed in groups of 4; sizes fp16 [128, 36] -> [36, 128]"""
    assert int(q.max()) < 255, "a router byte of 255 does not fit a signed byte"
    return (q.to(torch.int16) - 127).to(torch.int8).view(8, 2, 8, 72, 4, 2, 4).permute(0, 3, 2, 4, 5, 1, 6).flip(-1), sc.T
def pairs(m, sms):
    """most (token, expert) pairs one SM can meet in moe_dn, for any choice of experts"""
    return max(min((-(-u // sms) + 1) * m, -(-u // sms) + 1 + 8 * m - u) for u in range(8, 8 * m + 1))
def shared_bytes(mod, fn, name):
    """size of a kernel's dynamic shared memory: read from the module's constant `name`; the kernel is allowed to use more than 48 KB"""
    a, n = nv.ck(d.cuModuleGetGlobal(mod.h, name.encode())); b = bytearray(4); nv.ck(d.cuMemcpyDtoH(b, a, 4)); v = int.from_bytes(b, "little"); nv.ck(d.cuFuncSetAttribute(fn.h, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, v)); return v
class Mat(ctypes.Structure):
    """the 9 x 9 matrix of a rotation as a kernel argument by value (Mat in fused_moe_gemv.cu)"""
    _fields_ = [("m", ctypes.c_float * 81)]
    def __init__(s, O): super().__init__((ctypes.c_float * 81)(*O.flatten().tolist()))
class MoE:
    def __init__(s, raw, cut=None, hot=None, layers=None, widths=(1, 2, 4, 8), many=0, warps=26, copies=None, once=(8, 16), lookup=0, many_how=None, straight=False, index=False, bytes=None, piece_bytes=None, dev="cuda"):
        s.bytes = by = bytes or BYTES; s.piece_bytes = pb = piece_bytes or PIECE_BYTES or by; s.how = many_how or MANY[pb]; assert by in (2, 3) and pb in (2, 3)
        widths = tuple(widths) + ((16,) if many >= 16 and 16 not in widths else ())                       # up to 16 tokens the per-token path is the faster one
        s.hot, s.once, s.base = hot, once, raw.native("lut", "exp_lut_i8"); s.dev, s.warps, s.many, s.mmax = dev, warps, many, max(*widths, many); s.widths = tuple(widths); s.sms = torch.cuda.get_device_properties(0).multi_processor_count; s.L = {}; P = lambda x: x.contiguous().to(dev)
        lev = getattr(raw, "levels", None); tern = lev is not None and bool((lev > 0).any()); extra = dict(HOT=hot[0]) if hot else {}
        if tern: assert set(np.unique(lev)) <= {0, 3}, "only output tables with 3 levels are supported"; extra["TERN"] = f"{float(raw.sidefile['ternary'][3][2]):.9g}f"
        # up to 16 tokens (steps): released-4's kernel file, unchanged and with its settings, so that the compiled files and the bits are the released ones. Its router adds in floating point and reads its own copy of the table
        s.mod = {m: nv.Module("csrc/fused_moe_step.cu", dict(WIDTH=m, BYTES=by, COPIES=(copies or 4) if m <= (4 if by == 3 else 8) else 1, LOOKUP=lookup, PAIRS=min(pairs(m, s.sms), 22 if by == 3 else 24), **(dict(ROTATED=1) if m in once else {}), **extra), (REGS % (65536 // (32 * warps) // 8 * 8),)) for m in widths}; s.fn = {(m, f): s.mod[m].fn(f) for m in widths for f in ("moe_score", "moe_topk", "moe_gu", "moe_dn", "moe_hrot", "moe_sum", "moe_topk_budget")}
        s.sh = {(m, f): shared_bytes(s.mod[m], s.fn[m, f], "ONE_BYTES") for m in widths for f in ("moe_gu", "moe_dn")}; line = 1
        if many:                                                                                          # s.sums: the decoder's table has 4 bytes an entry (TABLE4 in trellis_hyb.cuh), the products need the digit sums of their inputs
            how = ((48 if pb == 3 else 64, 1, 16, 128, 1),) * 2 if tern else s.how; s.sums = not tern and not lookup; s.big = []; s.part_threads = [32 * h[2] for h in how]; line = how[1][0] // 8
            for side, (chunk, halves, part, regs, cp) in enumerate(how):
                q = nv.Module("csrc/fused_moe_gemv.cu", dict(GROUPED=1, BYTES=pb, LOOKUP=lookup, COPIES=cp, CHUNK=chunk, HALVES=halves, PART=part, INDEX=int(index), TABLE4=int(s.sums), **({} if tern or straight else dict(STRAIGHT=0)), **extra), (REGS % regs, *(() if tern else ("-fmad=false",)))); s.big.append(q)
                for f, size in ((("moe_gemm_dn", "STRAIGHT_BYTES"), ("moe_hrot", None)) if side else (("moe_gemm_gu", "GEMM_BYTES"), ("moe_score", "SCORE_BYTES"), ("moe_turn", None), ("moe_topk", None), ("moe_group", None), ("moe_sum", None))):
                    s.fn[0, f] = q.fn(f)
                    if size: s.sh[0, f] = shared_bytes(q, s.fn[0, f], size)
        s.lut = P(table(raw.native("lut", "exp_lut_i8"), lookup)); bias = raw.bias.float().clone() if torch.is_tensor(raw.bias) else torch.stack(list(raw.bias)).float()
        for l in range(24) if layers is None else layers:
            q, sc = raw.q8(f"layers.{l}.mlp.gate.weight"); L = s.L[l] = dict(step_q=P(q), step_sc=P(sc)); L["q"], L["sc"] = map(P, router_layout(q, sc)) if many else (L["step_q"][:0], L["step_sc"][:0]); keep = None if cut is None else cut[l]
            if getattr(raw, "mask", None) is not None: k = torch.from_numpy(raw.mask[l]); keep = k if keep is None else k & keep
            for side in ("gu", "dn"):
                sign, O = raw.rot(side, l); L[side + "_rot"] = P(sign.to(torch.int8)), P(O.float()); L[side] = s._side(raw, l, side, keep)
            if keep is not None: bias[l, ~keep.any(1)] -= 1e6                          # an expert without units must never be chosen
            L["bias"] = P(bias[l])
        n = s.mmax; f = lambda *a, t=torch.float32: torch.zeros(a, dtype=t, device=dev)
        s.ids, s.w = f(48, n, 8, t=torch.int32), f(48, n, 8); s.sel, s.sig, s.xd, s.xs, s.hid, s.part = f(n, E), f(n, E), f(n, 576 * by, t=torch.int32), f(n), f(8 * n, U), f(8 * n, D); s.groups, s.list, s.at, s.hd, s.hs, s.xz, s.hz = f(388, t=torch.int32), f(8 * many, t=torch.int32), f(8 * many, t=torch.int32), f(8 * n + (8 * (112 + line) if many else 0), 288 * by, t=torch.int32), f(8 * n), f(many, by, t=torch.int32), f(8 * many, by, t=torch.int32)      # 112: sets of 8 that are not full, 7 / 8 of one for every expert; line: a group reads up to its compiled size
    def _side(s, raw, l, side, keep):
        """one side of a layer -> Side table int32 [128, 4], packed tiles, row sizes in mma row order, gu: unit numbers of cut experts, dn: rows of 36 words: their kept units as bits (cut units must not be read from an older step), or 16 rows with the unit list of a 3-level table"""
        rates = raw.rates(l, side).tolist(); al = raw.alpha(l, side); T = 4 if side == "gu" else 2; meta, body, sizes, live = [], [], [], []; at = na = nl = 0
        for e in range(E):
            u = torch.arange(U) if keep is None else keep[e].nonzero().flatten(); cut = len(u) < U
            if side == "gu": n = -(-len(u) // 8); u = torch.cat([u, torch.full((8 * n - len(u),), 65535)]); rows = torch.stack([u.view(n, 8), torch.where(u < U, u + U, u).view(n, 8)], 1).flatten()
            else: n = 144 if len(u) else 0; rows = torch.arange(16 * n)
            warm = s.hot is not None and e in s.hot[1][l]; meta.append((at, (s.hot[0] if warm else rates[e]) | n << 8, na, nl if cut else -1))
            if not n: continue
            if side == "dn" and getattr(raw, "levels", None) is not None and raw.levels[l, e] > 0:
                _, sd, _, k, sg = raw.table_parts(l, e); assert keep is None or torch.equal(k, u), "a second mask on top of a 3-level table is not possible: its DCT is over all kept units"
                body.append(trits(raw.digits(l, e).to(s.dev)).flatten()); sizes.append(sd.clone()); z = torch.zeros(U, dtype=torch.int64); z[:len(k)] = k | (sg < 0).long() << 15; live.append(z[::2] | z[1::2] << 16)
                meta[-1] = (at, 11 | n << 8 | len(k) << 16, na, nl); nl += 16; at += body[-1].numel() // 128; na += 16 * n; continue
            have = raw.rows(l, side, e); where = torch.full((65536,), -1); where[have] = torch.arange(len(have)); i = where[rows]; b = raw.tiles(l, side, e).to(s.dev)[i.clamp(min=0).to(s.dev)]
            b[(i < 0).to(s.dev)] = 0; a = al[e][rows.clamp(max=D - 1)].clone(); a[i < 0] = 0; body.append((unpack(b, s.base, s.hot[0]) if warm else interleave(b)).flatten()); sizes.append(a); at += body[-1].numel() // 128; na += 16 * n
            if cut and side == "gu": live.append(u); nl += len(u)
            if cut and side == "dn": k = torch.zeros(U, dtype=torch.int64); k[u] = 1; live.append((k.view(36, 32) << torch.arange(32)).sum(1)); nl += 1
        c = lambda x, t: (torch.cat(x) if x else torch.zeros(1)).to(t).to(s.dev); return torch.tensor(meta, dtype=torch.int32, device=s.dev), c(body, torch.uint8), c(sizes, torch.half), c(live, torch.int64).to(torch.uint16 if side == "gu" else torch.uint32)
    def vram(s):
        t = [x for L in s.L.values() for v in L.values() for x in (v if isinstance(v, tuple) else (v,))]
        return sum(x.numel() * x.element_size() for x in t + [s.lut, s.ids, s.w, s.sel, s.sig, s.xd, s.xs, s.hid, s.part, s.groups, s.list, s.at, s.hd, s.hs, s.xz, s.hz])
    def add(s, g, j, x, out, m, pick=None):
        if m not in s.widths: return s._many(g, j, x, out, m, pick)
        L = s.L[layer(j)]; F = lambda n: s.fn[m, n]; ids, w = s.ids[j], s.w[j]; big = ((s.sms, 1, 1), (32 * s.warps, 1, 1)); (sg, Og), (sd, Od), (Sg, Tg, ag, lv), (Sd, Td, ad, kd) = L["gu_rot"], L["dn_rot"], L["gu"], L["dn"]
        g.add(F("moe_score"), (9 * m, 1, 1), (512, 1, 1), [x, L["step_q"], L["step_sc"], L["bias"], sg, Og, s.sel, s.sig, s.xd, s.xs])
        ctl = getattr(pick, "ctl", None)
        if ctl is not None: g.add(F("moe_topk_budget"), (1, 1, 1), (1024, 1, 1), [s.sel, s.sig, ctl, ids, w])
        else:
            g.add(F("moe_topk"), (m, 1, 1), (128, 1, 1), [s.sel, s.sig, ids, w])
            if pick: pick(g, j, s.sel, s.sig, ids, w, m)
        g.add(F("moe_gu"), *big, [ids, Sg, Tg, ag, lv, s.lut, s.xd, s.xs, s.hid], s.sh[m, "moe_gu"])
        if m in s.once: g.add(F("moe_hrot"), (2 * m, 1, 1), (288, 1, 1), [ids, Sd, kd, sd, Od, s.hid, s.hd, s.hs])
        g.add(F("moe_dn"), *big, [ids, w, Sd, Td, ad, kd, s.lut, sd, Od, s.hid, s.hd, s.hs, s.part], s.sh[m, "moe_dn"]); g.add(F("moe_sum"), (9 * m, 1, 1), (256, 1, 1), [ids, Sd, s.part, out])
    def _many(s, g, j, x, out, m, pick):
        """regime 2: any m up to `many`, grouped by expert"""
        assert 0 < m <= s.many, (m, "tokens: not in widths and more than `many`"); L = s.L[layer(j)]; F = lambda n: s.fn[0, n]; ids, w = s.ids[j], s.w[j]; big = [((s.sms, 1, 1), (n, 1, 1)) for n in s.part_threads]; (sg, Og), (sd, Od), (Sg, Tg, ag, lv), (Sd, Td, ad, kd) = L["gu_rot"], L["dn_rot"], L["gu"], L["dn"]; xz, hz = ([s.xz], [s.hz]) if s.sums else ([], [])
        g.add(F("moe_score"), (-(-m // 8), 1, 1), (512, 1, 1), [x, nv.i32(m), L["q"], L["sc"], L["bias"], s.sel, s.sig], s.sh[0, "moe_score"]); g.add(F("moe_turn"), (m, 1, 1), (512, 1, 1), [x, sg, Mat(Og), s.xd, s.xs, *xz]); g.add(F("moe_topk"), (m, 1, 1), (128, 1, 1), [s.sel, s.sig, ids, w])
        if pick: pick(g, j, s.sel, s.sig, ids, w, m)
        g.add(F("moe_group"), (1, 1, 1), (1024, 1, 1), [ids, nv.i32(m), s.groups, s.list, s.at]); g.add(F("moe_gemm_gu"), *big[0], [Sg, Tg, ag, lv, s.lut, s.groups, s.list, s.xd, s.xs, s.hid, *xz], s.sh[0, "moe_gemm_gu"])
        g.add(F("moe_hrot"), (4 * m, 1, 1), (288, 1, 1), [ids, Sd, kd, sd, Mat(Od), s.hid, s.hd, s.hs, s.groups, s.at, *hz]); g.add(F("moe_gemm_dn"), *big[1], [Sd, Td, ad, s.lut, s.groups, s.list, s.hd, s.hs, w, s.part, *hz], s.sh[0, "moe_gemm_dn"]); g.add(F("moe_sum"), (9 * m, 1, 1), (256, 1, 1), [ids, Sd, s.part, out])
