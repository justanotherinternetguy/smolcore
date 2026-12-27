"""codebook.py : the 65,536 x 4 weight table of the trellis code, computed instead of stored.
Found on 26 Dec 2026 by analysing the values the weights decode to (no program was opened up). For a 16-bit window s:
  h = hash16_xm2(s)                     public-domain mixer (C. Wellons, hash-prospector); a one-to-one map of 16 bits
  g = base[h & 1023]                    four signed whole numbers, -127..127
  out[k] = g[(k + (h >> 14)) & 3]       rotated by the top two bits; packed as int8x4 this is a rotate-right by 8 * (h >> 14) bits
  out[k] = -out[k] if (h >> (10 + k)) & 1                  weight = out[k] / 36 * alpha[row]
The base table itself is also in the weights file: `lut::exp_lut_i8` (experts, equal to the one found by analysis in all 1,024 rows) and `lut::vocab_lut_i8` (another table, for the trellis tails of embed and head). engine/loader.py reads both from there: Raw.cb.
So 4 KB (or 8 KB as fp16) replaces the 512 KB table. python -m cuda_engine.engine.codebook FULL_TABLE.pt OUT.pt checks every entry."""
import sys, numpy as np
SCALE = 1 / 36
def mix(s): s = s ^ (s >> 8); s = (s * 0x88B5) & 0xFFFF; s = s ^ (s >> 7); s = (s * 0xDB2D) & 0xFFFF; return s ^ (s >> 9)
def base(full): h = np.empty_like(full); h[mix(np.arange(65536))] = full; return h[:1024]                     # rotation 0, no sign flips
def table(b):
    h = mix(np.arange(65536)); k = np.arange(4)[None]; v = np.take_along_axis(b[h & 1023], (k + (h >> 14)[:, None]) & 3, 1); return np.where((h[:, None] >> (10 + k)) & 1, -v, v)
if __name__ == "__main__":
    import torch; c = torch.load(sys.argv[1]); c = (c["cb"] if isinstance(c, dict) else c).numpy(); full = np.rint(c * 36).astype(np.int64); err = float(abs(full / 36 - c).max()); b = base(full); bad = int((table(b) != full).sum())
    print("entries that differ:", bad, "of", full.size, "| whole numbers / 36 up to", err); assert bad == 0 and err < 1e-6; torch.save(torch.tensor(b, dtype=torch.int8), sys.argv[2]); print("CODEBOOK-OK")
