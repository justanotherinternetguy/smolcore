"""test_part.py : does every step fit into the buffers that its attention kernels write partial sums to (kv_cache.py, part and cnt)? On the processor: nothing is launched, the farthest place of every step is calculated.
python -m cuda_engine.tests.test_part     last line PART-OK, or exit 1
The real KV object makes its buffers (without memory: device "meta", only their sizes count) and records its launches (grid and defines), the real Model._groups splits the steps. Only the place itself is written down here a second time, from the line `float* P = part + ...` of the two kernels; the test stops if that line has changed.
Why: released-4 has room for 3 groups of 16 rows with 1, 2 or 3 chats. With 2 or 3 places a step of 2 chats that each bring 6 tokens or more has 4, and the last one lies behind the buffer (found by kv, 27 Dec 2026)."""
import sys, types
from pathlib import Path
import torch
from cuda_engine.tests.test_serve import check, real, BAD
CSRC = Path(__file__).parents[1] / "csrc"; D = 128


def splits(n, k, top=16):
    """all ways to give at most n tokens to 1..k chats, longest first"""
    for a in range(min(n, top), 0, -1):
        yield (a,)
        if k > 1: yield from ((a, *r) for r in splits(n - a, k - 1, a))


def main():
    M, K, nv = real(); step, exact = ((CSRC / f).read_text() for f in ("kv_attention.cu", "kv_attention_fp32.cu"))
    check("the kernels write where this test thinks", "float* P = part + (size_t)((g * NKV + h) * 16) * CHUNKS * (D + 2);" in step and "live = min(16, 3 * R.n - f); if (live <= 0) return;" in step and "float* P = part + (size_t)((g * NKV + h) * NH) * CHUNKS * (D + 2);" in exact)
    for kind in ("steps", "exact steps"):
        for slots in range(1, 17):
            kv = K.KV(torch.zeros(24, 16, 1024), max_ctx=1024, slots=slots, exact=kind != "steps", dev="meta"); kv._fn = lambda file, name, **d: (file, d); kv._near = lambda j, d: None; e = M.Model.__new__(M.Model); e.widths = [1, 2, 4, 8, 16]; e.chats = slots; e.kv = kv; seen = {}; far = (0, None); most = 0; steps = 0
            def launch(m, c, j):
                """(groups a chat, rows a group, blocks that share) of the launch that add_attend records"""
                if (m, c, j) not in seen:
                    L = []; kv.add_attend(types.SimpleNamespace(add=lambda f, grid, block, args, *a: L.append((f, grid))), j, *[None] * 5, None, m, c); ((file, d), (G, C, h)), = L; assert h == 8 and G == d["GP"] * c and C == d["CHUNKS"]; seen[m, c, j] = d["GP"], 16 if file == "kv_attention" else 3 * d["QT"], C
                return seen[m, c, j]
            for n in splits(16, slots):
                steps += 1
                for idx, w, m in e._groups([(i, [0] * t) for i, t in enumerate(n)]):
                    for j in (0, 5):                                                                         # a sliding layer and a full one
                        GP, rows, C = launch(m, m // w, j)
                        for a, i in enumerate(idx):
                            f = min(GP - 1, (3 * n[i] - 1) // rows) if rows == 16 else GP - 1; live = min(rows, 3 * n[i] - f * rows) if rows == 16 else rows; g = a * GP + f                                                # the last group of this chat that has a row
                            end = (((g * 8 + 7) * rows) * C + (live - 1) * C + C) * (D + 2); far = max(far, (end, n)); most = max(most, g * 8 + 8)
            check(f"{kind}, {slots} places: every step stays inside", far[0] <= kv.part.numel() and most <= kv.cnt.numel(), f"{steps} steps, farthest {far[0]:,} of {kv.part.numel():,} numbers, chats with {far[1]} tokens" + (f": {(far[0] - kv.part.numel()) * 4 / 1e6:.1f} MB behind the end" if far[0] > kv.part.numel() else ""))
    print("PART-OK" if not BAD else f"FAILED {len(BAD)}"); sys.exit(bool(BAD))


if __name__ == "__main__": main()
