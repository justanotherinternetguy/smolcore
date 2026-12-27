# Status (core)
- 00:34 UTC step 1 done: `engine/loader.py` + `results/ncore_side.pt` (on gpu2) decode every tensor. Check: `python -m cuda_engine.tests.test_loader`.
- 01:29 UTC step 2: `engine/ref.py` IS the reference model, as far as the reference can tell (tests/test_ref.py, REF-TEST-OK). KL to the reference engine on 4 texts: 2.4e-3, 5.5e-4, 1.0e-2, 1.9e-3; the reference against ITSELF (same texts packed together instead of alone): 2.5e-3, 5.7e-4, 8.9e-3, 2.7e-3; ref.py with only its weights rounded to bf16 against ref.py: 1.8e-3, 3.4e-4, 4.6e-3.
  **What this means for every part:** the loop amplifies rounding. bf16 weights alone (relative error 1.7e-3) move the final state by 3-7 %. A part that is off by 1e-3 is NOT invisible: keep weights exact and states in fp32, and compare with ref.py / golden, never with the reference engine, whose own noise is 5e-4 to 9e-3.
- 01:20 UTC step 3: `results/ncore_golden/` complete, 1.7 GB: p0, p1, p2 = 40, 39, 75 tokens, p3 = 1,500 tokens (last 32 rows, K and V). Made on the CPU in fp32. Use `golden.load(j, name, p)` of tests/golden.py.
- 01:47 UTC step 4: `engine/model.py` runs with all parts. Tests: `tests/test_model.py`, `tests/test_widths.py`, `tests/test_release.py`; `... test_model parts` compares every buffer of every layer with the golden values.

# The weights file, exactly
Method for every fact below: header fields + the numbers in the file fitted to the values that the reference engine returns when it runs (`load_packed_weights`, `rot_apply` of the identity matrix). What of the other engine was used for this file and the loader, checked against the log of all commands on 26 Dec: its functions `load_packed_weights`, `rot_apply`, `Neutrino2ForgeModel` and its tokenizer were called as a running program; the names, types and shapes of the fields in the objects that `load_packed_weights` returned were listed (`vars()` of the results), and a few layer names were tried in `rot_apply`. How to call these functions was known from this lab's older scripts. None of the package's Python files was read, no `dir()`, `help()` or `inspect` was used on its modules, and no compiled file was opened. `python` names are those of `loader.Raw`.

## 1. Container
44 bytes (bytes 8..11 = length n of the packed header, uint32), then n bytes zlib(JSON), data from byte `header_bytes` (272,736) in the order of `entries` = [[scope, name, kind, ...], bytes, sha256]. Constants have 0 bytes and their value in the header. `raw.native(scope, name)` gives any entry as a view.

## 2. Rotation (experts, attention, embed, head)
Stored matrix `S = W Q`, so **`W x = S y` with `y = Q^T x`**, and `W = S Q^T`. Q = diag(sign) (O kron H_h) / sqrt(h), n = b h, H_h = Sylvester Hadamard matrix (H[i,j] = (-1)^popcount(i & j)). In steps, for an input x [n] (`loader.rotate`):
1. `x1[i] = sign[i] x[i]`
2. every block of h neighbours: `x2[a h + k] = sum_j x1[a h + j] H[j,k] / sqrt(h)` (fast Hadamard transform)
3. mix the blocks: `y[c h + k] = sum_a O[a, c] x2[a h + k]`  (**O transposed**: the sum runs over the FIRST index of O)

| kind (`raw.rot(kind, l)`) | used by | n | b x b | h | how many |
|---|---|---|---|---|---|
| gu | expert gate and up | 2304 | 9 x 9 | 256 | one per layer |
| dn | expert output | 1152 | 9 x 9 | 128 | one per layer |
| attn | q, k, v, o_gate, relative states: **the same one for all five** | 2304 | 9 x 9 | 256 | one per layer |
| o | o_proj input | 3072 | 3 x 3 | 1024 | one per layer |
| embed, head | vocabulary rows | 2304 | 9 x 9 | 256 | one each |

Only inputs are rotated, never outputs. All of these differ from each other and from layer to layer. Signs and O are not in the file: `results/ncore_side.pt` {kind: sign int8 [24, n], O fp32 [24, b, b]}. Found by giving the reference the identity matrix; Q rebuilt from sign and O differs from it by less than 1e-6. The logits need `head_row . x` = `stored_row . (Q_head^T x)`: rotate the final state once. An embedding row must be un-rotated: `w = stored_row Q_embed^T` (`loader.unrotate_rows`: O first with the sum over its SECOND index, then Hadamard, then signs), or multiplied by the embed norm afterwards.

## 3. Experts (scope L00..L23, side gu / dn)
- `rates` int8 [128] = r (4..8). `p_r{r}` uint8 [lines, 18 r], one line per tile, experts of that rate in rising order, each [2304 rows][4 tiles for gu, 2 for dn]. The five arrays lie one after the other: `raw.packed(l, side)` = (bytes, offset of each expert, bytes per row).
- Tile = 144 steps, r bits each, most significant bit first (bit 7 of byte 0 first). Window t = last 16 bits up to and including step t; before step 0 stand the last bits of the same tile. 4 weights per window: table `lut::exp_lut_i8` int8 [1024, 4] (in the file, equal to `results/ncore_codebook.pt`) with the rule in `engine/codebook.py`, times 1/36.
- true row value = weight / 36 x `alpha[e, row]` (fp16). gu rows 0..1151 = gate of unit u, 1152..2303 = up of unit u.

## 4. Attention (scope L{l}.self_attn.X, `raw.nf(l, key)`, key q k v o gate rel)
`S[row, col] = lev[code] x sc[row, col // g]`, no zero point. sc fp16.

| matrix | shape [out, in] | bits | group g | low-rank part |
|---|---|---|---|---|
| q_proj.linear | 3072 x 2304 | 4 | 128 | layers 6..17, rank 32 |
| k_proj.linear, v_proj.linear | 1024 x 2304 | 4; **layers 6..17: 5** | 128; **layers 6..17: 64** | - |
| o_proj.linear | 2304 x 3072 | 4 | 128 | layers 6..17, rank 32 |
| o_proj.gate_proj | 3072 x 2304 | 4 | 128 | - |
| relative_position_bias.linear | 384 x 2304 | 4 | 128 | - |

- Bit order: **least significant first**. 4 bit: column 2i in the low nibble of byte i, 2i+1 in the high nibble. 5 bit (and 3 bit): code c of a row starts at bit c x bits of the row, bit 0 = lowest bit of byte 0. Rows are whole bytes (1152, 1440).
- Low-rank part: `W = S Q^T + eora_A eora_B`, so **eora_B acts on the plain, un-rotated input**: `out = S (Q^T x) + A (B x)`. fp16.
- Levels (`sidefile["nf"][bits]`, least squares over all codes, own error about 3e-6; symmetric, rising with the code; within 9e-6 (3 and 4 bit) and 1.3e-3 (5 bit) of the best possible levels for a normal distribution):
  - 3 bit: +-0.245093 0.756004 1.343906 2.151942
  - 4 bit: +-0.128395 0.388047 0.656757 0.942338 1.256226 1.618041 2.069012 2.732581
  - 5 bit: +-0.065981 0.198322 0.331823 0.467311 0.605699 0.748040 0.895594 1.049915 1.213017 1.387611 1.577532 1.788542 2.030022 2.318981 2.692275 3.261752

## 5. Vocabulary (`embed::vocab_v51`, `head::vocab_v51`, `raw.vocab(which)`)
Order in the blob, no padding:
| part | embed | head |
|---|---|---|
| tier of tokens 0..199,999: 2 bits each, lowest bits first; 0 = 4 bit, 1 = 3 bit, 2 = trellis | 50,000 bytes | 50,000 |
| q4: 1,152 bytes a row | 16,384 rows | 32,768 |
| s4: fp16 [rows, 18] | | |
| q3: 864 bytes a row | 32,768 rows | 65,536 |
| s3: fp16 [rows, 18] | | |
| tail: 4 tiles of 18 r bytes a row | 150,848 rows, r = 7 | 101,696, r = 8 |
| alpha: fp16 [rows], one size a row | | |
| tokens 200,000..200,057: **bf16** [58, 2304], NOT rotated | | |

Inside a tier the tokens stand in rising order (`rank`). Codes, levels and scales as in section 4 with g = 128. The tail uses the same trellis rule as the experts but **its own table `lut::vocab_lut_i8`**, also / 36. `head_tier1` of the reference = the head's 4-bit tokens followed by the 58 special ones. After the embedding row comes `embed_tokens.embed_norm` (RMS norm with weight).

## 6. Small tensors (scope side, `raw.side(name)`)
`native`: raw bf16 or fp32. `q8_g64` (router `layers.l.mlp.gate.weight`, `*_message_gate.*`): uint8 codes [rows, cols], then fp16 [rows, cols / 64]; **value = (code - 127) x scale**, not rotated. Router bias: `bias::e_score_correction_bias` fp32 [24, 128].

## 7. Cuts
`.ncut3` (repack2.py): `raw.mask` [24, 128, 1152], `raw.levels` [24, 128]. gu keeps only rows of kept units (`raw.rows(l, "gu", e)` = their row numbers, order: gates, then ups); dn only experts with units and level 0. Tables with level k > 0: `raw.table_parts(l, e)`; decoded: `raw.table(l, e)` = ((lev[digit] x row size) @ C) x signs, C[i, j] = cos(pi/n (j + .5) i) sqrt(2/n), row 0 / sqrt 2, n = kept units; these tables are NOT rotated by Q_dn. Experts without units: their router score must never win (bias - 1e6). Files on gpu2: models/x8_377.ncut3, x7_377.ncut3, x8_300.ncut3. Plain masks: `loader.load_mask(path)`.

# Differences to DESIGN.md / the plan
k and v of layers 6..17 are 5-bit with groups of 64; `lm_head` is not a plain 4-bit matrix: 32,768 + 58 rows at 4 bit / bf16, 65,536 at 3 bit, 101,696 at 2 bit trellis, 157 MB in all (the plan says 201,024 rows at 4 bit, 232 MB).
