# Checklist: every item of cuda_engine_plan.md
smolcore (until 26 Dec 2026: NCore) is not a strict two-team clean room: no code of Fermion's that we know of is in the engine, but its authors could read earlier notes about their package, some names and behaviour came from their Python files, and one file of tables was made by calling their engine (all listed in PROVENANCE.md).
Status words: **done and tested** (a named test passed and its output was read) | **done, not tested** | **partly** | **not done** | **replaced** (with the reason). `python -m cuda_engine.tests.run_all --table` compares this column with the last test results.
Baselines for one chat are Fermion's 0.3.36 at 109 tokens/s plain and 131 with its helper (results/guess36.jsonl). The plan's 94 is their older engine.

## State of 26 Dec 2026, 21:00 UTC (read this first)
The status column below is the state of 26 Dec, 05:40 UTC, before the first release. Rows that say "not done" for the experts, the attention, the head, the 16-bit history and the helper are out of date: these parts are in released-1 and released-2 (tests in RELEASE_RULE.md). The rows with speeds and gates are up to date.
All speeds below: one RTX 5070, 16-bit history on both sides, against Fermion 0.3.36 (reports/evidence/race_try2_table.txt). It is not the newest version: 0.3.37 was out before the race, 0.3.40 came on 26 Dec. By Fermion's changelog the newer ones are faster on other cards; we have not measured them.

| What | Ours | Fermion 0.3.36 | Ratio, range |
|---|---:|---:|---|
| One chat, writing, no guessing (released-1) | 139.9 tokens/s | 109.8 | x1.275 [1.274, 1.276] |
| One chat, writing, the same helper on both sides (released-1) | 217.9 tokens/s | 146.2 | x1.49 [1.43, 1.67] |
| 4 chats, no guessing (released-2) | 247.7 tokens/s | 223.3 | x1.12 [1.11, 1.25] |
| 4 chats, ours with helper, theirs at its fastest | 219.2 tokens/s | 223.3 | x.98 [.98, 1.15], no side ahead in all 3 runs |
| 8 chats, no guessing (released-2) | 292.2 tokens/s | 317.3 | x.93 [.92, 1.02], no side ahead in all 3 runs |
| 8 chats, ours with helper, theirs at its fastest | 278.7 tokens/s | 317.3 | x.88 [.85, .98], **Fermion faster in all 3 runs** |
| First word after 8,192 / 130,000 tokens (released-1) | 4.17 / 95.6 s | 2.52 / 56.7 s | **Fermion sooner in all 3 runs** |
| Memory at the peak, one short chat / 130,000 tokens (released-1) | 5,496 / 9,496 MiB | 10,464 / 11,612 | x1.90 / x1.22. Memory taken with the whole card free, not what it needs; Fermion runs in less when less is free (seen with 0.3.40) |

released-1 missed one of our own release conditions: it reads prompts 11.1 % slower than an earlier test version, 10 % was allowed. The lead released it all the same (RELEASE_RULE.md, 07:26). released-2 and released-3 have the same kernels, so the condition is still missed there; they were not measured against it again.

## Phase 0: audit
| Plan item | What we do | File | Test | Status | Measured against target |
|---|---|---|---|---|---|
| `audit.py --bytes`: exact bytes by kind, original and x8_377 | sums from the file headers, checked against the file size | audit.py | `test_audit` | done and tested | a token reads 1.567 GB (experts 0.608, attention 0.713, head 0.157, small 0.090); x8_377: 1.517 |
| Verify stored width of `lm_head` | header, and every tier decoded and compared with the reference | audit.py, engine/loader.py | `test_loader` | done and tested | 157 MB stored: 200,058 rows in tiers of 4 bits, 3 bits and trellis; plan said 232 MB and 201,024 rows |
| Attention as 16-bit numbers in the current loader (~2.21 GB with head) | computed sizes; what their loader really holds is not measured | audit.py | - | partly | attention 1.29 + head 0.92 = 2.21 GB, as the plan says; embed would add 0.92 |
| Run `ceiling.sh` and `vram36.py` | vram36 was run by the lab before; no results/ceiling.jsonl exists | - | - | partly | 9,670 MiB loaded at 16 bit, 8,918 at 4 bit, one chat of 32k |
| `nsys` trace of 50 tokens | **replaced**: nsys is not installed and may not be; CUPTI through torch.profiler | audit.py --timing | `test_audit` | partly | Fermion 0.3.36 on code / maths / prose: plain 108.9 / 100.9 / 105.4 tokens/s (together 105.0), 1,003 kernels a token, a kernel runs 87-91% of the time; with helper 119.2 / 157.6 / 104.8 (together 123.6). MEASURED ON A BUSY MACHINE, to be repeated on a quiet one. Our own engine: not run yet |
| 500 trajectories, U(m) for m = 1..16 | stored answers and practice answers replayed, experts read at the router | audit.py --routing | `test_audit` | done and tested | 714 answers, 297,969 tokens. Different experts at m = 2 / 4 / 8 / 16: 12.5 / 19.1 / 28.3 / 39.9; random choice 15.5 / 29.1 / 51.6 / 82.4 |
| Popularity curve, top 10/15/20% | counts from practice text, judged on exam answers | audit.py --routing | `test_audit` | done and tested | top 10 / 15 / 20% chosen on practice text take 32.5 / 41.1 / 49.4% of calls there, 28.4 / 35.4 / 43.3% on exam answers |
| Gate: results/phase0_audit.json | file is written; our own engine's timing is missing | audit.py | - | partly | bytes, routing, bandwidth, Fermion's timing are in it |
| Gate: at least 1.5x headroom | against 109, not 94 | audit.py --show | `test_audit` | partly | one token a step: memory gives 642 GB/s (measured), a token reads 1.567 GB, so at most 410 tokens/s = 3.7x plain, 3.1x their helper: gate met as an upper limit. Closing the launch gaps alone would give only 1.1x |

## Phase 1A: expert kernels
| Plan item | What we do | File | Test | Status | Measured against target |
|---|---|---|---|---|---|
| Repository layout of the plan | same names, except: no bindings.cpp (NVRTC + ctypes), tests/ and docs/ added | cuda_engine/ | - | partly | - |
| `bindings.cpp` (pybind11) | **replaced**: no host CUDA compiler here; kernels are compiled with NVRTC and launched through cuda-bindings | nv.py | `test_nv` | not done | - |
| `setup.py` for SM80/89/90/120 | NVRTC build of every kernel FILE for four families, host library with zig. It does not prepare every build the engine loads | setup.py | `setup`, `test_setup` | partly | 220 builds on 26 Dec 00:52 UTC, 0 failed; for cards we do not have this only shows that they compile. Corrected 27 Dec: in released-4 only 2 of 36 builds in core's list of loads are prepared (AUDIT_FIXES.md, S-setup); the rest is compiled at the first start. Costs time, not results |
| `bitstream.cuh`, r = 4..8, uint4 loads | 16-bit loads into registers | csrc/bitstream.cuh | `test_moe` | not done | - |
| `trellis_hyb.cuh`, 512 KB table pinned in L2 | **replaced**: the table is computed from 4 KB, so nothing needs pinning | csrc/trellis_hyb.cuh, engine/codebook.py | `test_moe` | not done | - |
| `cudaAccessPolicyWindow`, `__ldg` | **replaced**: see above | - | - | not done | - |
| `trellis_3inst.cuh` | lookup-free decoder. Built and tested; converting this model is not worth using | csrc/trellis_3inst.cuh | `test_formats` | done and tested | every weight right on the CPU and on the card. 3.1-4.0 us an expert against 4.7-4.8 for the packed form, so at best about 0.6 ms a token (estimate). Not in the engine |
| `reencode_3inst.py` | converter from HYB or .ncut3. Conversion stopped: loses too much on this model | reencode_3inst.py | `test_formats` | partly | sample tiles only, no layer or model was converted. Relative squared error at the same size .305 / .215 / .154 / .110 / .080 (rates 4 to 8), .080 when everything goes to rate 8. KL of a real conversion not measured; a stand-in with random errors gave .010 at amplitude .081 and .114 at .29 |
| `ternary_ncut3.cuh`: 5 digits a byte, 256-entry table | decoder for our cut files | csrc/ternary_ncut3.cuh | `test_formats` | done and tested | the decoder alone: every weight right on the card and on the CPU, 1.7-2.0 bits a live weight (very narrow experts more), 0.5-0.75 us for the down side, one token. Speed and answers of a whole cut model not measured |
| Level size absorbed in the row scale, add/subtract only | | csrc/ternary_ncut3.cuh | `test_formats` | not done | - |
| Signs and DCT of the kept units on the activation | | csrc/ternary_ncut3.cuh | `test_formats` | not done | - |
| `hot_fp4.cuh`: hottest 15-20% at NVFP4, INT4 on SM80-89 |  | csrc/hot_fp4.cuh | `test_formats` | partly | CPU part passed: 4.25 and 4.5 bits a weight. Not connected to the engine. Plan's 1.0-1.5 GB is too low: 10% = 1.40 GB, 15% = 2.04, 20% = 2.79 |
| Hot experts: zero accuracy change | second rounding, so not zero for NVFP4 and int8; our own exact 4-bit form (W16) is the one in the engine | engine/formats.py | `test_formats` | partly | squared error 0.65% (NVFP4), 0.72% (int8 form) of the weights; W16 reads back exactly at 4.0 bits. Chooses nothing, because every unpacked format is slower at 1 to 64 tokens a step: time ratio to packed 1.46 / 1.36 / 1.19 / 1.10 (4 bit), 2.41 / 2.36 / 2.00 / 1.71 (8 bit) at 1 / 8 / 16 / 64 tokens |
| Hot experts take 55-65% of calls | **plan is wrong here** | audit.py --routing | - | not done | 15-20% of experts take 35.4-43.3% of the calls on exam answers, 41.1-49.4% on practice text |
| `fused_moe_gemv.cu`: activation rotated once | | csrc/fused_moe_gemv.cu | `test_moe` | not done | - |
| Descriptor per expert, cut units skipped | | csrc/fused_moe_gemv.cu | `test_moe` | not done | - |
| Regime 1, m = 1..8, gate + up + SwiGLU + down in one | | csrc/fused_moe_gemv.cu | `test_moe` | not done | - |
| Regime 2, m > 8, grouped GEMM on Tensor Cores | | csrc/fused_moe_gemv.cu | `test_moe` | not done | - |

## Phase 1B: dense parts and the decode loop
| Plan item | What we do | File | Test | Status | Measured against target |
|---|---|---|---|---|---|
| Attention kept at 4 bits (NVFP4 / Marlin) | the file's own 4-bit codes, no second rounding | csrc/fused_dense_fp4.cu | `test_dense` | not done | - |
| `lm_head` kept packed | the file's own three tiers | csrc/fused_dense_fp4.cu | `test_dense` | not done | - |
| 1.5-1.7 GB of GPU memory freed | | engine/dense.py | `test_dense` | not done | - |
| Non-expert reads 2-3x lower | | audit.py | - | not done | by size alone: attention 2.58 GB a token at 16 bit, 0.71 packed |
| Fused sampling (softcap, argmax, top-k, mask) | | csrc/fused_dense_fp4.cu | `test_dense` | not done | - |
| CUDA Graph of the whole step, m = 1, 2, 4, 8, 16 | | engine/model.py | `test_model` | not done | - |
| 1C stretch: MPK megakernel if gaps > 15% | decided after `--timing ncore` | - | - | not done | - |
| `loader.py`: mmap, .weights, .ncut3, .3inst, hot cache | reads .weights and .ncut3, native bytes and decoded values; .3inst and hot files are read by engine/formats.py, not by the loader | engine/loader.py, engine/formats.py | `test_loader`, `test_formats` | partly | against the reference: attention, vocabulary 1.66e-3 (its own 16-bit rounding), experts 1.5e-4 after the same rounding. No path from .3inst or hot files into the engine yet |
| Gate: error < 1e-3, KL < 1e-4, all 4 formats | | bench_phase1.py --parity | `bench_phase1` | not done | - |
| Gate: HYB + 4-bit + graph at least 160-200 tokens/s | | audit.py --timing ncore | - | not done | MISSED: 139.9 tokens/s (released-1, one chat; Fermion 0.3.36: 109.8) |
| Gate: with hot experts or 3INST 210-270 tokens/s |  | bench_phase1.py | `bench_phase1` | not done | will not be reached this way: hot experts are slower than the packed form, and a 3INST conversion loses too much |
| Gate: a step of 8 tokens < 2.0x a step of 1 | | bench_phase1.py | `bench_phase1` | not done | - |
| Gate: 1.5 GB less memory than Fermion (1 x 32k) | | bench_vs_fermion.py | - | met for memory taken, need not compared | taken with the whole card free, not what it needs; Fermion runs in less when less is free (seen with 0.3.40, reports/evidence/memory_131k.txt in main). At the peak of the race's short chats 5,496 against 10,464 MiB (released-1, Fermion 0.3.36, 16-bit history on both sides). Ours takes room for the history only when it is filled: after 130,000 tokens 9,496 against 11,612 |

## Phase 2: history (KV)
**The levels compact and balanced are in no release: they missed the quality limit. The level precise (4 bits for old tokens, 8-bit rings, the last 32 tokens exact) is an option, `--kv precise`, off by default, accepted for the release after released-6; released-1 to released-6 take only `--kv auto` and `--kv fp16`, both 16 bit. What was measured for it, and in which state, stands in docs/KV_PRECISE.md. Rows below about fewer bits that name no state were measured in kv's work folders with an older form of it.**

| Plan item | What we do | File | Test | Status | Measured against target |
|---|---|---|---|---|---|
| 40 rings of 1,024 tokens | 1,024 + 16, so that guesses can be taken back | engine/kv_cache.py | `test_kv` | not done | 168 MB at 16 bit by arithmetic, as the plan says |
| Rings at INT4 / FP8 | | engine/kv_cache.py | `test_kv` | not done | - |
| 8 full layers in 3 tiers (64 first, 256 recent, blocks of 32/64) | | engine/kv_cache.py | `test_kv` | not done | - |
| Block mean, Hadamard rotation, `__shfl_xor_sync` | | csrc/kv_turboquant.cu | `test_kv` | not done | - |
| Beta quantizer + 1-bit residual, bit planes | | csrc/kv_turboquant.cu | `test_kv` | not done | - |
| Attention straight from packed pages (FlashInfer) | our own kernel | csrc/kv_attention.cu | `test_kv` | not done | - |
| LoopKV: sensitivity per pass and layer, mixed bits | plans mix widths by layer | engine/kv_cache.py, engine/kv_plans.json | `bench_phase2_kv` | partly | 42 settings measured with the whole engine (results/ncore_kv_cells.jsonl at 04:27 UTC), the full list not finished then |
| LoopKV: extra bit planes where attention is high | | csrc/kv_attention.cu | `test_kv` | not done | - |
| LoopVQ: codebooks across the 3 passes | used by the plans balanced and compact for the six looped layers | engine/kv_cache.py, engine/kv_plans.json | `bench_phase2_kv` | partly | runs in the whole engine: balanced with int4 rings KL .0173, compact .0312 to 16-bit history (results/ncore_kv_check.jsonl); not in a release |
| LoopExit: earlier exit for old prompt parts | paper id in the plan is wrong, right: 2612.17080 | engine/kv_cache.py | `bench_phase2_kv` | not done | paper id in the plan is wrong, right: 2612.17080. engine/model.py refuses loop_exit |
| Gate: 131k at 0.55 GB, compact 0.35 GB | history only, one sequence, prompt pieces of 512 | bench_phase2_kv.py, engine/kv_plans.json | `bench_phase2_kv` | partly: size reached, quality lost (both gates) | Balanced 537 MB: KL .0127 +- .0015 to 16-bit history (limit for offering it .010, fixed by the lead before the run), 3.2% of first choices changed, hidden facts +.066 +- .091 nats a digit token; not offered to users. Compact 342 MB: KL .031 +- .004, 5.3% changed, facts +.28 +- .15. For comparison 16 bit 4,488 MB, precise 1,221 (KL .0037 +- .0007). Quality numbers checked against results/ncore_kv_check.jsonl; sizes checked against logs/kv-memory.log (balanced 536.9, compact 341.8, precise 1,221.1, 16 bit 4,488.5 MB). With prompt pieces of 2,048 about 31 MB more (estimate): both sizes would be missed |
| Gate: 6/6 needles, < 0.2% on long documents, maths, tools | | bench_phase2_kv.py | `bench_phase2_kv` | partly: needles only | 6 of 6 needles in a prompt of 130,031 tokens for 16 bit, precise and compact, one prompt each (logs/kv-needles-*.log, attention kernel before kv's r9). Long documents, maths and tools not done. The needles show no small losses: compact finds all 6 and still changes 5.3% of first choices |
| Gate at 65k: reading 1.8x, writing 1.35x faster than 16 bit | reading: not reachable with this kernel design | bench_phase2_kv.py | `bench_phase2_kv` | not reached (precise) | by kv, log read (logs/kv-elimination.log, a copy of the output of 03:39 UTC): of 39.4 ms a full layer for 2,048 tokens, 27.2 ms are matrix operations, so at most 1.45x (estimate); today compressed history is SLOWER: 49.8 ms at 2 bits. Writing: kv's estimate was 1.16x, so the gate would be missed. Now measured: whole engine, precise v 16 bit at 65,536 tokens, one run (logs/kv-pace.log): reading 1,523 v 1,600 tokens/s (.95x), a step of 1 token 11.82 v 12.96 ms (1.10x), of 8 tokens 34.56 v 33.62 ms. Both gates MISSED for precise; the other levels were not run |

## Phase 3: guessing ahead
| Plan item | What we do | File | Test | Status | Measured against target |
|---|---|---|---|---|---|
| Suffix tree on the CPU, < 0.1 ms, 0 MB |  | csrc/suffix_tree.cpp | `test_spec` | done, not tested | CPU part passed: 0.0005 ms an append (99.9% under 0.0025), 0.002-0.004 ms for 16 guesses; no GPU memory, 10 MB of RAM for 100,000 tokens |
| Token recycling |  | engine/speculator.py | `test_spec` | done, not tested | CPU part passed; gain not measured |
| Matches of 3 or more, alone or merged with the drafter |  | engine/speculator.py | `test_spec` | done, not tested | CPU part passed: 45 texts the same with and without guesses, on the fake engine |
| FR-Spec: 16k shortlist for the drafter | | engine/speculator.py | `test_spec` | not done | - |
| Neutrino-2-Draft in our engine | allowed as part of a Derivative | engine/speculator.py | `test_spec` | not done | - |
| DFlash-style drafter of our own | | train_drafter.py | `test_spec` | not done | - |
| `--spec-mode exact` | option is called `--spec exact` | engine/speculator.py | `test_spec` | partly | since released-1 (26 Dec, 07:05 UTC): logits of steps of 2, 4, 8 and 16 tokens bit-equal to steps of one at 300 of 300 places; 24 of 24 answers of 300 tokens the same with and without guesses. This says that guessing does not change OUR engine's text. It does not say that our engine equals the exact calculation: with its own choice of experts it is 2.6e-6 to 6.8e-6 (KL) away from ref.py where 1e-6 was the first limit. Not yet compared on the card with and without guesses: answers past 300 tokens, top_p, JSON and tool calls (`test_serve_real same`, prepared). With top_p below 1, tokens of exactly equal chance can be ordered differently beside a guess up to released-3 (CPU test; repaired in branch adr-engine) |
| `--spec-mode moe-budget` | option is called `--spec moe-budget` | csrc/moe_spec_verify.cu | `test_spec` | partly | closed: it changes the answers, and on the card it was slower than exact (30.32 against 30.07 ms for a step of 8, AUDIT_FIXES.md row 5). Up to released-3 the server still takes the option; branch adr-engine refuses it |
| Adaptive width 0..16 |  | engine/speculator.py | `test_spec` | done, not tested | CPU part passed; costs 0.5% on text that cannot be guessed, 1.89x on repeating phrases, with an assumed cost table |
| Gate: 380-550 tokens/s | | bench_phase3_spec.py | `bench_phase3_spec` | not done | MISSED: 217.9 tokens/s with the helper (released-1, one chat; Fermion 0.3.36: 146.2) |
| Gate: code, JSON, tools 500-700 tokens/s | | bench_phase3_spec.py | `bench_phase3_spec` | not done | MISSED: code 227.0, structured text 198.5 tokens/s (released-1, one chat; Fermion 0.3.36: 176.3 and 141.2) |
| Gate: exact mode changes nothing; budget < 0.3% on exams |  | bench_phase3_spec.py | `bench_phase3_spec` | not done | exact mode: holds since released-1, see `--spec exact`. Budget mode: no exam run |

## Phase 4: server
| Plan item | What we do | File | Test | Status | Measured against target |
|---|---|---|---|---|---|
| Radix prefix tree, least recently used goes first |  | engine/radix_cache.py | `test_serve` | done and tested | fake engine: always the longest usable snapshot in 400 random prompts |
| Ring tail kept on the leaves (plan's risk table) | snapshots of whole sequences; a sequence can go back 16 tokens | engine/radix_cache.py | `test_serve` | done and tested | fake engine only |
| Prompts read in pieces of 2,048 between writing steps | 512 while other chats write | engine/scheduler.py | `test_serve` | done and tested | fake engine: 20,000-token prompt next to 7 chats, never two pieces in a row |
| Continuous batching |  | engine/scheduler.py | `test_serve` | done and tested | fake engine: 8 chats, 400 tokens in 55 steps, each text the same as alone |
| B >= 16 through the grouped GEMM; H100 at 2,500-3,500 tokens/s | no such card here | - | - | not done | cannot be measured by us |
| XGrammar / LLGuidance masks on CPU threads | llguidance (MIT) | engine/grammar.py | `test_serve` | done and tested | median 0.010 ms, 99% under 0.04 ms a mask |
| Grammar mask inside the drafter | | engine/speculator.py | `test_serve`, `test_spec` | not done | - |
| `/v1/chat/completions` + `/v1/models`, streaming, :8000 |  | engine/server.py | `test_serve` | done and tested | fake engine |
| Repetition penalty: `repetition_penalty` (1 to 2, 1 = off), `repetition_window` (last tokens that count, 256; 0 = whole text), `repetition_scope` (`all` or `answer`); server: `--rep-penalty`, `--rep-window` | not in the plan, ordered on 26 Dec. A word of the window is punished once, however often it occurs; prompt, thinking and control tokens count. Whether the maker's server counts the prompt inside its window is unknown | engine/brake.py, csrc/brake.cu | `test_serve`, `test_brake`, `test_brake_long` | done and tested | on the engine of released-2-race2: 8 chats of about 600 tokens, 4,749 of 4,749 rows of logits as by a slow version on the processor. One chat with guesses, by the clock, temperature .6: 149.8 -> 142.5 tokens/s at 1.05 (x.952, 95 % .907 to .996, 9 answers of 160 tokens), as fewer guesses are right; 8 chats without guesses 19.82 and 19.77 ms a step (about 20 steps each). A helper that guesses with the same penalty (branch rep-guess) brought nothing: x.997, .976 to 1.019. An earlier 239.3 -> 218.9 left out the time of the helper. On this branch only the processor tests have run |
| `python -m cuda_engine.serve` with --model --kv --spec --hot-experts |  | serve.py | `test_serve` | partly | starts, answers, stops with the fake engine; the real engine answers through it with --kv fp16. --kv takes auto, fp16 (the same, 16 bit) and precise; with precise the server answered over HTTP on r6c1 plus precise (logs/kv-prec-x4.log, REAL-TEST-OK, original model). The other compressed levels are not offered. --hot-experts reaches formats.choose_hot, which picks nothing on this card; the server refuses it, as unpacked experts were measured to be slower |
| Effort levels, thinking limit, loop detection |  | engine/chat.py, engine/scheduler.py | `test_serve` | done and tested | fake engine |
| Works with `collider` unchanged | dropped on 26 Dec: the page and field names that client expects had been read from the installed package and were removed. The server is OpenAI-compatible with names of its own; whether the client works with it was not tried | engine/server.py | - | not done | - |
| "Powered by Neutrino, Fermion Research" shown |  | engine/server.py | `test_serve` | done and tested | page footer and /v1/models |
| Gate: 3x quicker first word over several turns | six thousand tokens of notes, 5 turns | bench_vs_fermion.py | - | met (race) | later turns .081 against 1.95 s (released-1 with 4 remembered prompts, Fermion 0.3.36). In the first turn theirs is sooner: 1.86 against 3.16 s |
| Gate: 100% valid JSON and tool calls |  | engine/grammar.py | `test_serve` | partly | random logits on the fake engine: 200 of 200 JSON answers valid; 13 of 13 finished tool calls valid, 32 of 40 runs were cut off by the length limit. Not measured with the real model |
| Gate: 4x Fermion's speed for one chat |  | bench_vs_fermion.py | `test_audit` | not done | MISSED: x1.275 without guessing, x1.49 with the same helper (released-1 against Fermion 0.3.36, one chat). With 8 chats we are not faster |
| Gate: nine exams without a proven loss, original and x8_377 | | - | - | not done | neither has taken an exam in our engine. x8_377 has taken none at all |

**Changed for clients (notes for the release after released-3).** The server no longer ignores fields about repetition that it does not know. It answers with a 400 that names the field, for example for `repeat_penalty`, `no_repeat_ngram_size` or `repeat_last_n`. The same holds for the OpenAI fields `frequency_penalty` and `presence_penalty`: the values 0 and null are accepted and change nothing, any other value gets the 400, because the engine has no such rule. released-3 and earlier ignored these fields without a word, so a client that sends another value has to drop the field or use `repetition_penalty`. The error says so too.

**Line for the README (none exists in this repository yet):** `frequency_penalty` and `presence_penalty` are not supported: any value other than 0 or null gets an error 400. Leave them out, or use `repetition_penalty` (1 to 2) with `repetition_window`.
