# Several prompts in one launch (step B)

Owner of this interface: serve. Built by kv, dense, moe and core. Changes go through serve, before they are built.

**Goal.** Slowest first word of 8 chats at most .45 s in the race's setting (now 1.15 s). Estimate from launch times: .41 to .46 s with 640 rows, .47 to .66 s with 512, because 8 short prompts take 576 to 608 rows.

**Call** (`engine/api.py`): `prefill_many([(s, tokens), ...], hidden=False)` -> logits `[chats, vocab]`, row i after the last token of item i; with `hidden=True` also a list with the hidden states `[n_i, 4, 2304]` of each item, without padding. `Engine.mixed` names the row counts of the shared graphs; `()` = not built, the scheduler then reads as today.

**Rows.** 1 to 16 different chats, each with 17 to 512 tokens (`Engine.piece`: what one prompt reads in one launch). A chat gets a run of rows that starts at a multiple of 32 and is as long as its tokens rounded up to 32, in the order of the items, without gaps. Sizes: every multiple of 64 from 128 to 640; if a part cannot do that, 128, 256, 384, 512, 640 at the least. The smallest size that fits is used. One graph per size, whatever chats are in it.

**Tables.** `dense.tok [m, 4]` int32 as in steps: place of the sequence, position, first row of its run, 1 = padding. `ctl[1] = m`, `ctl[4] = 1`. kv makes its own table from `kv.begin([(place, n), ...], rows=[first row, ...])` and closes with `kv.end([(place, n), ...])`. The output layer runs on the last token of each chat (at most 16 rows).

**Rule for the bits.** Everything a chat gets (logits, history, convolution states, hidden states, all later answers) is `torch.equal` to reading the same piece alone. It depends neither on the other chats, nor on the order or the place of its rows, nor on the size of the launch. The path is chosen by the chat's own piece only: up to 16 tokens = the graphs of the steps, never shared; 17 to 512 = the one path for prompt pieces, alone or shared; more than 512 = several launches as today, never shared. Padding changes no state, and its rows always hold finite numbers (no NaN, no infinity) at every part's input. Where a chat's prompt is cut does not depend on the others.

**Full memory.** `kv.reserve` for all items comes first; `EngineFull` changes nothing for any chat. After the call every chat stands at its new length, and save, fork, truncate and free work on each one alone.

**Calls between the parts** (core). `Dense(..., many=N)` and `KV(..., many=N)`: most chats in a launch. `add_in`, `add_mid` and `add_head` get `shared=True` in the shared graphs only; the graphs for one prompt stay as they are. `dense.last`, int32 [16]: row of the last token of chat i, -1 = no chat; `add_head` writes the logits of chat i to row i. `Model(share=640)` switches it on; default 0, then `mixed` is `()`.

**Memory.** 640 rows cost 47 MiB more than 512 (387 KB a row, counted by core from the shapes); the new graphs come on top, not measured.

**Measured on the card** (26 Dec 20:27 UTC, kernels of released-2, `test_pieces.py sizes`, logs/serve-pieces.log). Prompts of 17, 31, 50, 61, 98, 128, 155 and 250 tokens, from the start and behind 300 tokens: logits, hidden states of every token and the next 3 steps are `torch.equal` in launches of every size from 32 to 512 that holds them (16 of 16). 12 tokens as a step against a piece of 32: NOT equal (logits up to 1.4e-5), so pieces of up to 16 tokens must stay with the steps. 155 tokens cut after 64: logits and next steps equal, hidden states not (up to 2.3e-5). Not covered: rows that start elsewhere than 0, prompts above 250 tokens, 640 rows, the changed kernels of kv and dense.

**State of the parts.** moe: no kernel change, any 17 to `many` rows, needs `MoE(many >= 640)`, padding costs as much as a token (moe, read from the code, not run). Equal bits against one token at a time, all rows of 32, 64, 128, 256, 512 and 640, zeros as padding between them: on the card for the released kernels (`test_moe many`, 26 Dec 20:30 UTC, logs/moe-many-rel-w22.log). Covered are stored layers 0, 8 and 23 with random inputs; not the other 21 layers, real text, and the sizes 192, 320, 384, 448, 576. core: written, tested without the card (branch core-batch). dense: will change ring_save, head_in, head and the buffers; equal bits for sizes shown in an emulator for one layer of its unreleased branch, not for the released kernels, other places of the rows, or the card; starts after its speed version, on the installed kernels. kv: built (branch kv-batch, 8433fe8), equal bits for 8 chats in 640 rows in its emulator; on the card equal bits for 8 chats in two orders, 128 to 640 rows (`test_kv mix`, 26 Dec 20:27 UTC); attention and storing of 512 rows: 10.65 ms with 1 chat, 4.12 ms with 8 (kv).

**Not in it.** Steps of writing chats never share a launch with a piece.

**Tests.** `tests/test_pieces.py sizes`: one prompt in launches of every size (works on today's engine). `tests/test_pieces.py many`: the same prompt at every place of a launch, and any mix, against alone. CPU: `tests/test_serve.py many`. A part is done when its own test shows equal bits for its part; then core joins the parts, then one or two visits to the card. **Cost limits:** a shared launch of m rows takes at most 5 % longer than one prompt of m tokens, and a prompt alone is not slower than today.
