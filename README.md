# smolcore

our own CUDA inference engine for [smoltrino](https://huggingface.co/therodentcompany/smoltrino) and Neutrino-2, with an OpenAI-compatible server.

inspired by neutrino-2's release we decided to compress neutrino even further and optimize our own inference engine. full writeup: [therodentcompany.org/smoltrino](https://therodentcompany.org/smoltrino/)

## new in 0.5.0

| smoltrino, one chat, RTX 5070 | 0.4.0 | 0.5.0 | |
|---|---|---|---|
| reading 499 tokens | 0.26 s | **0.17 s** | 34 % less time |
| reading 2,019 tokens | 0.98 s | **0.63 s** | 36 % less time |
| reading 7,949 tokens | 3.77 s | **2.36 s** | 37 % less time |
| writing at temperature .6 | 109.1 tokens/s | **136.8 tokens/s** | 25 % faster |
| writing at temperature 0 | 135.5 tokens/s | **138.5 tokens/s** | 2 % faster |

measured through the server with top_p 1, both versions in turn, two starts each. the model file is the same, so there is nothing new to download.
update with `pip install -U git+https://github.com/therodentcompany/smolcore`. everything that changed is in the [changelog](CHANGELOG.md).

## highlights

- **takes less memory while the card is free:** with one chat and room for 40,960 tokens, smolcore peaks at 6.8 GB where Fermion's engine takes 11.2 GB (Neutrino-2, 16-bit chat history, RTX 5070). this is what each engine takes, not the least it needs. Fermion 0.3.36 still wrote short chats with only 6.2 GB free (4-bit history).
- **very long chats:** with a full chat of 131,072 tokens, smolcore 0.5.0 needs 10.49 GB of free card memory for Neutrino-2 by default, and **7.34 GB with `--kv precise`**, which keeps older chat history in 4 bits. Fermion 0.3.40, which also uses a 4-bit history, needed 9.44 GB. smoltrino needs 9.44 GB, or 6.29 GB with `--kv precise`. (least free memory that worked, in steps of 250 MiB, one run a step, RTX 5070. newer Fermion versions not measured. both 4-bit histories change some next-word choices.)
- **smoltrino is smaller:** with short chats in smolcore 0.4.0, smoltrino peaks at 4.72 GB and Neutrino-2 at 5.77 GB.
- **fast writing:** 143.7 tokens per second with one chat, against 136.2 (race below). with the speculative decoding helper head neither is clearly ahead: 219.7 against 221.9.
- **slow reading:** Fermion's engine still reads long prompts about 1.8 times as fast.
- **smaller lookup table:** we shrank the usual 512kb lookup table to 4kb so it fits in the fast memory inside a gpu block.
- **a few large kernels:** we also optimize the attention matrix multiplication during each of the 48 layer passes. we centralize to a few large kernels as initialization and data transfer through GPU memory has a time cost.
- **5.7 -> 3.2ms/token for this part:** this came from splitting the work evenly so less GPU sits idle, reordering the weights and removing repeated math.
- **even work:** the RTX 5070 has 46 blocks of cores. before, one of the small steps only used 1 block while the other 45 sat idle. now we cut the big matrix multiplications into tasks of 16 rows x 256 columns and deal them out evenly across all 46.
- **reordered weights:** GPU threads run in groups of 32. if all 32 read neighboring data, it takes about 1 turn, but if the data is scattered it can take up to 32. so we store the exact same bits in the order the threads read them. we also implement a CUDA graph.

this race is from december 27, against Fermion 0.3.42 (the newest one that day). our side was a test version between 0.4.0 and 0.5.0 that we never published. we haven't repeated it with 0.5.0:

| on the same RTX 5070, both running Neutrino-2 | smolcore, between 0.4.0 and 0.5.0 | Fermion 0.3.42 |
|---|---|---|
| writing, one chat | **143.7 tokens/s** | 136.2 tokens/s |
| writing, one chat with helper head | 219.7 tokens/s | 221.9 tokens/s |
| writing, 4 chats | 261.4 tokens/s | 277.0 tokens/s |
| writing, 8 chats | 328.9 tokens/s | 322.4 tokens/s |
| first word, one chat | **0.065 s** | 0.069 s |
| first word, slowest of 4 chats | **0.137 s** | 0.268 s |
| first word, slowest of 8 chats | **0.243 s** | 0.358 s |
| reading 2,048 tokens | 0.74 s | **0.42 s** |
| reading 8,192 tokens | 3.06 s | **1.67 s** |
| reading 32,768 tokens | 13.7 s | **7.44 s** |

no bold means that neither engine won by the rule we fixed before the race. with 4 chats Fermion was faster in 5 of 6 runs, with 8 chats each was faster in 3. in our older race (0.4.0 against Fermion 0.3.40) smolcore also won with the helper head and with 4 chats. against 0.3.42 it doesn't.

## install

you need Linux, an NVIDIA card with about 6 GB of free memory (our estimate for smoltrino, Neutrino-2 takes about 1 GB more) and Python 3.11 or newer. we have tested it on an RTX 5070 and an RTX 3080.

```bash
python3 -m venv smol && source smol/bin/activate
pip install git+https://github.com/therodentcompany/smolcore

hf download therodentcompany/smoltrino --local-dir smoltrino
smolcore --model smoltrino/smoltrino.ncut3 --parallel 1
```

the first start takes longer because it compiles the kernels. then open http://127.0.0.1:8000 or use any OpenAI client:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "smoltrino", "messages": [{"role": "user", "content": "hi!"}]}'
```

**faster, with Fermion's helper head** (their file, not included here):

```bash
hf download FermionResearch/Neutrino-2-Draft neutrino-2-draft-server.weights --local-dir draft
smolcore --model smoltrino/smoltrino.ncut3 --parallel 1 --drafter draft/neutrino-2-draft-server.weights
```

use `--parallel 8` for several chats at once, `--ctx` for a longer context, `--kv precise` to fit long chats into less memory and `smolcore --help` for the rest.

good to know: above temperature 0, the same seed gives another text than in 0.4.0.

## license

the code is Apache 2.0. the tokenizer files in `cuda_engine/assets/tokenizer` and the weights are under the Fermion Community License 1.1. [PROVENANCE.md](cuda_engine/docs/PROVENANCE.md) lists where everything comes from.

Powered by Neutrino, Fermion Research. smolcore is independent work, not made or endorsed by Fermion Research.
