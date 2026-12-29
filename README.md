# smolcore

my own CUDA inference engine for [smoltrino](https://huggingface.co/interwebguy/smoltrino) and Neutrino-2, with an OpenAI-compatible server.

inspired by neutrino-2's release i decided to compress neutrino even further and optimize my own inference engine. full writeup: [internetguy.dev/smoltrino.html](https://internetguy.dev/smoltrino.html)

## new in 0.5.0

| smoltrino, one chat, RTX 5070 | 0.4.0 | 0.5.0 | |
|---|---|---|---|
| reading 499 tokens | 0.26 s | **0.17 s** | 34 % less time |
| reading 2,019 tokens | 0.98 s | **0.63 s** | 36 % less time |
| reading 7,949 tokens | 3.77 s | **2.36 s** | 37 % less time |
| writing at temperature .6 | 109.1 tokens/s | **136.8 tokens/s** | 25 % faster |
| writing at temperature 0 | 135.5 tokens/s | **138.5 tokens/s** | 2 % faster |

measured through the server with top_p 1, both versions in turn, two starts each. the model file is the same, so there is nothing new to download.
update with `pip install -U git+https://github.com/justanotherinternetguy/smolcore`. everything that changed is in the [changelog](CHANGELOG.md).

## highlights

- **less memory:** with one chat, smolcore peaks at 6.8 GB where Fermion's engine takes 11.1 GB (Neutrino-2, RTX 5070). smoltrino peaks at 4.72 GB.
- **fast writing:** 139.8 tokens per second with one chat, against 136.2. with the speculative decoding helper head: 217.5 against 207.8.
- **smaller lookup table:** i shrank the usual 512kb lookup table to 4kb so it fits in the fast memory inside a gpu block.
- **a few large kernels:** i also optimize the attention matrix multiplication during each of the 48 layer passes. i centralize to a few large kernels as initialization and data transfer through GPU memory has a time cost.
- **5.7 -> 3.2ms/token for this part:** this came from splitting the work evenly so less GPU sits idle, reordering the weights and removing repeated math.
- **even work:** the RTX 5070 has 46 blocks of cores. before, one of the small steps only used 1 block while the other 45 sat idle. now i cut the big matrix multiplications into tasks of 16 rows x 256 columns and deal them out evenly across all 46.
- **reordered weights:** GPU threads run in groups of 32. if all 32 read neighboring data, it takes about 1 turn, but if the data is scattered it can take up to 32. so i store the exact same bits in the order the threads read them. i also implement a CUDA graph.

this race was run with smolcore 0.4.0 and i haven't repeated it with 0.5.0:

| on the same RTX 5070, both running Neutrino-2 | smolcore 0.4.0 | Fermion 0.3.40 |
|---|---|---|
| writing, one chat | **139.8 tokens/s** | 136.2 tokens/s |
| writing, one chat with helper head | **217.5 tokens/s** | 207.8 tokens/s |
| writing, 4 chats | **251.7 tokens/s** | 232.0 tokens/s |
| writing, 8 chats | 311.6 tokens/s | **335.2 tokens/s** |
| reading 2,048 tokens | 1.01 s | **0.42 s** |
| peak memory, one chat | **6.8 GB** | 11.1 GB |

## install

you need Linux, an NVIDIA card with about 6 GB of free memory and Python 3.11 or newer. i have only tested it on an RTX 5070.

```bash
python3 -m venv smol && source smol/bin/activate
pip install git+https://github.com/justanotherinternetguy/smolcore

hf download interwebguy/smoltrino --local-dir smoltrino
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
