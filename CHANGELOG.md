# smolcore: what changed

## 0.5.0

| smoltrino, one chat, RTX 5070 | 0.4.0 | 0.5.0 | |
|---|---|---|---|
| reading 499 tokens | 0.26 s | **0.17 s** | 34 % less time |
| reading 2,019 tokens | 0.98 s | **0.63 s** | 36 % less time |
| reading 7,949 tokens | 3.77 s | **2.36 s** | 37 % less time |
| writing at temperature .6 | 109.1 tokens/s | **136.8 tokens/s** | 25 % faster |
| writing at temperature 0 | 135.5 tokens/s | **138.5 tokens/s** | 2 % faster |

measured through the server with top_p 1, both versions in turn, two starts each. reading is the time to the first word (median of 5 prompts), writing is 4 answers of 400 tokens.

the numbers below are from our earlier tests of the engine, with Neutrino-2 on an RTX 5070. "the last internal version" is one we never published, so those gains are not measured against 0.4.0.

### without switching anything on
- **reading a prompt takes 29 to 47 % less time** than with the version 0.4.0 was made from:

| tokens in the prompt | base of 0.4.0 | 0.5.0 | less time |
|---|---|---|---|
| 100 | 78.7 ms | 56.1 ms | 29 % |
| 300 | 195.3 ms | 104.2 ms | 47 % |
| 512 | 247.2 ms | 153.5 ms | 38 % |
| 2,048 | 1,013.9 ms | 638.5 ms | 37 % |
| 8,128 | 4,160.1 ms | 2,655.9 ms | 36 % |

- **writing at temperature .6 is about 10 to 16 % faster** than in the last internal version, because the card now draws the next word itself. this does nothing for chats with top_p below 1, a repetition penalty, a JSON schema or forced tool calls. `--no-card-draw` turns it off. at temperature 0 there is no gain.

### new options, all off by default
- `--read-launch 2048`: reads long prompts another 4 to 6 % faster, only with `--parallel 1`. takes 574 to 850 MiB more memory and reacts later to a cancel ([docs](cuda_engine/docs/READING.md))
- `--kv precise`: stores long chats in about a third of the memory. answers are close, not the same, and reading gets slower ([docs](cuda_engine/docs/KV_PRECISE.md))
- `--guess-shared 4`: with the helper head and 4 chats, 7 to 10 % more tokens per second on average, same texts
- `--guess-together 2`: with the helper head and 2 chats, 10 to 26 % more tokens per second in three small tests, but the longest wait between two tokens rose from 10.5 to 36.8 ms
- `--read-skip 1`: reads prompts 1.6 to 2.1 % faster for about 330 MB more memory ([docs](cuda_engine/docs/READ_SKIP.md))

### fixed
- 2 and 3 parallel chats: 0.4.0 had a new fix for a memory bug there. we have now run both with smoltrino, and every chat wrote the same text as it does alone.
- `pip install ".[test]"` installs what the tests need.

### good to know before you update
- **the same seed gives another text than in 0.4.0** above temperature 0. the odds are the same. even at temperature 0 a text can differ, because the numbers inside are not bit for bit the same.
- the first start compiles new kernels, so it takes longer once.
- the repetition penalty (off by default) costs about 1.7 % speed with 8 chats, more than we wanted.
- a text continued from a remembered prompt can differ from one read from scratch: 2 of 72 did, both at temperature .8.

## 0.4.0

first public version.
