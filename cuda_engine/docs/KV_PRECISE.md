# `--kv precise`: long chats in about a third of the memory

```bash
smolcore --model smoltrino/smoltrino.ncut3 --parallel 1 --ctx 128k --kv precise
```

Off by default. Without it the history (the keys and values of a chat) is stored with 16 bits a number. The format is chosen at the start and holds for the whole server. `GET /health` names it (`"history": "precise"`).

## What it does
- 8 of the 48 passes see the whole chat. There, tokens older than the last 256 to 319 and after the first 64 are stored with 4 bits a number.
- The other 40 keep only the last 1,024 tokens, with 8 bits a number.
- The newest 32 tokens stay exact.

## What it costs
Answers are close to those with 16 bits, not the same: 1.6 % of the single next-word choices differ with Neutrino-2 and 1.7 % with smoltrino. Both found 6 of 6 facts in a prompt of 130,032 tokens.

Speed against 16 bits, one chat, Neutrino-2, RTX 5070:

| tokens held | reading | writing, one token a step | 8 tokens a step |
|---|---|---|---|
| 2,048 | .7 % slower | 4.8 % slower | 7.3 % slower |
| 32,768 | 5.3 % slower | 1.1 % faster | 8.5 % slower |
| 131,072 | 17.9 % slower | 11.0 % faster | 11.9 % slower |

## Memory of the history, without the model
MB = 10^6 bytes, calculated.

| tokens in the chat | `--parallel 1`, 16 bits | precise | `--parallel 8`, one chat, 16 bits | precise |
|---|---|---|---|---|
| 8,192 | 469 | 193 | 1,844 | 976 |
| 32,768 | 1,274 | 401 | 2,650 | 1,184 |
| 65,536 | 2,348 | 679 | 3,723 | 1,462 |
| 131,072 | 4,495 | 1,235 | 5,871 | 2,018 |

Use it for long chats on a card with little free memory. For short chats 16 bits is the better choice. More than 32,768 tokens need `--ctx`.
