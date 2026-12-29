# `--read-skip 1`: one pass less for most prompt tokens

The model runs 48 passes. A prompt token is needed later only through its keys and values, so all prompt tokens but the last 20 can leave out the rest of the last pass. What is lost there is never read again.

- Off by default. Prompts of 2,048 tokens are read 1.6 % faster and of 8,192 tokens 2.1 % faster (Neutrino-2, RTX 5070).
- It takes about 330 MB more of the card.
- The numbers from which the next word is chosen have the same bits as without it: 68 of 68 test cases, with Neutrino-2 and with smoltrino.
- Not together with `--kv precise` or `--read-launch` above 512.
