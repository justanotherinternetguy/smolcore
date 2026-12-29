# `--read-launch 2048`: longer launches for reading

By default a long prompt is read in pieces of 512 tokens. With this option the card gets up to 2,048 at a time.

- Off by default, and only with `--parallel 1`. Not together with `--kv precise` or `--read-skip 1`.
- A prompt of 2,048 tokens is read 6.0 % faster and one of 8,192 tokens 4.5 % faster (Neutrino-2, RTX 5070, through the server). The answers are the same.
- It takes about 574 MiB more of the card after the start and about 850 MiB more after reading 8,192 tokens.
- Stopping an answer while a prompt is read is noticed later: at worst .65 s, against .16 s without it.
- A question asked in the middle of a long read waits longer for its first word: at worst .73 s, against .24 s.
- `--read-launch 1024` works too, but its speed was not measured.
