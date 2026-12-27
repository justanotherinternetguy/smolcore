"""brake.py : the repetition brake ("repetition penalty"). In: rows of logits and the chats they belong to. Out: the same rows, changed for words that the last tokens of the chat's text hold.
Rule (CTRL paper, arXiv 1909.05858; the same as the documented RepetitionPenaltyLogitsProcessor of Hugging Face): logit / penalty if it is positive, logit * penalty if it is negative, once for a word however often it occurred.
What counts: the last `window` tokens of prompt and answer together (0 = the whole text). Scope "all" takes all of them, "answer" leaves out those of the prompt, so that only what the chat has written counts, thinking and tool calls included.
A word counts as long as one copy of it lies in the window. Every token counts, also the control tokens (end of a message, end of the turn, start of the thinking). Sentences that the scheduler writes itself (end of the thinking) belong to the text too.
The maker's server has a window too (public help text: the last 256 tokens by default). That text does not say whether the prompt counts there: unknown to us, so "all" with 256 need not be the same as theirs.
The text of a chat (Chat.known, which never holds a guess) is the only source. For every chat here: how often each word lies in the window; on the logits' device: one byte a word, set while that number is not 0. The guesses in front of a row, and the
tokens that they push out of the window, change a copy that lasts one step. So a refused guess leaves nothing behind, and a chat that lost its place while it was set aside gets the same flags again."""
import torch


def rule(x, flag, p):
    """the rule itself in PyTorch: x [rows, V], flag bool [rows, V], p [rows, 1]. csrc/brake.cu does the same on the card, in place"""
    return torch.where(flag, torch.where(x < 0, x * p, x / p), x)


def first(c, n):
    """index of the first token that counts when the text of chat c has n tokens"""
    return max(len(c.prompt) if c.scope == "answer" else 0, n - c.window if c.window else 0)


class Place:
    """the window of one chat: tokens lo .. hi - 1 of its text, and how often each word occurs there"""
    def __init__(self, c): self.c, self.count = c, {}; self.lo = self.hi = min(first(c, len(c.known)), len(c.known))
    def follow(self):
        """moves the window to the end of the text -> {word: still there} for every word that came or went"""
        k = self.c.known; lo = min(first(self.c, len(k)), len(k)); new, old = k[self.hi:], k[self.lo:lo]; n = self.count; self.lo, self.hi = lo, len(k)
        for t in new: n[t] = n.get(t, 0) + 1
        for t in old: n[t] -= 1
        touched = {t: n[t] > 0 for t in {*new, *old}}; [n.pop(t) for t, there in touched.items() if not there]; return touched
    def ahead(self, guesses):
        """yields the same for the text and its first 1, 2, .. guesses, compared with the text alone. Changes nothing"""
        k = self.c.known; m, lo, near = len(k), self.lo, {}
        def add(t, d): near[t] = near.get(t, self.count.get(t, 0)) + d
        for i, g in enumerate(guesses):
            add(g, 1); to = min(first(self.c, m + i + 1), m + i + 1)
            for j in range(lo, to): add(k[j] if j < m else guesses[j - m], -1)
            lo = to; yield {t: n > 0 for t, n in near.items()}


class Brake:
    def __init__(self, places): self.flags, self.who, self.kernel = None, [None] * places, None              # who: the Place of the chat whose flags lie there, or None

    def __call__(self, x, chats, active):
        """x fp32 [rows, V], may be overwritten; chats [(chat, guesses)], each with 1 + len(guesses) rows: row i comes after the chat's text and its first i guesses. active: chats whose flags must stay (at most `places`, all of `chats` among them)"""
        if all(c.penalty == 1 for c, _ in chats): return x
        V = x.shape[1]; W = -(-V // 4) * 4; done = {}; a, b, v, place, p, r, t, f = [], [], [], [], [], [], [], []
        if self.flags is None: self.flags = torch.zeros(len(self.who), W, dtype=torch.bool, device=x.device)
        for c, g in chats:
            i = 0
            if c.penalty != 1:
                i = next((i for i, w in enumerate(self.who) if w and w.c is c), None); w = self.who[i] if i is not None else Place(c)
                if i is None: i = next(i for i, o in enumerate(self.who) if i not in done and (o is None or o.c not in active)); self.flags[i].zero_()
                self.who[i] = None; done[i] = w                                              # comes back when the card has its orders: after an error in between the chat starts afresh
                q = w.follow(); a += [i] * len(q); b += q; v += q.values()
                for k, q in enumerate(w.ahead(g), 1): r += [len(place) + k] * len(q); t += q; f += q.values()
            place += [i] * (1 + len(g)); p += [float(c.penalty)] * (1 + len(g))
        n, m, k = len(a), len(place), len(r); up = lambda v, d: torch.tensor(v, dtype=d).pin_memory().to(x.device, non_blocking=True) if x.is_cuda else torch.tensor(v, dtype=d)      # queued behind the step: nobody waits
        z, p = up(a + b + v + place + r + t + f, torch.int64), up(p, torch.float32); a, b, v, place, r, t, f = z.split([n, n, n, m, k, k, k])
        if n: self.flags[a, b] = v.bool()
        flag = self.flags[place]
        if k: flag[r, t] = f.bool()
        for i, w in done.items(): self.who[i] = w
        if not x.is_cuda: return rule(x, flag[:, :V], p[:, None])
        if self.kernel is None: from .. import nv; self.kernel = nv.Module("csrc/brake.cu").fn("brake"), nv.i32
        x = x.contiguous(); fn, i32 = self.kernel; assert x.dtype == torch.float32; fn((24, m, 1), (256, 1, 1), [x, flag, p, i32(V), i32(W)]); return x
