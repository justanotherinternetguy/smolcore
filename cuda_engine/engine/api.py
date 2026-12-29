"""api.py : the contract between the model and everything around it. model.py implements Engine, fake.py imitates it, scheduler.py and speculator.py use it.

Words: a SEQUENCE is one chat's memory (keys and values, ring buffers, convolution states), named by a whole-number handle. LENGTH = number of tokens it has read.
Threads: an Engine is used by ONE thread at a time (the scheduler's). No method may be called from two threads.
Time: prefill and step may return before the GPU has finished; the logits they return are ordinary tensors that are correct once PyTorch reads them. The scheduler uses this gap to compute grammar masks on the CPU.
Errors: a wrong call (unknown handle, too many tokens, rewinding too far) raises ValueError and changes nothing. No room raises EngineFull and changes nothing: the caller frees something and calls again."""
from abc import ABC, abstractmethod

PIECE = 2048    # most tokens in one prefill call
WIDTH = 16      # most tokens in one step, over all sequences
REWIND = 16     # how far a sequence can always be rewound below the greatest length it ever had


class EngineFull(RuntimeError):
    """Not enough GPU memory for this call. The state of every sequence is as before the call."""


class Engine(ABC):
    vocab = 200058
    max_ctx = 32768
    widths = (1, 2, 4, 8, 16)

    @abstractmethod
    def new(self, kv="auto"):
        """An empty sequence. kv: auto (the engine chooses) | compact | fp16. -> handle (int >= 0, never reused while alive). May raise EngineFull."""

    @abstractmethod
    def free(self, s):
        """Forget a sequence. Sequences forked from it, or that it was forked from, are not affected."""

    @abstractmethod
    def length(self, s):
        """Tokens read so far."""

    @abstractmethod
    def fork(self, s, n):
        """A new sequence that behaves exactly as if it had read only the first n tokens of s. s is unchanged.
        Allowed when n == 0 or high(s) - REWIND <= n <= length(s), where high(s) is the greatest length s ever had: older ring-buffer entries are gone.
        high(new) = high(s). -> handle. May raise EngineFull."""

    @abstractmethod
    def truncate(self, s, n):
        """Forget everything after the first n tokens: keys and values, ring buffers, convolution states. Same limits on n as fork. n == length(s) does nothing."""

    @abstractmethod
    def save(self, s):
        """The state of s outside the places for sequences -> blob with .cpu (bytes of host memory). The part that sequences share (sealed pages) stays on the GPU, held by the blob. s is unchanged and may go on at once. May raise EngineFull."""

    @abstractmethod
    def load(self, blob, n):
        """A new sequence that behaves exactly as fork(s, n) at the time of save(s) (same limits on n; n > 0). The blob stays valid. -> handle. May raise EngineFull."""

    @abstractmethod
    def drop(self, blob):
        """Give a blob back. Sequences loaded from it are not affected."""

    @abstractmethod
    def saved_size(self, s):
        """Bytes of host memory that save(s) would take now."""

    def warm(self, budget=False):
        """Prepare everything that the first requests would otherwise wait for -> dict of numbers, for example graphs, seconds, MiB."""
        return {}

    @abstractmethod
    def prefill(self, s, tokens, loop_exit=False, hidden=False):
        """Read 1..PIECE tokens. -> logits after the last one, float32 [vocab], on the GPU. loop_exit=True is a faster, inexact mode (off unless asked for).
        hidden=True -> (logits, hidden states of all these tokens [n, ...]), the same rows as step(hidden=True) gives."""

    piece = 512             # most tokens that one prompt reads in one launch; prefill cuts longer pieces there
    wide = 0                # 1024 or 2048: prefill then also takes wide=N and reads whole groups of so many tokens (at most N) in one launch, with the same bits; 0 = this engine does not
    mixed = ()              # row counts of the launches that several prompts can share, ascending; () = this engine has none
    def prefill_many(self, items, hidden=False):
        """Read pieces of several prompts in one launch (docs/PREFILL_MANY.md). items = [(s, tokens)]: 1..min(chats, WIDTH) different sequences, each with more than WIDTH and at most `piece` tokens; a piece takes its tokens rounded up to 32 rows, all together at most mixed[-1] rows.
        -> logits [len(items), vocab], row i after the last token of item i; hidden=True -> (logits, [hidden states of item i, [n_i, ...]]).
        Every bit (logits, history, hidden states, what later calls give) is that of prefill(s, tokens) alone. EngineFull changes nothing, for no sequence."""
        raise NotImplementedError

    @abstractmethod
    def step(self, items, mask=None, budget=0, hidden=False, draw=None, logits=True):
        """One decoding step. items = [(s, [tokens])], every s at most once, every list non-empty, at most WIDTH tokens in total. All tokens are appended to their sequence;
        the caller removes rejected guesses with truncate. -> logits float32 [m, vocab], one row for every token in the order given: row i is the prediction for what FOLLOWS token i.
        mask: None, or uint32 [m, ceil(vocab / 32)] (numpy or tensor); token t is allowed in row i when bit t & 31 of mask[i, t >> 5] is set; others come back as -inf.
        draw: None, or one (temperature, key) for every token fed: then the engine also chooses the token that follows it, the best one at temperature 0, else the one with the largest logit / temperature + noise(key, token)
        (scheduler.noise): a draw from softmax(logits / temperature) that depends only on the key, 0 <= key < 2^64. -> (logits, hidden states, int32 [m] on the engine's device); what was not asked for is None. logits=False: only with draw, saves time.
        budget: 0 = exact. C > 0 = at most C different experts per layer in this step (inexact, only for --spec moe-budget).
        hidden=True -> (logits, hidden states before the output layer, float32 [m, ...]: [m, 2304], or [m, 4, 2304] = three loop exits and the final state).
        The rows of one sequence do not depend on which other sequences share the step, up to rounding (exact in fake.py)."""

    @abstractmethod
    def stats(self):
        """dict with at least: kv_used, kv_limit (bytes of GPU memory for sequences), launches, steps, prefill_tokens. Values that are dicts or numbers only."""

    @abstractmethod
    def cost(self, n, kv="auto"):
        """Estimated GPU bytes of one sequence of n tokens that shares nothing. Used to decide whether a chat or a snapshot fits. Must grow with n."""


class Speculator(ABC):
    """Guesses the next tokens of a chat (engine/speculator.py by the owner of **spec**). Guesses are checked by the scheduler: at every place it draws the token from the
    model's own distribution, with a random number fixed by (seed, place), and keeps going while that token equals the guess. For a fixed guess this is exactly rejection
    sampling, so the text never depends on the guesses, at any temperature: a bad guess costs only time. Called from the scheduler's thread.
    Order in one step: width(chats) once, propose() for each writing chat, Engine.step(budget=self.budget if anybody guessed else 0), accept() for each chat."""
    needs_hidden = False    # True: open() and accept() receive hidden states where the engine can give them
    window = 1024           # states of the prompt's last tokens that are worth passing to open()
    needs_top = 0           # k > 0: accept() receives the ids of the k best tokens of every row
    budget = 0              # Engine.step's expert budget for steps with guesses (0 = exact)

    @abstractmethod
    def open(self, key, tokens, hidden=None):
        """A chat starts writing; tokens = everything the engine has READ (without the first drawn token, which follows at once with accept(key, [token], 0, 0)).
        hidden: states of the last min(window, len(tokens)) of them, also after a start from the prefix cache; None only if needs_hidden is False."""

    @abstractmethod
    def propose(self, key, k, guide=None):
        """At most k guesses for what follows the tokens known so far -> list of ints; fewer or none when more would not pay. guide: None, or the chat's grammar.Guide:
        guide.valid(tokens) says how many of the tokens fit the grammar, guide.mask_after(tokens) gives the uint32 mask for the token after them. Guesses that do not fit are cut off."""

    @abstractmethod
    def accept(self, key, tokens, guessed, right, hidden=None, top=None, all_fed=None):
        """The chat grew by `tokens`; `guessed` guesses had been tried and the first `right` were correct. The guesser always knows the text up to and including the first token that has not been fed.
        hidden: one row for each of `tokens`; row 0 is the state of the last token known BEFORE this call. all_fed: the m tokens fed for this chat in this step, top: int32 [m, needs_top], every row, also
        after a wrong guess; both None for the first token, in a step that fed more than one certain token (the end of the thinking), when nothing was guessed by propose(), and after a break.
        A break: while too many chats write, the scheduler calls nothing for a chat; then one call (two, when it was so long that the oldest states are gone: those tokens come first, without hidden) brings everything missed."""

    @abstractmethod
    def close(self, key):
        """The chat ended. Unknown keys are ignored."""

    def width(self, chats):
        """Called once per step: how many guesses for one chat are worth it when `chats` chats write at once (0 = none)."""
        return max(0, WIDTH // max(1, chats) - 1)


class NoSpeculator(Speculator):
    """--spec off"""
    def open(self, key, tokens, hidden=None): pass
    def propose(self, key, k, guide=None): return []
    def accept(self, key, tokens, guessed, right, hidden=None, top=None, all_fed=None): pass
    def close(self, key): pass
    def width(self, chats): return 0


# What serve.py calls (please keep these names):
#   engine/model.py       load_engine(path, ctx=int, kv="auto|compact|fp16", hot_experts=float, chats=int) -> Engine      chats = most sequences at once (saved ones do not count); one more raises EngineFull
#   engine/speculator.py  load_speculator(engine, mode="exact|moe-budget", path=None, warm=int) -> Speculator
