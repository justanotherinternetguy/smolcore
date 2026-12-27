"""grammar.py : makes the model's output fit a JSON schema, a regular expression or the declared tools. Uses llguidance (MIT, one package, no dependencies), which walks the grammar on the CPU.

build(...) writes ONE grammar for everything the model may write in its turn, control tokens included (thinking, answer, tool calls), so no separate switching is needed.
Grammars.compile(text) -> Future[Guide], in a thread, while the GPU reads the prompt; finished ones are kept and copied.
Guide: the place in the grammar of one chat. rows(guesses) -> masks for the next token and for the token after every guess; consume(tokens); rollback(n); valid(tokens); mask_after(tokens); forced(); closing(limit).
Masks: uint32 [ceil(vocab / 32)], bit t & 31 of word t >> 5 = token t is allowed. llguidance releases Python's lock while it works, so masks are made while the GPU computes."""
import json, re, threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from llguidance import LLMatcher, LLParserLimits, LLTokenizer
from .chat import BadRequest, CALL, END, MODEL, NAMES, STOP, TEXT, THINK

COMPACT = dict(whitespace_flexible=False, item_separator=",", key_separator=":")          # tool arguments: exactly the form of the chat template. lenient: rules llguidance cannot check (uniqueItems, not) are left out
LOOSE = dict(whitespace_pattern=r"[\x20\x0A\x0D\x09]{1,64}")                               # JSON answers: spaces and new lines, but not without end
TOOL_NAME = re.compile(r"[^\s<>|\"\\]{1,128}")


def _sorted(x):
    """the template shows schemas with sorted keys and writes arguments sorted; the grammar asks for properties in the order of the schema, so sort them"""
    if isinstance(x, dict): return {k: ({p: _sorted(v[p]) for p in sorted(v)} if k == "properties" and isinstance(v, dict) else _sorted(v)) for k, v in x.items()}
    return [_sorted(v) for v in x] if isinstance(x, list) else x


_YEAR, _LEAP = "(?:[0-9]{3}[1-9]|[0-9]{2}[1-9]0|[0-9][1-9]00|[1-9]000)", "(?:[0-9]{2}(?:0[48]|[2468][048]|[13579][26])|(?:0[48]|[2468][048]|[13579][26])00)"
REAL_DATE = f"^(?:{_YEAR}-(?:0[13-9]|1[0-2])|{_YEAR}-02-(?:[01][0-9]|2[0-8])|{_LEAP}-02-29)"


def _dates(x):
    """llguidance's formats date and date-time accept 29 February in every year, and the year 0000, which most programs refuse: a pattern next to the format closes that"""
    if isinstance(x, list): return [_dates(v) for v in x]
    if not isinstance(x, dict): return x
    y = {k: v if k in ("enum", "const", "default", "examples") else {n: _dates(s) for n, s in v.items()} if k in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas") and isinstance(v, dict) else _dates(v) for k, v in x.items()}
    if x.get("format") in ("date", "date-time"):
        if "pattern" not in y: y["pattern"] = REAL_DATE
        else: y["allOf"] = [*(y.get("allOf") or []), dict(type="string", pattern=REAL_DATE)]
    return y


def _json(schema, options): return "%json " + json.dumps(dict(_dates(schema), **{"x-guidance": options}))


def tool_specs(tools):
    """[{name, schema}] from OpenAI-style tools; BadRequest if they are not"""
    out = []
    for i, t in enumerate(tools):
        f = t.get("function", t) if isinstance(t, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not TOOL_NAME.fullmatch(f["name"]): raise BadRequest(f"tools[{i}]: a tool needs function.name (1 to 128 characters without spaces, quotes or <>|)", "tools")
        if f["name"] in (o["name"] for o in out): raise BadRequest(f"tools[{i}]: two tools are called {f['name']}", "tools")
        p = f.get("parameters") or {}
        if not isinstance(p, dict): raise BadRequest(f"tools[{i}]: parameters must be a JSON schema object", "tools")
        if f.get("description") is not None and not isinstance(f["description"], str): raise BadRequest(f"tools[{i}]: description must be text", "tools")
        out.append(dict(name=f["name"], schema=_sorted(p) if f.get("strict") is not False else {}, lenient=f.get("strict") is not True))
    return out


def build(tools=(), choice="auto", answer=None, parallel=True, think=True, start="fresh"):
    """-> grammar text (Lark dialect of llguidance).  tools: from tool_specs. choice: auto | none | required | a tool's name. answer: None (free) | ("json", schema, lenient) | ("regex", pattern).
    start: what the prompt ends with: "fresh" (nothing) | "opened" (<|message_model|>) | "text" (<|message_model|><|content_text|>)"""
    M, r = NAMES[MODEL], ["%llguidance {}", "FREE: /(?s:.*)/", f"think: {NAMES[THINK]} FREE {NAMES[END]}"]
    if answer is None: r.append("body: FREE")
    elif answer[0] == "json": r.append("body: " + _json(answer[1], dict(LOOSE, lenient=answer[2])))
    else: r += ["body: PATTERN", "PATTERN: /" + re.sub(r"(?<!\\)((?:\\\\)*)/", r"\1\\/", answer[1]) + "/"]
    r.append(f"text: {NAMES[TEXT]} body {NAMES[END]}"); calls = []
    if choice != "none":
        for i, t in enumerate(tools):
            if choice not in ("auto", "required", t["name"]): continue
            n = json.dumps(t["name"], ensure_ascii=False); head = json.dumps('{"name":' + n + ',"args":', ensure_ascii=False)
            s = t["schema"] if t["schema"].get("type") == "object" or not t["schema"] else {"allOf": [t["schema"], {"type": "object"}]}
            r += [f'call{i}: {M} {n} {NAMES[CALL]} {head} args{i} "}}" {NAMES[END]}'.replace(M + " ", "", 1), f"args{i}: " + _json(s or {"type": "object"}, dict(COMPACT, lenient=t["lenient"]))]; calls.append(f"call{i}")
    ends = ["text"] if choice in ("auto", "none") else []
    if calls: r.append("call: " + " | ".join(calls)); ends.append(f"call ({M} call)*" if parallel else "call")
    before = (["think"] if think else []) + (["text"] if answer is None and choice in ("auto", "none") else [])
    r += [f"turn: {f'(({chr(124).join(before)}) {M})* ' if before else ''}({' | '.join(ends)})", "start: " + dict(fresh=f"{M} turn", opened="turn", text=f"body {NAMES[END]}")[start]]
    return "\n".join(r) + "\n"


class Guide:
    def __init__(self, matcher, tok): self.m, self.tok, self.words = matcher, tok, (tok.vocab + 31) // 32

    def copy(self): return Guide(self.m.deep_copy(), self.tok)
    def _fill(self, row): self.m.unsafe_compute_mask_ptr(row.ctypes.data, row.nbytes)

    def rows(self, guesses=()):
        """-> (uint32 [1 + k, words], k): masks for the next token and after each of the first k guesses, where k = how many of the guesses fit (the same number as valid()). The place does not move.
        The end-of-sampling token fits where the text may end; it is not given to the matcher, nothing fits after it, and the row after it (never drawn from: the chat has ended) allows everything."""
        out = np.zeros((1 + len(guesses), self.words), np.uint32); k = end = 0
        for i in range(len(guesses) + 1):
            self._fill(out[i])
            if i < len(guesses) and guesses[i] == STOP and out[i][STOP >> 5] >> np.uint32(STOP & 31) & 1: end = 1; out[i + 1] = 0xFFFFFFFF; break
            if i == len(guesses) or guesses[i] == STOP or self.m.try_consume_tokens([guesses[i]]) != 1: break
            k += 1
        if k: self.m.rollback(k)
        if self.m.is_error(): raise RuntimeError("grammar: " + self.m.get_error()[:200])
        return out[:1 + k + end], k + end

    def mask_after(self, tokens=()): r, k = self.rows(list(tokens)); return r[-1] if k == len(tokens) else np.zeros(self.words, np.uint32)
    def valid(self, tokens):
        t = list(tokens); t = t[:t.index(STOP) + 1] if STOP in t else t; n = self.m.validate_tokens(t)
        return n if n < len(t) or not t or t[-1] != STOP else self.rows(t)[1]               # validate_tokens and the masks may differ on where the text may end: the masks decide

    def consume(self, tokens):
        if not self.m.consume_tokens(list(tokens)): raise RuntimeError("grammar: " + self.m.get_error()[:200])

    def rollback(self, n):
        if n and not self.m.rollback(n): raise RuntimeError("grammar: cannot go back")

    def forced(self): return self.m.compute_ff_tokens()                                     # tokens that are the only possible continuation
    def complete(self): return self.m.is_accepting()

    def closing(self, limit):
        """a short way to finish the grammar from here -> tokens, or None if none was found within `limit`. For answers that reach the length limit: the JSON stays valid."""
        g, out = self.copy(), []
        while len(out) <= limit:
            if g.complete(): return out
            t = g.forced()
            if not t:
                a, _ = g.rows(); a = a[0]; ok = lambda i: a[i >> 5] >> np.uint32(i & 31) & 1; t = next(([i] for i in self.tok.closers if ok(i)), None)
                if t is None:
                    i = np.flatnonzero(np.unpackbits(a.view(np.uint8), bitorder="little")); t = [int(i[0])] if len(i) else None
                if t is None: return None
            g.consume(t); out += t
        return None


class Grammars:
    """one per server. threads: how many CPU threads compile grammars and make masks"""
    def __init__(self, tokenizer, threads=2, keep=64):
        self.vocab = tokenizer.vocab; self.ll = LLTokenizer(tokenizer.json, n_vocab=self.vocab, eos_token=STOP); self.pool = ThreadPoolExecutor(threads, "grammar"); self.keep, self.done, self.lock = keep, OrderedDict(), threading.Lock()
        one = lambda s: next(iter(tokenizer.encode(s)))
        self.closers = [END, TEXT, *map(one, ['"', "}", "]", "1", "0", "null", "true", "false", ":", ",", "{", "[", "a", "-", "."])]

    def compile(self, text, plan_b=None):
        """-> Future of a Guide at the start; it raises BadRequest if the schema or pattern cannot be used, or uses the grammar plan_b (looser tool arguments) if there is one"""
        with self.lock:
            f = self.done.get(text)
            if f is None: f = self.done[text] = self.pool.submit(self._compile, text, plan_b)
            self.done.move_to_end(text)
            while len(self.done) > self.keep: self.done.popitem(last=False)
        return f

    def _compile(self, text, plan_b=None):
        m = LLMatcher(self.ll, LLMatcher.grammar_from_lark(text), log_level=0, limits=LLParserLimits(verbose_errors=False)); g = Guide(m, self)
        if m.is_error() and plan_b: return self._compile(plan_b)
        if m.is_error(): raise BadRequest("this schema or pattern is not supported: " + m.get_error().split("\n")[0][:300])
        g.rows(); return g                                                                 # the first mask builds the tables: do it here, not in the first step
