"""chat.py : between OpenAI-style messages and tokens, both ways. No GPU, no model.
Tokenizer(dir): tokenizer.json + chat_template.jinja (the model's own data files). render(messages, tools, effort) -> tokens; text(ids) -> str.
Parser: tokens as the model writes them -> events (kind, value) for thinking, answer text and tool calls. StopText: cuts at stop strings. Budget: how long the model may think. Repeats: notices text going round in circles.

The format (from the template): every message is  <|message_X|> [name] <|content_KIND|> text <|end_message|>, the model's turn ends with <|content_model_end_sampling|>.
The model writes its own <|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|end_message|>; a tool call is <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>.
Safety: text from messages can never become a control token: "<|end_message|>" typed by a user is read as ordinary characters."""
import codecs, json, re
from pathlib import Path
import jinja2, jinja2.ext, jinja2.sandbox
import numpy as np
from tokenizers import Tokenizer as HF

MODEL, SYSTEM, TEXT, THINK, END, STOP, CALL, CALL_TEXT = 200001, 200002, 200004, 200008, 200010, 200006, 200049, 200057
NAMES = {MODEL: "<|message_model|>", SYSTEM: "<|message_system|>", TEXT: "<|content_text|>", THINK: "<|content_thinking|>", END: "<|end_message|>", STOP: "<|content_model_end_sampling|>", CALL: "<|content_invoke_tool_json|>", CALL_TEXT: "<|content_invoke_tool_text|>"}
STOPS = (STOP, 199999)
EFFORTS = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.45, "high": 0.8, "xhigh": 0.95, "max": 0.95}     # as in the template
BUDGETS = ((0.0, 0), (0.1, 1024), (0.2, 4096), (0.45, 12288), (0.8, 24576), (0.95, 65536))                       # effort -> most thinking tokens, our choice



class BadRequest(ValueError):
    """the client's mistake; the text is shown to it"""
    def __init__(self, text, param=None, code=None): super().__init__(text); self.param, self.code = param, code


def find_files(model_path=None, folder=None):
    """the folder with tokenizer.json and chat_template.jinja: the one given, else next to the model file, else assets/tokenizer here. Both files belong to the model's public repository"""
    here = Path(__file__).resolve().parents[1] / "assets/tokenizer"; near = [Path(model_path).absolute().parent, Path(model_path).resolve().parent] if model_path else []; look = [Path(folder)] if folder else list(dict.fromkeys([*near, *[d / "tokenizer" for d in near], here]))
    for d in look:
        if all((d / f).is_file() for f in ("tokenizer.json", "chat_template.jinja")): return d
    raise FileNotFoundError(f"tokenizer.json and chat_template.jinja not found in {' or '.join(map(str, look))}. Both are in the model's public repository, huggingface.co/FermionResearch/Neutrino-2: put them next to the model file or into {here}, or name their folder with --tokenizer")


class _Generation(jinja2.ext.Extension):
    """{% generation %}...{% endgeneration %} marks the model's own words for training; here it changes nothing"""
    tags = {"generation"}
    def parse(self, p): p.stream.skip(); return p.parse_statements(["name:endgeneration"], drop_needle=True)


def _raise(text): raise BadRequest(str(text), "messages")
def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False): return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=tuple(separators) if separators else None, sort_keys=sort_keys)


def _walk(x, f):
    if isinstance(x, str): return f(x)
    if isinstance(x, dict): return {f(k) if isinstance(k, str) else k: _walk(v, f) for k, v in x.items()}
    return [_walk(v, f) for v in x] if isinstance(x, (list, tuple)) else x


def _byte_table():
    """the usual byte-level alphabet: printable bytes stand for themselves, the others for characters from 256 up"""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]; t = {chr(b): b for b in keep}; n = 256
    for b in range(256):
        if b not in keep: t[chr(n)] = b; n += 1
    return t


class Tokenizer:
    def __init__(self, folder):
        self.folder = Path(folder); self.json = (self.folder / "tokenizer.json").read_text(); self.tk = HF.from_str(self.json); self.tk.encode_special_tokens = True   # control tokens only through _split
        env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, "jinja2.ext.loopcontrols"]); env.filters["tojson"] = _tojson; env.globals["raise_exception"] = _raise
        self.template = env.from_string((self.folder / "chat_template.jinja").read_text())
        added = {t["content"]: t["id"] for t in json.loads(self.json)["added_tokens"]}; self.special = added; self.vocab = max(added.values()) + 1
        self._split = re.compile("(" + "|".join(map(re.escape, added)) + ")"); b = _byte_table(); self.bytes = [b""] * self.vocab
        for w, i in self.tk.get_vocab(with_added_tokens=False).items(): self.bytes[i] = bytes(b[c] for c in w)
        for w, i in added.items(): self.bytes[i] = w.encode()

    def encode(self, text): return self.tk.encode(text, add_special_tokens=False).ids                    # plain text only, never control tokens
    def text(self, ids): return b"".join(self.bytes[i] for i in ids).decode("utf-8", "replace")

    def render(self, messages, tools=None, effort="medium"):
        """-> tokens of the whole prompt. With effort none it ends with <|message_model|><|content_text|>; with tools only with <|message_model|>, so that the model may start with a call."""
        messages = normalize(messages); seen = json.dumps([messages, tools], ensure_ascii=False); mark = next((chr(c) for c in range(0xE000, 0xF8FF) if chr(c) not in seen), None)
        if mark is None: raise BadRequest("the messages use every private character", "messages")
        hide = lambda s: s.replace("<|", mark); s = self.template.render(messages=_walk(messages, hide), tools=_walk(tools, hide) if tools else None, reasoning_effort=effort, add_generation_prompt=True)
        out = []
        for p in self._split.split(s):
            if p in self.special: out.append(self.special[p])
            elif p: out += self.encode(p.replace(mark, "<|"))
        return out[:-1] if tools and out[-2:] == [MODEL, TEXT] else out


def normalize(messages):
    """what clients send -> what the template expects: tool arguments as objects, no nulls. Raises BadRequest"""
    out = []
    for i, m in enumerate(messages):
        w = f"messages[{i}]"
        if not isinstance(m, dict): raise BadRequest(f"{w} must be an object", "messages")
        m = {k: v for k, v in m.items() if v is not None}; r = m.get("role")
        if r not in ("system", "developer", "user", "assistant", "tool"): raise BadRequest(f"{w}.role must be system, developer, user, assistant or tool", "messages")
        for k in ("name", "tool_call_id", "reasoning_content"):
            if k in m and not isinstance(m[k], str): raise BadRequest(f"{w}.{k} must be text", "messages")
        c = m.get("content", "")
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, str): parts.append(p); continue
                if not isinstance(p, dict) or p.get("type", "text") not in ("text", "input_text"): raise BadRequest(f"{w}.content: only text parts are supported", "messages")
                if not isinstance(p.get("text"), str): raise BadRequest(f"{w}.content: a text part needs text", "messages")
                parts.append(dict(type="text", text=p["text"]))
            c = parts
        elif not isinstance(c, str): raise BadRequest(f"{w}.content must be text or a list of parts", "messages")
        n = dict(role=r, content=c)
        for k in ("name", "tool_call_id", "reasoning_content"):
            if m.get(k): n[k] = m[k]
        if r == "assistant" and m.get("tool_calls"):
            if not isinstance(m["tool_calls"], list): raise BadRequest(f"{w}.tool_calls must be a list", "messages")
            n["tool_calls"] = []
            for t in m["tool_calls"]:
                f = t.get("function") if isinstance(t, dict) else None
                if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"]: raise BadRequest(f"{w}.tool_calls: every call needs function.name", "messages")
                a = f.get("arguments") or {}
                if isinstance(a, str):
                    try: a = json.loads(a) if a.strip() else {}
                    except (ValueError, RecursionError): raise BadRequest(f"{w}.tool_calls: arguments of {f['name']} are not JSON", "messages") from None
                if not isinstance(a, dict): raise BadRequest(f"{w}.tool_calls: arguments of {f['name']} must be an object", "messages")
                n["tool_calls"].append(dict(id=str(t.get("id") or ""), type="function", function=dict(name=f["name"], arguments=a)))
        out.append(n)
    return out


def shared_end(tokens):
    """length of the part of a prompt that other chats with the same system text and tools share: up to the effort line in front of the first message that is not from the system"""
    roles = {200000, MODEL, 200003}; last = 0
    for i, t in enumerate(tokens):
        if t == SYSTEM: last = i
        elif t in roles: break
    return last


def start_kind(prompt): return "text" if prompt[-2:] == [MODEL, TEXT] else "opened" if prompt[-1:] == [MODEL] else "fresh"


def effort_number(e):
    if isinstance(e, str): return EFFORTS[e.strip().lower()]
    return float(e)


def thinking_budget(effort, asked, max_tokens):
    """most tokens the model may think: the client's number or the effort's, but always leaving room for an answer (a quarter of max_tokens, at most 2,048)"""
    n = effort_number(effort)
    if n == 0: return 0
    b = asked if asked is not None else next(t for e, t in reversed(BUDGETS) if n >= e - 1e-9) or 1024
    return max(1, min(b, max_tokens - min(2048, max_tokens // 4)))


class Repeats:
    """Notices text that goes round in circles. add(token) -> None, or a short description.
    1. exact: the end of the text is one block written at least 3 times in a row, together at least `least` tokens.
    2. near: of the last `window` tokens, 70% of all runs of 8 tokens had already been written at least twice before that window (the same lines again and again with small changes)."""
    def __init__(self, least=128, copies=3, window=1024, every=16): self.t, self.least, self.copies, self.window, self.every, self.seen, self.done = [], least, copies, window, every, {}, 0

    def add(self, token):
        self.t.append(token); n = len(self.t)
        if n % self.every: return None
        while self.done < n - self.window - 8: k = tuple(self.t[self.done:self.done + 8]); self.seen[k] = self.seen.get(k, 0) + 1; self.done += 1
        if n < self.least: return None
        a = np.asarray(self.t[-4096:]); m = len(a); hit = np.flatnonzero((np.lib.stride_tricks.sliding_window_view(a[:-1], 8) == a[-8:]).all(1))
        for i in hit[::-1][:64]:                                                                           # distances to earlier copies of the last 8 tokens = possible block lengths
            p = m - 8 - int(i); d = np.flatnonzero(a[p:][::-1] != a[:-p][::-1]); run = int(d[0]) if len(d) else m - p
            if run + p >= max(self.copies * p, self.least): return f"the last {run + p} tokens repeat a block of {p}"
        if n % 256 == 0 and n >= 3 * self.window:
            w = self.t[-self.window:]; k = sum(self.seen.get(tuple(w[i:i + 8]), 0) >= 2 for i in range(self.window - 7))
            if k >= .7 * (self.window - 7): return f"{100 * k // (self.window - 7)}% of the last {self.window} tokens had been written at least twice before"
        return None


class StopText:
    """Passes text through and stops at the first stop string (which is not shown). push(text) -> (text that is safe to show, stopped?); flush() -> the rest"""
    def __init__(self, stops): self.stops, self.buf, self.hit = [s for s in stops if s], "", None

    def push(self, text):
        if not self.stops: return text, False
        self.buf += text; at = [(i, s) for s in self.stops if (i := self.buf.find(s)) >= 0]
        if at: i, self.hit = min(at, key=lambda x: (x[0], -len(x[1]))); out, self.buf = self.buf[:i], ""; return out, True
        hold = max((k for s in self.stops for k in range(1, min(len(s), len(self.buf) + 1)) if self.buf.endswith(s[:k])), default=0)
        out, self.buf = self.buf[:len(self.buf) - hold], self.buf[len(self.buf) - hold:]; return out, False

    def flush(self): out, self.buf = self.buf, ""; return out


class Parser:
    """push(token) -> list of events: ("think", text), ("text", text), ("call", name) starts a tool call, ("args", text) more of its arguments, ("args_end", whole arguments), ("end",) the model's turn is over.
    finish() -> events for whatever was still open when the writing was cut off. where: "head" (between messages) | "think" | "text" | "call".
    start: what the prompt ended with: "fresh" | "opened" (<|message_model|>) | "text" (<|message_model|><|content_text|>)."""
    HEAD = re.compile(r'\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"args"\s*:\s*', re.S)

    def __init__(self, tok, start="fresh"):
        self.tok, self.texts = tok, 0; self._head(); self.opened = start == "opened"
        if start == "text": self._start("text")

    def _head(self): self.where, self.opened, self.name = "head", False, []

    def _start(self, where):
        self.where = where; self.dec = codecs.getincrementaldecoder("utf-8")("replace"); self.raw, self.sent, self.args_at, self.plain = "", 0, None, False
        if where == "text": self.texts += 1; return [("text", "\n\n")] if self.texts > 1 else []
        return []

    def push(self, t):
        if t in STOPS: return self._close(True) + [("end",)]
        if t == END: return self._close(True)
        if t == MODEL: e = self._close(True); self.opened = True; return e                    # a new message without the end of the last one
        if self.where != "head": return self._more(self.tok.bytes[t]) if t not in NAMES else []
        if t == THINK: return self._start("think")
        if t == TEXT: return self._start("text")
        if t in (CALL, CALL_TEXT): self._start("call"); self.plain = t == CALL_TEXT; return []
        if self.opened: self.name.append(t); return []
        return self._start("text") + self._more(self.tok.bytes[t])                            # text without any header

    def _more(self, b, final=False):
        s = self.dec.decode(b, final)
        if self.where != "call": return [(self.where, s)] if s else []
        self.raw += s; e = []
        if self.args_at is None and not self.plain and (m := self.HEAD.match(self.raw)):
            try: e.append(("call", json.loads(m[1], strict=False))); self.args_at = m.end()
            except ValueError: self.plain = True                                               # "a\qb" is no JSON text: not the usual form, see _close
        if self.args_at is not None: e += self._show(self.raw[self.args_at:].rstrip().removesuffix("}"))   # the last } so far may be the one that closes the call, not the arguments
        return e

    def _show(self, args): new, self.sent = args[self.sent:], max(self.sent, len(args)); return [("args", new)] if new else []

    def _close(self, whole):
        if self.where == "head": self._head(); return []
        e = self._more(b"", True)
        if self.where == "call":
            if self.args_at is None:                                                          # not the usual form: hand over what there is
                e += [("call", self.tok.text(self.name).strip())]; args = json.dumps(dict(input=self.raw), ensure_ascii=False)
            else: args = self.raw[self.args_at:].rstrip(); args = args.removesuffix("}") if whole else args
            e += self._show(args) + [("args_end", args)]
        self._head(); return e

    def finish(self): return self._close(False)
