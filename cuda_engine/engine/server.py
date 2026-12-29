"""server.py : HTTP in front of the scheduler, OpenAI-compatible, standard library only.
POST /v1/chat/completions   messages, tools, tool_choice, parallel_tool_calls, response_format (text | json_object | json_schema | regex = our addition), temperature, top_p, seed, stop,
                            max_tokens or max_completion_tokens, stream, stream_options.include_usage, reasoning_effort, thinking_budget (tokens, our addition), repetition_penalty (1 = off, to 2),
                            repetition_window (the last tokens that count, 1 to 1048576, 0 = the whole text, 256 unless told otherwise), repetition_scope ("all" = words of prompt and answer count, the default; "answer" = only what is
                            written now, with thinking and tool calls). Control tokens count like all others: engine/brake.py. Fields about repetition that are not named here get a 400 (frequency_penalty and presence_penalty too, unless 0). Other fields are ignored.
GET /v1/models /health /metrics /    POST /v1/cache {messages, tools, reasoning_effort}: reads a prompt ahead, so that a later chat that starts the same begins at once    DELETE /v1/cache: forgets all remembered prompts
Thinking comes back as reasoning_content, next to content. The last streamed chunk and the whole answer also carry ncore_stats (times in seconds, tokens_per_s, guesses), and ncore_stuck {where, what} when the text went round in circles.
Safety: listens on 127.0.0.1 unless told otherwise, then refuses requests for other host names (web pages that point their name at this machine); no file is opened because of a request;
requests that a web page of another origin sends are refused, unless --allow-origin names it; sizes, types and numbers are checked; a bad request gets a 400 with a reason, an unforeseen error a 500, and the server goes on. A client that hangs up stops its chat."""
import html, ipaddress, json, math, queue, re, secrets, select, socket, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from . import chat as C
from .grammar import build, tool_specs
from .scheduler import Chat

MODEL_NAME, ORIGINAL = "neutrino-2", "neutrino-2-server.weights"      # the name of the original weights, and of their file as Fermion Research gives it out
MOST_WINDOW = 1 << 20
REPEATS = re.compile(r"repe|^rep[_-]|no_?rep|pen(alty)?[_-]?(window|last|scope)|(frequency|presence)[_-]?penalty|^dry[_-]", re.I)      # fields of other servers that ask for something like the brake
MOST_BODY, MOST_CONNECTIONS, MOST_MESSAGES, MOST_TOOLS = 32 << 20, 128, 10000, 512

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>smolcore</title>
<style>:root{color-scheme:light dark}body{font:16px/1.5 system-ui;max-width:44rem;margin:2rem auto;padding:0 1rem}textarea{width:100%;box-sizing:border-box;font:inherit;padding:.5rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}#think{opacity:.65;font-size:.9em}footer{margin-top:3rem;font-size:.85em}</style>
<h1>smolcore</h1><p>A local server for @MODEL@. Programs talk to it at <code>/v1/chat/completions</code>.</p>@ABOUT@
<form id="f"><label for="q">Your question</label><textarea id="q" rows="4" required></textarea><button>Ask</button></form><pre id="think"></pre><pre id="out" aria-live="polite"></pre>
<footer>Powered by Neutrino, Fermion Research</footer>
<script>f.onsubmit=async e=>{e.preventDefault();think.textContent=out.textContent="";try{const r=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({messages:[{role:"user",content:q.value}],stream:true,temperature:.6})});
if(!r.ok){out.textContent=(await r.json()).error.message;return}const d=r.body.pipeThrough(new TextDecoderStream()).getReader();let b="";for(;;){const{done,value}=await d.read();if(done)break;b+=value;let i;while((i=b.indexOf("\\n\\n"))>=0){const l=b.slice(6,i);b=b.slice(i+2);if(l=="[DONE]")return;const j=JSON.parse(l);if(j.error){out.textContent+=j.error.message;return}const c=(j.choices[0]||{}).delta||{};think.textContent+=c.reasoning_content||"";out.textContent+=c.content||""}}}catch(x){out.textContent+="\\n"+x}}</script></html>"""


def model_name(path):
    """the name in /v1/models, /health and every answer: neutrino-2 for the original file (or none), the name of the file for any other. A changed model must not call itself Neutrino-2"""
    return MODEL_NAME if not path or Path(path).name == ORIGINAL else Path(path).stem or MODEL_NAME


def about(name):
    """what a model other than the original says of itself, on the page and in the start message (wording fixed by the lead, 27 Dec 2026); the original: nothing"""
    return "" if name == MODEL_NAME else f"{name}: a smaller version of Neutrino-2, the model by Fermion Research. Not made or endorsed by Fermion Research."


def history(kv):
    """the line of the start message on how the history is stored, with its line end; 16 bits: nothing"""
    return "" if kv in ("auto", "fp16") else f"history: {kv}, old tokens with 4 bits. Answers are close to those of 16 bits but not the same\n"


def page(name): return PAGE.replace("@MODEL@", "Neutrino-2" if name == MODEL_NAME else html.escape(name), 1).replace("@ABOUT@", f"<p>{html.escape(about(name))}</p>" if about(name) else "", 1)


# ---- checking a request
def _number(b, k, low, high, default, whole=False):
    v = b.get(k)
    if v is None: return default
    if isinstance(v, bool) or not isinstance(v, int if whole else (int, float)) or not low <= v <= high or not math.isfinite(v): raise C.BadRequest(f"{k} must be a {'whole ' if whole else ''}number from {low} to {high}", k)
    return v


def _flag(b, k, default=False):
    v = b.get(k)
    if v is not None and not isinstance(v, bool): raise C.BadRequest(f"{k} must be true or false", k)
    return default if v is None else v


def _answer(rf):
    """response_format -> None | ("json", schema, lenient) | ("regex", pattern)"""
    if rf is None: return None
    kind = rf.get("type") if isinstance(rf, dict) else None
    if kind == "text": return None
    if kind == "json_object": return "json", {"type": "object"}, True
    if kind == "json_schema":
        j = rf.get("json_schema"); s = j.get("schema") if isinstance(j, dict) else None
        if not isinstance(s, dict): raise C.BadRequest("response_format.json_schema.schema must be an object", "response_format")
        return "json", s, j.get("strict") is not True
    if kind == "regex":
        if not isinstance(rf.get("pattern"), str) or not 0 < len(rf["pattern"]) <= 20000 or "\n" in rf["pattern"]: raise C.BadRequest("response_format.pattern must be a regular expression in one line", "response_format")
        return "regex", rf["pattern"]
    raise C.BadRequest("response_format.type must be text, json_object, json_schema or regex", "response_format")


class Api:
    """turns a checked request into a Chat, and a Chat's events into OpenAI objects"""
    def __init__(self, scheduler, tokenizer, grammars, name=MODEL_NAME, kv="auto", penalty=1.0, window=256): self.window = window; self.s, self.tok, self.g, self.name, self.kv, self.penalty, self.started = scheduler, tokenizer, grammars, name, kv, penalty, int(time.time())

    def prompt(self, b):
        m = b.get("messages")
        if not isinstance(m, list) or not m: raise C.BadRequest("messages must be a list with at least one message", "messages")
        if len(m) > MOST_MESSAGES: raise C.BadRequest(f"at most {MOST_MESSAGES} messages", "messages")
        tools = b.get("tools")
        if tools is not None and (not isinstance(tools, list) or len(tools) > MOST_TOOLS): raise C.BadRequest(f"tools must be a list of at most {MOST_TOOLS}", "tools")
        tools = tools or None
        e = b.get("reasoning_effort")
        if e is None: e = "medium"
        if isinstance(e, bool) or not (isinstance(e, str) and e.strip().lower() in C.EFFORTS or isinstance(e, (int, float)) and 0 <= e <= .99): raise C.BadRequest(f"reasoning_effort must be one of {', '.join(C.EFFORTS)} or a number from 0 to 0.99", "reasoning_effort")
        specs = tool_specs(tools or ()); p = self.tok.render(m, tools, e); ctx = self.s.e.max_ctx
        if len(p) >= ctx: raise C.BadRequest(f"the prompt has {len(p)} tokens, the context {ctx}", "messages", "context_length_exceeded")
        return p, specs, e

    def chat(self, b):
        if _number(b, "n", 1, 128, 1, True) != 1: raise C.BadRequest("only n = 1 is supported", "n")
        p, specs, e = self.prompt(b); room = self.s.e.max_ctx - len(p); limit = _number(b, "max_completion_tokens", 1, 1 << 31, None, True) or _number(b, "max_tokens", 1, 1 << 31, None, True) or room; limit = min(limit, room)
        stop = b.get("stop"); stop = [stop] if isinstance(stop, str) else [] if stop is None else stop
        if not isinstance(stop, list) or len(stop) > 16 or any(not isinstance(s, str) or len(s) > 1000 for s in stop): raise C.BadRequest("stop must be a text or a list of at most 16 texts", "stop")
        choice = b.get("tool_choice"); choice = "auto" if choice is None else choice
        if isinstance(choice, dict): f = choice.get("function"); choice = f.get("name") if isinstance(f, dict) else choice.get("name"); named = True
        else: named = False
        if not isinstance(choice, str) or (choice not in [t["name"] for t in specs] if named else choice not in ("auto", "none", "required") or choice == "required" and not specs): raise C.BadRequest("tool_choice must be auto, none, required or name one of the tools", "tool_choice")
        if named and choice in ("auto", "none", "required"): specs = [t for t in specs if t["name"] == choice]; choice = "required"
        answer = _answer(b.get("response_format")); parallel = _flag(b, "parallel_tool_calls", True); think = C.effort_number(e) > 0; guide = None
        if specs or answer:
            f = lambda tools: build(tools, choice, answer, parallel, think, C.start_kind(p)); guide = self.g.compile(f(specs), f([dict(t, schema={}) if t["lenient"] else t for t in specs]) if any(t["lenient"] and t["schema"] for t in specs) else None)
        budget = C.thinking_budget(e, _number(b, "thinking_budget", 1, 1 << 31, None, True), limit); seed = _number(b, "seed", -(1 << 63), (1 << 64) - 1, None, True)
        for k, v in b.items():
            if REPEATS.search(k) and k not in ("repetition_penalty", "repetition_window", "repetition_scope") and v is not None and not (k in ("frequency_penalty", "presence_penalty") and v == 0): raise C.BadRequest(f"{k[:60]} is not supported: leave it out{' or send 0' if k in ('frequency_penalty', 'presence_penalty') else ''}, or use repetition_penalty (1 to 2) with repetition_window", k[:60])
        scope = b.get("repetition_scope"); scope = "all" if scope is None else scope
        if scope not in ("all", "answer"): raise C.BadRequest("repetition_scope must be all or answer", "repetition_scope")
        return Chat(p, limit, float(_number(b, "temperature", 0, 100, 1.0)), float(_number(b, "top_p", 0, 1, 1.0)), secrets.randbits(63) if seed is None else seed, stop, guide, budget if think else None, self.kv, closes=answer is not None, penalty=float(_number(b, "repetition_penalty", 1, 2, self.penalty)), scope=scope, window=_number(b, "repetition_window", 0, MOST_WINDOW, self.window, True))

    def stats(self, d, c):
        r = {k: d[k] for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "queued_s", "read_s", "first_token_s", "write_s", "tokens_per_s", "steps", "guessed")}; r["guessed_right"] = d["right"]
        if d["guessed"]: r["tokens_a_step"] = round((d["completion_tokens"] - 1) / max(1, d["steps"]), 3)
        return r

    def usage(self, d): return dict(prompt_tokens=d["prompt_tokens"], completion_tokens=d["completion_tokens"], total_tokens=d["prompt_tokens"] + d["completion_tokens"], prompt_tokens_details=dict(cached_tokens=d["cached_tokens"]), completion_tokens_details=dict(reasoning_tokens=d["thinking_tokens"]))

    def deltas(self, events):
        """events -> (delta or None, done dict or None); raises the chat's error"""
        n = -1
        for k, *v in events:
            if k == "error": raise v[0]
            if k == "done": yield None, v[0]
            elif k == "think": yield dict(reasoning_content=v[0]), None
            elif k == "text": yield dict(content=v[0]), None
            elif k == "call": n += 1; yield dict(tool_calls=[dict(index=n, id="call_" + secrets.token_hex(12), type="function", function=dict(name=v[0], arguments=""))]), None
            elif k == "args": yield dict(tool_calls=[dict(index=n, function=dict(arguments=v[0]))]), None

    def status(self):
        s = self.s.stats(); return dict(status="ok" if self.s.healthy else "error", engine="ncore", model=self.name, context=self.s.e.max_ctx, history=self.kv, active=s["active"], waiting=s["waiting"], history_gib=round(s.get("kv_used", 0) / 2**30, 3))


def whole(deltas):
    """all deltas of a chat -> (message, done)"""
    m = dict(role="assistant", content=None); calls = []; done = None
    for d, e in deltas:
        if e: done = e; continue
        for k in ("content", "reasoning_content"):
            if k in d: m[k] = (m.get(k) or "") + d[k]
        for t in d.get("tool_calls", ()):
            if "id" in t: calls.append(dict(id=t["id"], type="function", function=dict(t["function"])))
            else: calls[t["index"]]["function"]["arguments"] += t["function"]["arguments"]
    if calls: m["tool_calls"] = calls
    elif m["content"] is None: m["content"] = ""
    return m, done


# ---- HTTP
class Gone(Exception): pass
LOCAL = ("localhost", "127.0.0.1", "::1")


def origin(s):
    """what a browser names as the sender of a request, "https://chat.example:8443" -> (scheme, host, port); None if it is not of this form, such as "null" (a file, a sandboxed frame)"""
    s = s.strip().lower()
    if not s.isprintable() or " " in s: return None
    try: u = urlsplit(s); port = u.port
    except ValueError: return None
    if u.scheme not in ("http", "https") or not u.hostname or u.path or u.query or u.fragment or "@" in u.netloc: return None
    return u.scheme, u.hostname, port or dict(http=80, https=443)[u.scheme]


def is_ip(h):
    try: ipaddress.ip_address(h); return True
    except ValueError: return False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"; server_version = "smolcore"; sys_version = ""; timeout = 60
    def log_message(self, *a): pass

    def _send(self, code, body, kind="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8", "replace"); self.send_response(code); self.send_header("Content-Type", kind + ("; charset=utf-8" if kind != "application/json" else "")); self.send_header("Content-Length", str(len(b)))
        if code >= 400: self.send_header("Connection", "close"); self.close_connection = True
        self.end_headers(); self.wfile.write(b)

    def _error(self, code, text, kind="invalid_request_error", param=None, name=None): self._send(code, dict(error=dict(message=text, type=kind, param=param, code=name)))

    def _host_ok(self):
        if not self.server.local: return True
        h = (self.headers.get("Host") or "localhost").strip().lower(); h = h[1:h.find("]")] if h.startswith("[") else h.rsplit(":", 1)[0]
        return h in (*LOCAL, "")

    cors = None                                                                              # the origin named by --allow-origin that sent this request: only such a page may read the answers
    def _origin_ok(self):
        """browsers name the page that sends a request; programs do not. Local pages, the pages of --allow-origin, and, when the server listens for other machines, its own page under its number (not under a name: a foreign page can point its name here)"""
        self.cors = None; L = self.headers.get_all("Origin")
        if not L: return True
        o = origin(L[0]) if len(L) == 1 else None
        if o is None: return False
        if o in self.server.origins: self.cors = L[0].strip(); return True
        return o[1] in LOCAL or (not self.server.local and is_ip(o[1]) and origin("http://" + (self.headers.get("Host") or "")) == o)

    def end_headers(self):
        if self.cors:
            self.send_header("Access-Control-Allow-Origin", self.cors); self.send_header("Vary", "Origin")
            if self.command == "OPTIONS":
                h = self.headers.get("Access-Control-Request-Headers") or ""; self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE"); self.send_header("Access-Control-Allow-Headers", h if re.fullmatch(r"[A-Za-z0-9_, -]{1,2000}", h) else "Content-Type, Authorization")
        super().end_headers()

    def _guard(self, f):
        try:
            if not self._host_ok(): return self._error(403, "this server only answers to localhost")
            if not self._origin_ok(): return self._error(403, "web pages of other origins may not use this server. To let one in, start it with --allow-origin and the origin of the page")
            f()
        except C.BadRequest as x: self._safely(lambda: self._error(400, str(x), param=x.param, name=x.code))
        except (Gone, ConnectionError, TimeoutError): self.close_connection = True
        except Exception: traceback.print_exc(); self._safely(lambda: self._error(500, "internal error", "server_error"))

    def _safely(self, f):
        try:
            if self.streaming: self._chunk(b"")
            else: f()
        except OSError: pass
        self.close_connection = True

    streaming = False
    def do_GET(self): self.streaming = False; self._guard(self._get)
    def do_POST(self): self.streaming = False; self._guard(self._post)
    def do_DELETE(self): self.streaming = False; self._guard(self._delete)
    def do_OPTIONS(self): self.streaming = False; self._guard(lambda: self._send(200, b"", "text/plain") if self.cors else self._error(501, "OPTIONS is only for pages named with --allow-origin"))

    def _get(self):
        a = self.server.api; p = self.path.split("?")[0].rstrip("/") or "/"
        if p == "/": self._send(200, page(a.name).encode(), "text/html")
        elif p == "/health": s = a.status(); self._send(200 if s["status"] == "ok" else 503, s)
        elif p == "/v1/models": self._send(200, dict(object="list", data=[dict(id=a.name, object="model", created=a.started, owned_by="Powered by Neutrino, Fermion Research", context=a.s.e.max_ctx)]))
        elif p == "/metrics": self._send(200, "".join(f"# TYPE ncore_{k} {'counter' if k in a.s.totals or k.startswith('cache_') and k not in ('cache_snapshots', 'cache_cpu_bytes', 'cache_cpu_peak', 'cache_cpu_limit') else 'gauge'}\nncore_{k} {v}\n" for k, v in a.s.stats().items()).encode(), "text/plain; version=0.0.4")
        else: self._error(404, f"no such page: {p[:100]}")

    def _delete(self):
        p = self.path.split("?")[0].rstrip("/"); a = self.server.api
        if p != "/v1/cache": return self._error(404, f"no such page: {p[:100]}")
        if (self.headers.get("Content-Length") or "0") != "0" or self.headers.get("Transfer-Encoding"): self.close_connection = True; raise C.BadRequest("DELETE takes no body")
        self._send(200, dict(dropped=a.s.ask(a.s.cache.clear)))

    def _body(self):
        if self.headers.get("Transfer-Encoding"): self.close_connection = True; raise C.BadRequest("send the body with a Content-Length")
        n = self.headers.get("Content-Length") or ""
        if not (n.isascii() and n.isdigit()): raise C.BadRequest("Content-Length is missing")
        if len(n) > 12 or int(n) > MOST_BODY: raise C.BadRequest(f"the body may have at most {MOST_BODY} bytes")
        if (self.headers.get("Content-Type") or "application/json").split(";")[0].strip().lower() != "application/json": raise C.BadRequest("Content-Type must be application/json")
        raw = self.rfile.read(int(n))
        if len(raw) < int(n): raise Gone
        def no(x): raise ValueError(x)
        try: b = json.loads(raw, parse_constant=no); json.dumps(b, ensure_ascii=False).encode()      # the second half refuses broken characters (lone surrogates)
        except (ValueError, RecursionError): raise C.BadRequest("the body is not valid JSON") from None
        if not isinstance(b, dict): raise C.BadRequest("the body must be a JSON object")
        return b

    def _post(self):
        a = self.server.api; p = self.path.split("?")[0].rstrip("/")
        if p not in ("/v1/chat/completions", "/v1/cache"): return self._error(404, f"no such page: {p[:100]}")
        b = self._body()
        try:
            if p == "/v1/cache": t = a.prompt(b)[0]; c = Chat(t, 0, kv=a.kv)
            else: c = a.chat(b); stream = _flag(b, "stream"); o = b.get("stream_options"); usage = isinstance(o, dict) and o.get("include_usage") is True
        except RecursionError: raise C.BadRequest("the request is nested too deeply") from None
        if not a.s.submit(c): return self._error(429, "too many chats are waiting, try again later", "rate_limit_error")
        try:
            e = self._events(c)
            if p == "/v1/cache": d = whole(a.deltas(e))[1]; return self._send(200, {k: d[k] for k in ("prompt_tokens", "cached_tokens", "read_s")})
            base = dict(id="chatcmpl-" + secrets.token_hex(12), created=int(time.time()), model=a.name)
            if stream: self._stream(a, a.deltas(e), base, usage)
            else:
                m, d = whole(a.deltas(e)); r = dict(base, object="chat.completion", choices=[dict(index=0, message=m, finish_reason=d["reason"], logprobs=None)], usage=a.usage(d), ncore_stats=a.stats(d, c))
                self._send(200, dict(r, ncore_stuck=d["stuck"]) if d["stuck"] else r)
        finally:
            if c.state != "done": a.s.cancel(c)

    def _events(self, c):
        """the chat's events as they come; raises Gone when the client has hung up"""
        looked = time.monotonic()
        while True:
            try: e = c.events.get(timeout=.25)
            except queue.Empty: e = None
            if time.monotonic() - looked > .25 or e is None:
                looked = time.monotonic()
                if select.select([self.connection], [], [], 0)[0]:
                    try:
                        if self.connection.recv(1, socket.MSG_PEEK) == b"": raise Gone
                    except OSError: raise Gone from None
            if e is None: continue
            yield e
            if e[0] in ("done", "error"): return

    def _chunk(self, b): self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b)); self.wfile.flush()

    def _stream(self, a, deltas, base, usage):
        base = dict(base, object="chat.completion.chunk"); put = lambda x: self._chunk(b"data: " + json.dumps(x, ensure_ascii=False).encode("utf-8", "replace") + b"\n\n"); part = lambda d, r=None: dict(base, choices=[dict(index=0, delta=d, finish_reason=r)])
        first = next(deltas)                                                                 # errors before the first word still get a proper status code
        self.send_response(200); self.send_header("Content-Type", "text/event-stream; charset=utf-8"); self.send_header("Cache-Control", "no-cache"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers(); self.streaming = True
        put(part(dict(role="assistant", content="")))
        try:
            for d, e in (x for xs in ([first], deltas) for x in xs):
                if e is None: put(part(d)); continue
                last = dict(part({}, e["reason"]), ncore_stats=a.stats(e, None))
                if e["stuck"]: last["ncore_stuck"] = e["stuck"]
                put(last)
                if usage: put(dict(base, choices=[], usage=a.usage(e)))
        except (Gone, OSError): raise
        except Exception as x: put(dict(error=dict(message=str(x) if isinstance(x, C.BadRequest) else "internal error", type="server_error")))
        self._chunk(b"data: [DONE]\n\n"); self._chunk(b"")


class Server(ThreadingHTTPServer):
    daemon_threads = True; allow_reuse_address = True; request_queue_size = 128
    def __init__(self, address, api, origins=()):
        """origins: web pages of other origins that may use the server, as origin() gives them"""
        self.origins = set(origins)
        self.api, self.local, self.slots = api, address[0] in LOCAL, threading.BoundedSemaphore(MOST_CONNECTIONS); self.address_family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET; super().__init__(address, Handler)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            try: request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError: pass
            return self.shutdown_request(request)
        super().process_request(request, address)

    def process_request_thread(self, request, address):
        try: super().process_request_thread(request, address)
        finally: self.slots.release()

    def handle_error(self, request, address): pass                                           # a broken connection is not news; everything else is reported in _guard
