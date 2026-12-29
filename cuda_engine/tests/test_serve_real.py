"""test_serve_real.py : the server on the real engine. In pieces of at most 120 s, in ~/lab:  bash gpu.sh 120 'python -m cuda_engine.tests.test_serve_real PIECE [serve options]'
  guess TEMP [arm ...]   audit item 1: tokens and right guesses a step through the scheduler on the 12 questions of guess36, 200 tokens each, against speculator.generate on the same engine and guesser.
                         arms: server (nothing remembered) | resumed (every prompt from the prefix cache) | generate | blind (the prompt's states withheld, as before the repair); the word long: 4 questions behind about 3,700 tokens of notes
  features [short]       audit item 16: streaming, remembered prefix, JSON schema, tool call, cancelling, guesses taken back, 4 chats at once, all over HTTP; short: one JSON answer, nothing about taken-back guesses, no comparison of the 4 chats with each alone
  grammar [arm ...]      audit item 15: right guesses in JSON answers and tool calls; arms: with (the helper chooses among allowed tokens) | without (it does not; wrong ones are cut afterwards)
  same                   deep review 5.4: guessing off and on give the same answer where nothing compared them before: an answer past 1,100 tokens (older history sealed), top_p, a JSON schema, tool calls, and a prompt from the prefix cache; all above temperature 0
  door [FILE]            the start of a user who gives nothing but a model file: python -m cuda_engine.serve --model FILE as a process of its own, so without a helper (all other pieces add one), one streamed answer, the model's name, and the end by SIGTERM. At most 60 s
                         With NCORE_CACHE=FOLDER also: how many kernels this start compiles; none is allowed. Fill the folder first, without the card, with setup.py alone: NCORE_CACHE=FOLDER python -m cuda_engine.setup --arch sm_120
Every line of numbers also goes to results/ncore_serve_real.jsonl. Last line REAL-TEST-OK, or exit 1. The questions are practice questions of our own or of guess36, none from an exam."""
import http.client, json, sys, threading, time
import jsonschema
from cuda_engine import serve
from cuda_engine.engine import chat as C, scheduler as S, speculator as SP

DRAFT = str(__import__("pathlib").Path.home() / "models36/neutrino-2-draft-server.weights"); W = str(__import__("pathlib").Path.home() / ".fermion/models/neutrino-2-server.weights"); BAD = []
def check(name, ok, note=""): print(("ok   " if ok else "FAIL ") + name + (f"   {note}" if note != "" else ""), flush=True); ok or BAD.append(name)
def note(**k): print("    ", json.dumps(k), flush=True); open("results/ncore_serve_real.jsonl", "a").write(json.dumps(dict(k, at=round(time.time()), args=sys.argv[1:])) + "\n")
def user(s): return dict(role="user", content=s)
COMPILED = []
def listen():
    """from now on COMPILED names every kernel file that this process compiles instead of finding it stored"""
    from cuda_engine import nv; real = nv.r.nvrtcCreateProgram; nv.r.nvrtcCreateProgram = lambda src, name, *a: (COMPILED.append(name.decode()), real(src, name, *a))[1]
def start(extra):
    listen()
    for port in range(18000, 18100):
        a = serve.options(["--model", W, "--port", str(port), "--ctx", "16k", *(["--drafter", DRAFT] if "--drafter" not in extra else []), *extra])
        try: __import__("socket").create_server(("127.0.0.1", port)).close(); break
        except OSError: continue
    web, s = serve.make(a); s.start(); threading.Thread(target=web.serve_forever, daemon=True).start(); note(what="start", compiled=dict(__import__("collections").Counter(COMPILED)), **s.started); return a, web, s
def post(port, b, path="/v1/chat/completions"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=100); c.request("POST", path, json.dumps(b), {"content-type": "application/json"}); r = c.getresponse(); x = r.read(); c.close(); return r.status, x
def ask(port, **b): s, x = post(port, b); assert s == 200, x[:300]; return json.loads(x)
def stream(port, **b):
    s, x = post(port, dict(b, stream=True, stream_options=dict(include_usage=True))); assert s == 200, x[:300]; l = [y[6:] for y in x.decode().split("\n\n") if y]; assert l[-1] == "[DONE]"; m = dict(content="", reasoning_content=""); why = use = None
    for y in map(json.loads, l[:-1]):
        use = y.get("usage") or use
        for c in y["choices"]:
            why = c["finish_reason"] or why
            for k in m: m[k] += c["delta"].get(k) or ""
    return m, why, use, len(l)


NOTES = " ".join(f"Item {i}: the {('red', 'blue', 'green', 'old')[i % 4]} box number {i * 37 % 211} stands in room {i * 13 % 29}." for i in range(220))
def guess(s, args):
    from guess36 import P
    s.cache.least = 1                                                                        # these prompts are short: normally not worth a snapshot, here every one must be resumed
    temp = float(args[0]); long = "long" in args; arms = [x for x in args[1:] if x != "long"] or ["server", "resumed", "generate"]; S.random_at = lambda seed, place: SP.place(seed, place)       # the same random numbers as generate, so that the same text is guessed at
    Q = [(k, s.tok.render([user(p)], effort="low")) for k, p in P]; R = {}; T = {}
    if long: Q = [(k, s.tok.render([dict(role="system", content=f"Notebook {i}. " + NOTES), user(p)], effort="low")) for i, (k, p) in enumerate(P[::3])]; note(what="long prompts", tokens=[len(q) for _, q in Q])
    def through(blind=False):
        out, st = [], []; spec = s.spec; real = spec.open
        if blind: spec.open = lambda key, tokens, hidden=None: real(key, tokens, None)
        for _, q in Q:
            c = S.Chat(q, 200, temperature=temp, seed=0); s.submit(c)
            while (e := c.events.get(timeout=100))[0] not in ("done", "error"): pass
            assert e[0] == "done", e[1]; out.append(c.known[len(q):]); st.append(e[1])
        spec.open = real; return out, st
    for arm in arms:
        if arm == "generate":
            z = [s.ask(lambda q=q: SP.generate(s.e, q, 200, s.spec, temp=temp, seed=0, stop=C.STOPS)) for _, q in Q]; T[arm] = [a for a, _ in z]; st = [dict(b, completion_tokens=len(a), write_s=b["seconds"], first_token_s=0, read_s=0, cached_tokens=0) for a, b in z]
        else:
            if arm != "resumed": s.ask(s.cache.clear)
            elif "server" not in R: through()                                                # fills the cache
            T[arm], st = through(arm == "blind")
        n = sum(x["completion_tokens"] - 1 for x in st); k = sum(x["steps"] for x in st); R[arm] = r = dict(right_a_step=round(sum(x["right"] for x in st) / k, 4), tokens_a_step=round(n / k, 4), guessed=sum(x["guessed"] for x in st), right=sum(x["right"] for x in st), steps=k, tokens=n, tok_s=round(n / sum(x["write_s"] for x in st), 1), first_token_ms=round(1e3 * sorted(x["first_token_s"] for x in st)[len(st) // 2], 1), read_ms=round(1e3 * sorted(x["read_s"] for x in st)[len(st) // 2], 1), cached=sum(x["cached_tokens"] for x in st)); note(what="guess", arm=arm, temp=temp, **r)
    if "generate" in R:
        for a in ("server", "resumed"):
            if a in R: d = R[a]["right_a_step"] / R["generate"]["right_a_step"] - 1; check(f"temperature {temp}: right guesses a step, {a}, within 5% of speculator.generate", abs(d) <= .05, f"{R[a]['right_a_step']} against {R['generate']['right_a_step']} ({100 * d:+.1f}%); same text in {sum(x == y for x, y in zip(T[a], T['generate']))} of {len(Q)}")
    if "resumed" in R: check("resumed: every prompt came from the prefix cache", R["resumed"]["cached"] >= (.95 * sum(len(q) for _, q in Q) if long else sum(len(q) for _, q in Q) - 17 * len(Q)), f"{R['resumed']['cached']} of {sum(len(q) for _, q in Q)} tokens")      # long: the limit of CPU memory may leave only the snapshot at the end of the notes
    note(what="snapshots", **{k: v for k, v in s.stats().items() if k.startswith(("cache_", "saved", "save_", "load_"))})


SCHEMA = dict(type="object", properties=dict(name=dict(type="string"), age=dict(type="integer"), hobbies=dict(type="array", items=dict(type="string"), maxItems=5), address=dict(type="object", properties=dict(city=dict(type="string"), zip=dict(type="string", pattern="^[0-9]{5}$")), required=["city", "zip"], additionalProperties=False)), required=["name", "age", "hobbies", "address"], additionalProperties=False)
TOOLS = [dict(type="function", function=dict(name="get_weather", description="Weather of a city", parameters=dict(type="object", properties=dict(city=dict(type="string"), unit=dict(type="string", enum=["celsius", "fahrenheit"]), days=dict(type="integer")), required=["city", "unit"], additionalProperties=False))),
         dict(type="function", function=dict(name="send_mail", description="Send an e-mail", parameters=dict(type="object", properties=dict(to=dict(type="string"), subject=dict(type="string"), body=dict(type="string")), required=["to", "subject", "body"], additionalProperties=False)))]
FORM = dict(type="json_schema", json_schema=dict(name="person", schema=SCHEMA, strict=True))


def features(s, port, short=False):
    base = dict(messages=[user("Explain in three sentences how a bicycle stays upright.")], temperature=0, max_tokens=160, reasoning_effort="low", seed=1); clear = lambda: s.ask(s.cache.clear); text = lambda r: (r["choices"][0]["message"]["content"], r["choices"][0]["message"].get("reasoning_content") or "")
    a = ask(port, **base); clear(); m, why, use, n = stream(port, **base); check("streaming: the pieces make the same text as one answer", (m["content"], m["reasoning_content"]) == text(a) and why == a["choices"][0]["finish_reason"] and use["completion_tokens"] == a["usage"]["completion_tokens"] and n > 10, f"{n} events, {use['completion_tokens']} tokens")
    notes = " ".join(f"Item {i}: the {('red', 'blue', 'green', 'old')[i % 4]} box number {i * 37 % 211} stands in room {i * 13 % 29}." for i in range(260)); talk = [dict(role="system", content=notes), user("In which room does box number 74 stand? One sentence.")]; b = dict(base, messages=talk, max_tokens=120)
    clear(); x = ask(port, **b); y = ask(port, **b); f = lambda r: (r["usage"]["prompt_tokens"], r["usage"]["prompt_tokens_details"]["cached_tokens"], r["ncore_stats"].get("first_token_s")); check("remembered prefix: the second time only the end is read (less than the 64 tokens that make a snapshot worth it, and 17 for rewinding)", f(x)[1] == 0 and f(y)[0] - f(y)[1] <= 64 + 17, f"prompt, cached, first token after s: {f(x)} then {f(y)}"); check("remembered prefix: the same text as the first time", text(x) == text(y), "" if text(x) == text(y) else (text(x), text(y)))
    b2 = dict(b, messages=talk + [dict(role="assistant", content=text(x)[0]), user("And box number 37?")]); z = ask(port, **b2); clear(); w = ask(port, **b2); check("remembered prefix: the next turn reads only what is new, and says the same as without memory", f(z)[1] > 2000 and f(w)[1] == 0 and text(z) == text(w), f"{f(z)} against {f(w)}")
    ok, seen = 0, []
    for i, q in enumerate(("Invent a retired sailor.", "Invent a young programmer from Rome.", "Invent a baker who likes chess.")[:1 if short else 3]):
        r = ask(port, messages=[user(q)], temperature=.7, seed=i, max_tokens=400, reasoning_effort="low", response_format=FORM); t = text(r)[0]; seen.append(t[:60])
        try: jsonschema.validate(json.loads(t), SCHEMA); ok += 1
        except Exception as e: seen[-1] = repr(e)[:100]
    check(f"JSON schema: {ok} of {len(seen)} answers are valid", ok == len(seen), seen[-1])
    r = ask(port, messages=[user("What will the weather be in Oslo in the next 3 days, in celsius?")], tools=TOOLS, temperature=0, max_tokens=400, reasoning_effort="low"); c = r["choices"][0]; t = (c["message"].get("tool_calls") or [dict(function=dict(name="", arguments="{}"))])[0]["function"]; g = json.loads(t["arguments"]); check("tool call: right tool, valid arguments", c["finish_reason"] == "tool_calls" and t["name"] == "get_weather" and g.get("city", "").lower().startswith("oslo") and g.get("unit") == "celsius", t)
    r2 = ask(port, messages=[user("What will the weather be in Oslo in the next 3 days, in celsius?"), dict(role="assistant", content=None, tool_calls=c["message"].get("tool_calls")), dict(role="tool", tool_call_id=(c["message"].get("tool_calls") or [{}])[0].get("id", "x"), content="Snow, -4 to -1 degrees on all three days")], tools=TOOLS, temperature=0, max_tokens=300, reasoning_effort="low"); check("tool result: the answer uses it", "snow" in text(r2)[0].lower(), text(r2)[0][:80])
    k = s.stats()["cancelled"]; h = http.client.HTTPConnection("127.0.0.1", port, timeout=60); h.request("POST", "/v1/chat/completions", json.dumps(dict(base, max_tokens=4000, stream=True, messages=[user("Write a very long story about the sea.")]))); q = h.getresponse(); q.read(600); q.close(); h.close(); t0 = time.time()
    while s.stats()["active"] and time.time() - t0 < 5: time.sleep(.02)
    d = time.time() - t0; used = s.ask(lambda: len(s.e.slot)); check("cancelling: the place is free soon after the client hangs up, the next chat works", d < 1.5 and s.stats()["cancelled"] == k + 1 and used == 0 and len(text(ask(port, **dict(base, max_tokens=20)))[1]) > 0, f"{d:.2f} s")
    hot = dict(base, temperature=.8, max_tokens=250, messages=[user("Tell a short tale about a fox and a lamp.")]); same = 0; back = 0; spec = s.spec
    for i in range(0 if short else 3):
        v0 = dict(s.totals); on = ask(port, **dict(hot, seed=i)); back += s.totals["guessed"] - v0["guessed"] - s.totals["right"] + v0["right"]
        def swap(x): s.spec = x; s.keep_states = s.spec.window + 16 if s.spec.needs_hidden else 0; s.cache.clear()
        s.ask(lambda: swap(S.NoSpeculator())); off = ask(port, **dict(hot, seed=i)); s.ask(lambda: swap(spec)); same += text(on) == text(off)
    if not short: check("guesses taken back: temperature 0.8, the same text with and without guessing", same == 3 and back > 0, f"{same} of 3 the same, {back} guesses taken back")
    four = [("What is 17 * 23? Give only the number.", "391"), ("Name the capital of Australia in one word.", "canberra"), ("What is the chemical symbol of gold? One word.", "au"), ("Spell 'stream' backwards, one word.", "maerts")]; alone = [ask(port, **dict(base, messages=[user(q)], max_tokens=300)) for q, _ in four] if not short else []; clear(); R = [None] * 4; v0 = dict(s.totals)
    def go(i): R[i] = ask(port, **dict(base, messages=[user(four[i][0])], max_tokens=300))
    t = [threading.Thread(target=go, args=(i,)) for i in range(4)]; [x.start() for x in t]; [x.join() for x in t]; check("4 chats at once: all finish, right answers", all(r and w in text(r)[0].lower() for r, (_, w) in zip(R, four)), ("" if short else f"same text as alone: {sum(text(a) == text(b) for a, b in zip(alone, R))} of 4; ") + f"{[text(r)[0][:20] for r in R]}")
    note(what="stats", **{k: v for k, v in s.stats().items() if isinstance(v, (int, float))}); check("the scheduler never failed", s.totals["failed"] == 0 and s.healthy)


def grammar(s, port, arms):
    people = ["a retired sailor", "a young programmer from Rome", "a baker who likes chess", "a nurse from Toronto", "a violin maker", "a mountain guide"]; tools = ["What will the weather be in Oslo in the next 3 days, in celsius?", "Send a mail to anna@example.org that the meeting on Friday starts at 10 instead of 9.", "Is it warm in Cairo today? In fahrenheit please.", "Write to the caretaker (house@example.org) that the lamp in the hall is broken.", "Weather in Lima, celsius, one week.", "Mail tom@example.org the recipe for pancakes in four short steps."]
    make = s.spec.make
    class Free:
        """the same guesser, but it is not told what the grammar allows"""
        def __init__(self): self.g = make()
        def __getattr__(self, k): return getattr(self.g, k)
        def propose(self, k, W, chats, budget, guide): return self.g.propose(k, W, chats, budget, None)
    out = {}
    for arm in arms or ["with", "without"]:
        s.spec.make = make if arm == "with" else Free
        for kind in ("json", "tools"):
            s.ask(s.cache.clear); v0, c0 = dict(s.totals), s.spec.stat["cut"]; t0 = time.time(); L = []
            for i in range(6):
                b = dict(messages=[user(f"Invent {people[i]}." if kind == "json" else tools[i])], temperature=0, max_tokens=300, reasoning_effort="none"); L.append(ask(port, **b, **(dict(response_format=FORM) if kind == "json" else dict(tools=TOOLS, tool_choice="required"))))
            d = {k: s.totals[k] - v0[k] for k in ("steps", "guessed", "right", "new_tokens", "step_s")}; cut = s.spec.stat["cut"] - c0; out[arm, kind] = [r["choices"][0]["message"] for r in L]; n = d["guessed"]
            note(what="grammar", arm=arm, kind=kind, tokens=d["new_tokens"], steps=d["steps"], guessed=n, right=d["right"], cut=cut, tokens_a_step=round((d["new_tokens"] - 6) / d["steps"], 3), right_share=round(d["right"] / max(1, n), 3), cut_share=round(cut / max(1, n + cut), 3), tok_s=round((d["new_tokens"] - 6) / d["step_s"], 1))
    s.spec.make = make; strip = lambda m: (m.get("content"), [t["function"] for t in m.get("tool_calls") or []])
    if ("with", "json") in out and ("without", "json") in out: n = sum(strip(a) == strip(b) for k in ("json", "tools") for a, b in zip(out["with", k], out["without", k])); check("grammar: the same 12 answers with and without", n == 12, f"{n} of 12")
    ok = all(not list(jsonschema.Draft202012Validator(SCHEMA).iter_errors(json.loads(m["content"]))) for (_, k), l in out.items() if k == "json" for m in l); check("grammar: all JSON answers valid", ok)


def same(s, port):
    spec = s.spec; strip = lambda r: (r["choices"][0]["message"].get("content"), r["choices"][0]["message"].get("reasoning_content"), [t["function"] for t in r["choices"][0]["message"].get("tool_calls") or []], r["choices"][0]["finish_reason"], r["usage"]["completion_tokens"])
    def swap(x): s.spec = x; s.keep_states = s.spec.window + 16 if s.spec.needs_hidden else 0; s.cache.clear()
    b = lambda q, n, **k: dict(dict(messages=[user(q)], max_tokens=n, temperature=.8, reasoning_effort="none", seed=11), **k); notes = [dict(role="system", content=NOTES), user("Tell me in some detail what stands in rooms 3, 7 and 11.")]
    J = dict(long=b("Write a very long story about the sea, at least 3,000 words.", 1200), top_p=b("Write a letter from a lighthouse keeper to his sister.", 200, temperature=1., top_p=.9), json=b("Invent a retired sailor with five hobbies.", 300, response_format=FORM), tools=b("Write to the caretaker (house@example.org) that the lamp in the hall is broken, in five sentences.", 300, tools=TOOLS, tool_choice="required"), resumed=dict(b("", 100), messages=notes))
    s.ask(lambda: swap(S.NoSpeculator())); off = {k: ask(port, **v) for k, v in J.items()}; s.ask(lambda: swap(spec)); v0 = dict(s.totals); on = {k: ask(port, **v) for k, v in J.items()}; again = ask(port, **J["resumed"]); d = {k: s.totals[k] - v0[k] for k in ("guessed", "right")}
    for k in J: check(f"guessing on = off: {k}", strip(on[k]) == strip(off[k]), f"{off[k]['usage']['completion_tokens']} tokens, {off[k]['choices'][0]['finish_reason']}")
    c = again["usage"]["prompt_tokens_details"]["cached_tokens"]; check("a prompt from the prefix cache = read afresh, both with guesses", strip(again) == strip(off["resumed"]) and c > 1000, f"{c} tokens from the cache"); n = off["long"]["usage"]["completion_tokens"]; check("the long answer is long enough to say something, and guesses were taken back", n > 1100 and d["guessed"] > d["right"] > 200, (n, d)); note(what="same", tokens={k: r["usage"]["completion_tokens"] for k, r in off.items()}, **d)


def door(file=W, port=18377):
    import os, signal, subprocess
    from pathlib import Path
    own = os.environ.get("NCORE_CACHE"); built = lambda: {f.name for f in Path(own).glob("*.cubin")} if own else set(); before = built()
    t = time.time(); p = subprocess.Popen([sys.executable, "-m", "cuda_engine.serve", "--model", file, "--port", str(port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); L = []; name = "neutrino-2" if Path(file).name == "neutrino-2-server.weights" else Path(file).stem
    for l in p.stdout:
        L.append(l.rstrip())
        if l.startswith("start: "): break
    said = "\n".join(L); ready = "is ready" in said; about = f"{name}: a smaller version of Neutrino-2, the model by Fermion Research. Not made or endorsed by Fermion Research."; check("the server starts with nothing but --model", ready and f"with {name} " in said and "Powered by Neutrino, Fermion Research" in said and (about in L) == (name != "neutrino-2"), f"{time.time() - t:.0f} s, {L}" if ready else L[-5:])
    if ready:
        m, why, use, n = stream(port, messages=[user("Name three rivers of Europe.")], max_tokens=60, temperature=0, reasoning_effort="none", model="neutrino-2"); check("one streamed answer, also to a client that asks for neutrino-2", len(m["content"]) > 10 and n > 10, repr(m["content"][:200]))
        r = ask(port, messages=[user("Say yes.")], max_tokens=3, reasoning_effort="none"); check("the answer names the model that runs", r["model"] == name, r["model"])
        if own: late = built() - before; check("setup.py had built every kernel: nothing was compiled at this start or for the first answers", before and not late, f"{len(before)} kernels stored before, {len(late)} compiled")
        else: print("     compiles not counted: NCORE_CACHE names no folder of its own", flush=True)
    p.send_signal(signal.SIGTERM)
    try: end = p.wait(20); L += p.stdout.read().splitlines()
    except subprocess.TimeoutExpired: p.kill(); end = "still there after 20 s"
    check("SIGTERM ends it with exit 0, last line stopped", end == 0 and L[-1] == "stopped", (end, L[-1]))


def main():
    if sys.argv[1] == "door": door(*sys.argv[2:]); print("REAL-TEST-OK" if not BAD else f"FAILED {len(BAD)}: {BAD}"); return bool(BAD)
    what, *rest = sys.argv[1:]; k = next((i for i, x in enumerate(rest) if x.startswith("--")), len(rest)); args, extra = rest[:k], rest[k:]; t = time.time(); extra += ["--no-card-draw"] if what == "guess" and "--card-draw" not in extra else []          # `guess` gives the scheduler the random numbers of generate, so the scheduler has to draw
    a, web, s = start(extra); n = s.ask(lambda: len(s.e.G))
    try: guess(s, args) if what == "guess" else features(s, a.port, "short" in args) if what == "features" else same(s, a.port) if what == "same" else grammar(s, a.port, args)
    finally:
        m = s.ask(lambda: len(s.e.G)); check("no graph of the model was recorded after the server said ready (audit item 10)", m == n, f"{n} before, {m} after"); web.shutdown(); s.close(); web.server_close()
    print(f"{time.time() - t:.0f} s"); print("REAL-TEST-OK" if not BAD else f"FAILED {len(BAD)}: {BAD}"); return bool(BAD)


if __name__ == "__main__": sys.exit(main())
