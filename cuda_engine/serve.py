"""serve.py : starts the server.  python -m cuda_engine.serve --model PATH [--kv auto|fp16] [--spec exact|off] [--ctx N] [--parallel N] [--snapshots N] [--snapshot-memory 2g] [--rep-penalty 1.0] [--rep-window 256] [--port N] [--host ADDRESS] [--allow-origin ORIGIN]
--fake runs without weights and GPU (random text, for tests of clients). The port opens when the model is loaded and every CUDA graph is recorded. Stops cleanly on Ctrl-C and SIGTERM."""
import argparse, signal, sys, threading, time
from .engine import chat, fake, grammar, scheduler, server


def context(s):
    s = s.strip().lower(); n = int(s[:-1]) * (1024 if s[-1] == "k" else 1024 ** 2) if s[-1:] in ("k", "m") else int(s)
    if not 512 <= n <= 1 << 20: raise argparse.ArgumentTypeError("from 512 to 1m tokens")
    return n


def size(s):
    s = s.strip().lower().removesuffix("b"); f = dict(k=10, m=20, g=30).get(s[-1:]); n = float(s[:-1] if f else s) * (1 << (f or 0))
    if not 0 <= n < 1 << 50: raise argparse.ArgumentTypeError("a size such as 500m or 2g")
    return int(n)


def share(s):
    f = float(s)
    if not .1 <= f <= 1: raise argparse.ArgumentTypeError("a share from 0.1 to 1")
    return f


def penalty(s):
    f = float(s)
    if not 1 <= f <= 2: raise argparse.ArgumentTypeError("a number from 1 (off) to 2")
    return f


def window(s):
    n = int(s)
    if not 0 <= n <= server.MOST_WINDOW: raise argparse.ArgumentTypeError(f"from 0 to {server.MOST_WINDOW} tokens")
    return n


def web_origin(s):
    o = server.origin(s.rstrip("/"))
    if o is None: raise argparse.ArgumentTypeError("the origin of a page, such as https://chat.example")
    return o


def options(argv=None):
    p = argparse.ArgumentParser("cuda_engine.serve", description="smolcore: Neutrino-2 on an NVIDIA card, OpenAI-compatible. Powered by Neutrino, Fermion Research")
    p.add_argument("--model", help="weights file (.weights or .ncut3)"); p.add_argument("--tokenizer", help="folder with tokenizer.json and chat_template.jinja (default: next to the model, or the installed package's)")
    p.add_argument("--kv", choices=("auto", "fp16"), default="auto", help="how a chat's history is stored: 16 bits a number, both words mean the same. Compressed levels are not in this release"); p.add_argument("--spec", choices=("exact", "moe-budget", "off"), metavar="{exact,off}", default="exact", help="guess tokens ahead. The answers stay the same as without"); p.add_argument("--drafter", help="file of the helper model"); p.add_argument("--hot-experts", type=float, default=0.0, help=argparse.SUPPRESS)
    p.add_argument("--ctx", type=context, default=32768); p.add_argument("--parallel", type=int, default=8, choices=range(1, 17), metavar="1..16"); p.add_argument("--snapshots", type=int, default=64, choices=range(0, 257), metavar="0..256", help="most remembered prompts; 0 = none. They take no place on the card, but keep the sealed pages of their texts there until a chat needs the room"); p.add_argument("--snapshot-memory", type=size, default=2 << 30, metavar="SIZE", help="most CPU memory for them (default 2g; about 0.2g each with --kv fp16)"); p.add_argument("--write-share", type=share, default=.5, metavar="0.1..1", help="while prompts wait, writing chats get this part of the time that reading a long piece took"); p.add_argument("--guess-chats", type=int, default=1, choices=range(1, 17), metavar="1..16", help="with more writing chats than this nothing is guessed"); p.add_argument("--rep-penalty", type=penalty, default=1.0, metavar="1..2", help="repetition penalty for requests that do not name one (field repetition_penalty): words that the text already holds become less likely. 1 = off. Words of the prompt count too, unless a request says repetition_scope: answer"); p.add_argument("--rep-window", type=window, default=256, metavar="N", help="how many of the last tokens of prompt and answer count for --rep-penalty and for requests without the field repetition_window; 0 = the whole text"); p.add_argument("--port", type=int, default=8000); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--allow-origin", type=web_origin, action="append", default=[], metavar="ORIGIN", help="a web page of this origin, such as https://chat.example, may use the server and read its answers; can be given several times. Default: only pages of this machine"); p.add_argument("--fake", action="store_true")
    a = p.parse_args(argv)
    if not a.fake and not a.model: p.error("--model is needed")
    if a.spec == "moe-budget": p.error("--spec moe-budget is closed: it changes the answers and was measured to be no faster than exact. Use --spec exact or off")
    if a.hot_experts: p.error("--hot-experts is closed: on the card it was measured on, unpacked experts are slower than the packed ones. Leave the option out")
    return a


def make(a):
    """options -> (http server, scheduler). s.started: seconds and MiB of the parts of the start"""
    t = time.time(); took = {}
    def lap(name): nonlocal t; took[name] = round(time.time() - t, 1); t = time.time()
    tok = chat.Tokenizer(chat.find_files(a.model, a.tokenizer)); spec = None
    if a.fake: e = fake.FakeEngine(max_ctx=a.ctx, reply=fake.Script(FAKE(tok)))
    else:
        from .engine import model; e = model.load_engine(a.model, ctx=a.ctx, kv=a.kv, hot_experts=a.hot_experts, chats=a.parallel); lap("load_s")
        if a.spec != "off": from .engine import speculator; spec = speculator.load_speculator(e, mode=a.spec, path=a.drafter, warm=a.parallel); lap("spec_s")
        took |= {"warm_" + k: v for k, v in e.warm(budget=bool(spec and spec.budget)).items()}; lap("graphs_s")
    g = grammar.Grammars(tok); s = scheduler.Scheduler(e, tok, spec, g, a.parallel, snapshots=a.snapshots, snapshot_bytes=a.snapshot_memory, share=a.write_share, guess_chats=a.guess_chats); s.started = took; return server.Server((a.host, a.port), server.Api(s, tok, g, name=server.model_name(None if a.fake else a.model), kv=a.kv, penalty=a.rep_penalty, window=a.rep_window), a.allow_origin), s


def FAKE(tok): return [chat.MODEL, chat.THINK, *tok.encode("This is the fake engine."), chat.END, chat.MODEL, chat.TEXT, *tok.encode("Hello from the fake engine. No model is loaded."), chat.END]


def main():
    a = options(); web, s = make(a); s.start(); stop = lambda *_: threading.Thread(target=web.shutdown).start(); signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    print(f"smolcore is ready on http://{a.host}:{web.server_address[1]}/v1 with {web.api.name}   Powered by Neutrino, Fermion Research\n{server.about(web.api.name) and server.about(web.api.name) + chr(10)}start: {s.started}", flush=True); web.serve_forever(); s.close(); web.server_close(); print("stopped", flush=True); return 0


if __name__ == "__main__": sys.exit(main())
