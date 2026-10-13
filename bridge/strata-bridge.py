#!/usr/bin/env python3
"""strata-bridge: an LM Studio engine-protocol server that runs a Strata model on a Strata server.

LM Studio starts it the way it starts llama-server (--model, --host, --port, --api-key, ...). For a model listed in
strata-bridge.json (next to this file) it answers LM Studio's three requests (GET /health, GET /props,
POST /v1/chat/completions) by forwarding them to Strata. Any other model is handed to the real llama-server of the
fallback llama.cpp backend. lmstudio_backend.py installs it and writes the interpreter into the first line.

Strata runs one model per server, on one port. When LM Studio loads a Strata model the bridge makes Strata serve it:
it uses a Strata that already serves it, starts Strata (with the command of that model's run-<model>.sh, without
--open) when none runs, and swaps a Strata that serves another model. When LM Studio unloads the model, a Strata the
bridge started is stopped; one you started yourself keeps running. The engine of a model swapped out exits, which
makes LM Studio drop that model, as it does when it replaces one model with another."""
import fcntl, http.client, json, os, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.realpath(sys.argv[0]))
CFG = json.load(open(os.path.join(HERE, "strata-bridge.json")))
args = sys.argv[1:]


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default


model = opt("--model")
real = os.path.realpath(model) if model else None
strata = next((m for m in CFG["models"] if real and os.path.realpath(m["gguf"]) == real), None)

if strata is None:  # not a Strata model (or --help/--version): run LM Studio's real llama-server
    exe = os.path.join(HERE, "llama-server-fallback")    # the installer's copy, next to its libraries: it stays
    if not os.path.isfile(exe):                           # when LM Studio deletes that llama.cpp version
        exe = os.path.join(CFG["fallback_backend"], "llama-server")
    os.execv(exe, [exe] + args)

LOG = open(os.path.join(CFG.get("log_dir", HERE), "strata-bridge.log"), "a", buffering=1)


def log(msg):
    LOG.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")


url = urlsplit(strata.get("url", "http://127.0.0.1:8080"))
key = opt("--api-key")
log(f"start: model={model} -> {url.geturl()} name={strata['name']} port={opt('--port')}")


def upstream(method, path, body=None, timeout=10):
    c = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=timeout)
    h = {"Content-Type": "application/json"}
    if strata.get("api_key"):
        h["Authorization"] = "Bearer " + strata["api_key"]
    c.request(method, path, body=body, headers=h)
    return c, c.getresponse()


def strata_health():
    """Strata's /health as (reachable, model, loaded)."""
    try:
        c, r = upstream("GET", "/health", timeout=5)
        h = json.loads(r.read() or b"{}")
        c.close()
        return True, h.get("model"), bool(h.get("loaded"))
    except (OSError, ValueError):
        return False, None, False


def wrong_model(serving):
    return (f"Strata is serving {serving!r}, not {strata['name']!r}: restart Strata with that model's run config "
            f"(Strata's run configs share one port, so one model runs at a time)")


def give_up(msg, code=1):
    """End this engine. Before it is healthy LM Studio reports a failed load (and logs the message); after, LM Studio
    drops the model."""
    log(("giving up: " if code else "exiting: ") + msg)
    sys.stderr.write(f"strata-bridge: {msg}\n")
    sys.stderr.flush()
    os._exit(code)


# ------------------------------------------------------------------------------------- the Strata server process
# run/ holds a lock (one swap at a time, across the engines LM Studio starts) and managed.json: the Strata server
# the bridge started ({"pid", "model"}). A Strata started by hand is never recorded there, so it is never stopped
# on unload; it is only stopped to swap it for the model LM Studio asks for.

RUN = os.path.join(HERE, "run")
os.makedirs(RUN, exist_ok=True)
MANAGED = os.path.join(RUN, "managed.json")
port = url.port or 80


class Locked:
    def __enter__(self):
        self.f = open(os.path.join(RUN, "lock"), "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def alive(pid):
    """Running, and not a zombie: a stopped Strata stays a zombie until its parent (often another engine of this
    bridge, which never waits for it) reaps it, and kill(pid, 0) still succeeds on one."""
    try:
        return open(f"/proc/{int(pid)}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, TypeError, ValueError, IndexError):
        return False


def cmdline(pid):
    try:
        return open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
    except OSError:
        return []


def is_strata(pid):
    return any(a.endswith(b"serve/server.py") for a in cmdline(pid))


def listener(p):
    """The process listening on 127.0.0.1/0.0.0.0:p (from /proc), or None."""
    inodes = set()
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            for line in open(f).readlines()[1:]:
                x = line.split()
                if x[3] == "0A" and int(x[1].rsplit(":", 1)[1], 16) == p:
                    inodes.add(f"socket:[{x[9]}]")
        except OSError:
            pass
    if not inodes:
        return None
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if any(os.readlink(f"/proc/{pid}/fd/{fd}") in inodes for fd in os.listdir(f"/proc/{pid}/fd")):
                return int(pid)
        except OSError:
            continue
    return None


def managed():
    try:
        m = json.load(open(MANAGED))
        return m if alive(m["pid"]) and is_strata(m["pid"]) else None
    except (OSError, ValueError, KeyError):
        return None


def stop(pid, why):
    """Stop a Strata server the way closing its window does (SIGTERM; it ends its engine), SIGKILL after 60 s."""
    log(f"stopping Strata (pid {pid}): {why}")
    own = (managed() or {}).get("pid") == pid
    try:
        os.killpg(pid, signal.SIGTERM) if own else os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    for _ in range(600):
        if not alive(pid):
            break
        time.sleep(0.1)
    else:
        log(f"Strata (pid {pid}) did not stop in 60 s: killing it")
        try:
            os.killpg(pid, signal.SIGKILL) if own else os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    if own:
        try:
            os.remove(MANAGED)
        except OSError:
            pass


def start():
    s = strata.get("start")
    out = open(os.path.join(RUN, f"strata-{strata['name']}.log"), "a")
    p = subprocess.Popen(s["argv"], cwd=s.get("cwd"), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                         start_new_session=True)              # its own session: it outlives this engine's process
    json.dump({"pid": p.pid, "model": strata["name"]}, open(MANAGED, "w"))
    log(f"started Strata (pid {p.pid}) for {strata['name']}: {' '.join(s['argv'])}")


def ensure_strata():
    """Make Strata serve this model: use it, start it, or swap it."""
    if not strata.get("start"):                              # not managed: whoever runs Strata chooses the model
        return
    with Locked():
        up, serving, _ = strata_health()
        if up and serving == strata["name"]:
            return
        m = managed()
        if m and m["model"] == strata["name"]:                # we started it a moment ago; it is still loading
            return
        pid = listener(port) or (m or {}).get("pid")
        if pid:
            if not is_strata(pid):
                give_up(f"port {port} is used by another program (pid {pid}), not by Strata")
            stop(pid, f"LM Studio loads {strata['name']}, Strata serves {serving or (m or {}).get('model') or '?'}")
        start()


def on_unload():
    """LM Studio unloads the model: stop the Strata the bridge started for it (not one started by hand)."""
    if strata.get("start") and CFG.get("stop_on_unload", True):
        with Locked():
            m = managed()
            if m and m["model"] == strata["name"]:
                stop(m["pid"], f"LM Studio unloaded {strata['name']}")


def watch():
    """While LM Studio waits for the engine: make Strata serve this model, fail the load if it cannot (LM Studio
    would otherwise wait forever) or when Strata is not ready within wait_for_strata_s. Afterwards: when Strata has
    been swapped to another model, end this engine so that LM Studio drops this model."""
    wait = float(CFG.get("wait_for_strata_s", 600))
    try:
        ensure_strata()
    except Exception as e:                                    # never leave LM Studio waiting on a dead watcher
        give_up(f"could not start Strata: {e!r}")
    deadline = time.time() + wait
    while True:
        up, serving, loaded = strata_health()
        if up and serving is not None and serving != strata["name"]:
            give_up(wrong_model(serving))
        if up and loaded:
            break
        if not strata.get("start") or managed() is None:      # nothing is starting it
            if time.time() > deadline:
                give_up(f"Strata did not become ready at {url.geturl()} within {wait:g} s "
                        f"({'loading' if up else 'not running'}): start it with this model's run config")
        elif time.time() > deadline:
            give_up(f"Strata did not become ready within {wait:g} s: see "
                    f"{os.path.join(RUN, 'strata-' + strata['name'] + '.log')}")
        time.sleep(1)
    log(f"ready: Strata serves {strata['name']}")
    while True:                                               # loaded: watch for a swap to another model
        time.sleep(3)
        up, serving, _ = strata_health()
        if up and serving is not None and serving != strata["name"]:
            give_up(f"Strata now serves {serving!r}: LM Studio drops {strata['name']!r}", code=0)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send_json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def authorized(self):
        if key and self.headers.get("Authorization") != "Bearer " + key:
            self.send_json(401, {"error": {"message": "Invalid API Key", "type": "authentication_error", "code": 401}})
            return False
        return True

    def loading(self, why):
        self.send_json(503, {"error": {"message": f"Loading model ({why})", "type": "unavailable_error", "code": 503}})

    def do_GET(self):
        if not self.authorized():
            return
        path = urlsplit(self.path).path
        if path == "/health":
            up, serving, loaded = strata_health()
            if not up:
                return self.loading(f"Strata not reachable at {url.geturl()}")
            if serving != strata["name"]:
                return self.loading(wrong_model(serving))
            return self.send_json(200, {"status": "ok"}) if loaded else self.loading("Strata is loading")
        if path == "/props":
            try:
                _, r = upstream("GET", "/props")
                p = json.loads(r.read() or b"{}")
            except OSError as e:
                return self.loading(f"Strata not reachable: {e}")
            if r.status != 200:
                return self.send_json(r.status, p)
            p["model_path"] = p["model_alias"] = model           # LM Studio matches the instance by its file
            p["modalities"] = {"vision": False, "video": False, "audio": False, **p.get("modalities", {})}
            for k, v in (("endpoint_slots", False), ("endpoint_props", False), ("endpoint_metrics", False),
                         ("ui", False), ("ui_settings", {}), ("is_sleeping", False), ("cors_proxy_enabled", False)):
                p.setdefault(k, v)
            p.setdefault("build_info", "Strata")
            log(f"props: n_ctx={p.get('default_generation_settings', {}).get('n_ctx')} slots={p.get('total_slots')}")
            return self.send_json(200, p)
        self.proxy("GET", None)

    def do_POST(self):
        if not self.authorized():
            return
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        if urlsplit(self.path).path == "/v1/chat/completions":
            try:
                req = json.loads(body)
            except ValueError:
                return self.send_json(400, {"error": {"message": "bad JSON"}})
            up, serving, _ = strata_health()      # Strata answers any model name with the model it runs
            if up and serving != strata["name"]:
                log("refused a chat: " + wrong_model(serving))
                return self.send_json(503, {"error": {"message": wrong_model(serving), "type": "unavailable_error",
                                                      "code": 503}})
            req["model"] = strata["name"]
            log(f"chat: {len(req.get('messages', []))} messages stream={req.get('stream')} "
                f"max_tokens={req.get('max_tokens')}" + (f" tools={len(req['tools'])}" if req.get("tools") else ""))
            return self.chat(json.dumps(req).encode())
        self.proxy("POST", body)

    def write_chunk(self, data):
        if data:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

    def chat(self, body):
        """POST /v1/chat/completions, sent once more when it fails before the reply's first token: an engine error
        then (such as swift's one-off `verify: instantiate: out of memory`, after which Strata restarts its engine)
        is not passed on; the bridge waits until Strata is ready and sends the request again, once. A 503 from a
        Strata whose engine is (re)starting is waited out the same way, up to wait_for_strata_s. Once a token has
        been passed on, the reply, errors included, goes to LM Studio as Strata sends it."""
        deadline = time.time() + CFG.get("wait_for_strata_s", 600)
        retried, started = False, False                 # started: LM Studio has had our 200 and stream headers
        while True:
            try:
                c, r = upstream("POST", self.path, body, timeout=3600)
            except OSError as e:
                return self.chat_error(started, 502, f"Strata not reachable: {e}")
            if "text/event-stream" not in (r.getheader("Content-Type") or ""):
                data = r.read()
                c.close()
                if (r.status == 503 or (r.status == 500 and not retried)) and time.time() < deadline:
                    retried |= r.status == 500
                    log(f"retry: Strata answered {r.status} before the reply ({data[:200].decode(errors='replace')})")
                    if why := wait_until_ready(deadline):
                        return self.chat_error(started, 503, why)
                    continue
                if started:
                    return self.chat_error(True, r.status, data.decode(errors="replace"))
                self.send_response(r.status)
                self.send_header("Content-Type", r.getheader("Content-Type") or "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if not started:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                started = True
            held, buf, error, committed = [], b"", None, False
            try:
                while True:
                    data = r.read1(65536)
                    if not data:
                        break
                    if committed:
                        self.write_chunk(data)
                        continue
                    buf += data
                    while not committed and error is None and b"\n\n" in buf:
                        ev, buf = buf.split(b"\n\n", 1)
                        kind = sse_kind(ev)
                        if kind == "comment":                 # keep-alives while Strata reads the prompt
                            self.write_chunk(ev + b"\n\n")
                        elif kind == "error":
                            error = ev
                        else:
                            held.append(ev + b"\n\n")
                            committed = kind == "token"
                    if error is not None:
                        break
                    if committed:
                        self.write_chunk(b"".join(held) + buf)
                        held, buf = [], b""
            except OSError:      # LM Studio stopped the stream: drop the upstream so Strata cancels the request
                log("client went away; closing the upstream request")
                c.close()
                return
            c.close()
            if error is not None and not retried and time.time() < deadline:
                retried = True
                log(f"retry: Strata's reply failed before its first token ({error[6:300].decode(errors='replace')})")
                if why := wait_until_ready(deadline):
                    return self.chat_error(started, 503, why)
                continue
            try:
                self.write_chunk(b"".join(held) + (error + b"\n\ndata: [DONE]\n\n" if error is not None else b"")
                                 + buf)
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                pass
            return

    def chat_error(self, started, code, message):
        if not started:
            return self.send_json(code, {"error": {"message": message, "type": "server_error", "code": code}})
        try:
            self.write_chunk(b"data: " + json.dumps({"error": {"message": message, "type": "server_error"}}).encode()
                             + b"\n\ndata: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
        except OSError:
            pass

    def proxy(self, method, body):
        try:
            c, r = upstream(method, self.path, body, timeout=3600)
        except OSError as e:
            return self.send_json(502, {"error": {"message": f"Strata not reachable: {e}"}})
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length", "server", "date"):
                self.send_header(k, v)
        stream = "text/event-stream" in (r.getheader("Content-Type") or "")
        if stream:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except OSError:      # LM Studio stopped the stream: drop the upstream so Strata cancels the request
                log("client went away; closing the upstream request")
            finally:
                c.close()
        else:
            data = r.read()
            c.close()
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


def sse_kind(ev):
    """An SSE event of a chat reply: 'comment', 'error', 'token' (the reply has begun: text, reasoning, a tool call,
    a finish or usage) or 'other' (the role chunk, [DONE])."""
    data = b"".join(line[5:].strip() for line in ev.split(b"\n") if line.startswith(b"data:"))
    if not data:
        return "comment"
    if data == b"[DONE]":
        return "other"
    try:
        c = json.loads(data)
    except ValueError:
        return "token"
    if not isinstance(c, dict):
        return "token"
    if "error" in c:
        return "error"
    if c.get("usage"):
        return "token"
    for ch in c.get("choices") or []:
        d = ch.get("delta") or {}
        if ch.get("finish_reason") or any(d.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
            return "token"
    return "other"


def wait_until_ready(deadline):
    """Wait (at least a second, for Strata to notice its engine is gone) until Strata serves this model, loaded.
    Returns None when it does, else why not (Strata serves another model, or the wait ran out)."""
    time.sleep(1)
    while time.time() < deadline:
        up, serving, loaded = strata_health()
        if up and serving != strata["name"]:
            return wrong_model(serving)
        if up and loaded:
            return None
        time.sleep(1)
    return "Strata was not ready again in time to send the request once more"


srv = ThreadingHTTPServer((opt("--host", "127.0.0.1"), int(opt("--port"))), Handler)
srv.daemon_threads = True
threading.Thread(target=watch, daemon=True).start()


def unload(*_):
    log("stop (LM Studio unloads the model)")

    def go():
        on_unload()
        srv.shutdown()
    threading.Thread(target=go).start()


for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(s, unload)
srv.serve_forever()
log("exited")
