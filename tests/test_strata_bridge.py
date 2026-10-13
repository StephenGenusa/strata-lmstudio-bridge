"""Tests without LM Studio, a GPU or a model: a fake LM Studio home (a llama.cpp backend, the engine preferences and
a stand-in `lms`), a fake Strata folder (run configs, run-*.sh scripts, GGUF files and a fake serve/server.py that
the bridge can start, swap and stop like the real one), and LM Studio's side played by the test.

  uv run python -m unittest discover -s tests -v
"""
from __future__ import annotations

import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLAMA = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.56.0"
STRATA = "strata-linux-x86_64-nvidia-cuda12-0.1.0"
CODER, SWIFT = "qwen3.8-flash-next-coder-iq1_m", "swift-1.5-iq3_xxs"

FAKE_LMS = """#!{py}
import json, sys
from pathlib import Path
home = Path({home!r})
a = sys.argv[1:]
assert a[:2] == ["runtime", "select"], a
name, version = a[2].split("@")
p = home / ".internal" / "backend-preferences-v1.json"
p.write_text(json.dumps([{{"model_format": "gguf", "name": name, "version": version}}]))
print("Selected", a[2])
"""

FAKE_LLAMA_SERVER = """#!/bin/sh
# stands in for LM Studio's llama-server: says it ran, with its arguments
echo "real llama-server $*"
"""

# A stand-in for Strata's serve/server.py: serves the run config's model_name on --port, "loads" for the config's
# fake_load_s, logs its argv (to check what the bridge started) and stops on SIGTERM like the real one.
FAKE_STRATA = r'''
import json, os, signal, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
a = sys.argv[1:]
cfg_path = a[a.index("--config") + 1]
cfg = json.load(open(cfg_path))
open(os.path.join(os.path.dirname(cfg_path), "argv.log"), "a").write(json.dumps(a) + "\n")
t0 = time.time()

class H(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass
    def reply(self, code, obj, ctype="application/json"):
        b = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"status": "ok", "model": cfg["model_name"],
                                    "loaded": time.time() - t0 >= cfg.get("fake_load_s", 0)})
        if self.path == "/props":
            return self.reply(200, {"default_generation_settings": {"n_ctx": 131072, "params": {}}, "total_slots": 1,
                                    "model_alias": cfg["model_name"], "modalities": {"vision": False},
                                    "chat_template": "{{ x }}", "chat_template_caps": {}})
        self.reply(404, {})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        here = os.path.dirname(cfg_path)
        open(os.path.join(here, "chats.log"), "a").write(json.dumps(body) + "\n")
        fail = os.path.join(here, "fail.json")         # failures to play, one per chat: the test writes them
        modes = json.load(open(fail)) if os.path.exists(fail) else []
        mode = modes.pop(0) if modes else None
        json.dump(modes, open(fail, "w"))
        if mode in (500, 503):
            return self.reply(mode, {"error": {"type": "server_error", "message": "engine starting"}})
        role = 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n: keep-alive\n\n'
        err = 'data: {"error": {"type": "server_error", "message": "verify: instantiate: out of memory"}}\n\n'
        tok = 'data: {"choices":[{"delta":{"content":"Hi from %s"}}]}\n\n' % cfg["model_name"]
        c = (role + {"error_first": err, "error_after_token": tok + err}.get(mode, tok) + "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(c)))
        self.end_headers()
        self.wfile.write(c)

srv = ThreadingHTTPServer(("127.0.0.1", int(a[a.index("--port") + 1])), H)
signal.signal(signal.SIGTERM, lambda *x: os._exit(0))
srv.serve_forever()
'''


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_for(cond, timeout=15.0, step=0.05):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(step)
    return False


class Base(unittest.TestCase):
    install_args: tuple = ()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.home = t / "lmstudio"
        llama = self.home / "extensions" / "backends" / LLAMA
        llama.mkdir(parents=True)
        (llama / "backend-manifest.json").write_text(json.dumps({
            "name": LLAMA.rsplit("-", 1)[0], "version": "2.56.0", "engine": "llama.cpp", "extension_type": "engine",
            "domains": ["llm", "embedding"], "supported_model_formats": ["gguf"], "manifest_version": "4",
            "target_libraries": [], "engine_protocol_server": {"runtime_kind": "llama-server",
                                                               "executable_relative_path": "llama-server"}}))
        (llama / "llama-server").write_text(FAKE_LLAMA_SERVER + "#" * 5000)   # LM Studio's program is > 4 KB
        (llama / "llama-server").chmod(0o755)
        for lib in ("libllama.so", "libggml-cuda.so", "llm_engine_cuda12.node", "libllama-common.so.0"):
            (llama / lib).write_bytes(b"lib")
        (llama / "libllama-common.so").symlink_to("libllama-common.so.0")   # LM Studio's relative symlinks
        (self.home / ".internal").mkdir()
        (self.home / ".internal" / "backend-preferences-v1.json").write_text(json.dumps(
            [{"model_format": "gguf", "name": LLAMA.rsplit("-", 1)[0], "version": "2.56.0"}]))
        self.lms = t / "lms"
        self.lms.write_text(FAKE_LMS.format(py=sys.executable, home=str(self.home)))
        self.lms.chmod(0o755)

        self.strata = t / "Strata"
        (self.strata / "serve").mkdir(parents=True)
        (self.strata / "serve" / "server.py").write_text(FAKE_STRATA)
        models = t / "models"
        models.mkdir()
        (models / "mmproj-Swift-BF16.gguf").write_bytes(b"GGUF")
        self.port = free_port()
        self.gguf = {}
        for tag, name, file in (("coder-iq1_m", CODER, "Coder"), ("swift-iq3_xxs", SWIFT, "Swift")):
            for part in (1, 2):
                (models / f"{file}-0000{part}-of-00002.gguf").write_bytes(b"GGUF")
            self.gguf[name] = models / f"{file}-00001-of-00002.gguf"
            cfg = self.strata / f"strata-{tag}.json"
            vision = {"args": ["--native", str(self.gguf[name]), "--vision"],    # swift sees, as in Strata's config
                      "vision": {"mmproj": str(models / "mmproj-Swift-BF16.gguf")}} if file == "Swift" else {}
            cfg.write_text(json.dumps({"args": ["--native", str(self.gguf[name])], "model_name": name,
                                       "port": self.port, "fake_load_s": 1, **vision}))
            run = self.strata / f"run-{tag}.sh"                # as Strata's setup writes it
            run.write_text(f'#!/bin/sh\ncd "{self.strata}"\nexec "{sys.executable}" "{self.strata}/serve/server.py" '
                           f'"--engine" "strata" "--config" "{cfg}" "--port" "{self.port}" "--open"\n')
            run.chmod(0o755)
        self.engines = []

    def tearDown(self):
        for p in self.engines:
            if p.poll() is None:
                p.kill()
            p.wait(10)
            for f in (p.stdout, p.stderr):
                if f:
                    f.close()
        for pid in filter(str.isdigit, os.listdir("/proc")):   # every fake Strata this test started
            try:
                if self.tmp.name.encode() in Path(f"/proc/{pid}/cmdline").read_bytes():
                    os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass
        self.tmp.cleanup()

    def run_tool(self, *a, check=True):
        cmd = [sys.executable, str(ROOT / "lmstudio_backend.py"), *a, "--lmstudio-home", str(self.home),
               "--lms", str(self.lms), "--strata-dir", str(self.strata)]   # never the real ../Strata
        if a[0] == "install":
            cmd += ["--python", sys.executable, *self.install_args]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if check and r.returncode:
            self.fail(f"{' '.join(a)} failed:\n{r.stdout}\n{r.stderr}")
        return r

    def selected(self):
        return json.loads((self.home / ".internal" / "backend-preferences-v1.json").read_text())[0]["name"]

    @property
    def dest(self):
        return self.home / "extensions" / "backends" / STRATA

    # ---- LM Studio's side
    def load(self, name):
        """Start the engine as LM Studio does; returns (process, port)."""
        port = free_port()
        p = subprocess.Popen([str(self.dest / "strata-bridge"), "--model",
                              str(self.home / "models" / "strata" / name / self.gguf[name].name),
                              "--host", "127.0.0.1", "--port", str(port), "--api-key", "k"],
                             stderr=subprocess.PIPE, text=True)
        self.engines.append(p)
        wait_for(lambda: p.poll() is not None or self.can_connect(port), 5)
        return p, port

    @staticmethod
    def can_connect(port):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
            return True
        except OSError:
            return False

    def request(self, port, path, method="GET", body=None, key="k"):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        h = {"Authorization": f"Bearer {key}"} if key else {}
        if body is not None:
            h["Content-Type"] = "application/json"
        c.request(method, path, body=None if body is None else json.dumps(body), headers=h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def healthy(self, port, timeout=15):
        return wait_for(lambda: self.request(port, "/health")[0] == 200, timeout, 0.2)

    def chat(self, port):
        return self.request(port, "/v1/chat/completions", "POST",
                            {"messages": [{"role": "user", "content": "hi"}], "stream": True})

    def strata_serving(self):
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
            c.request("GET", "/health")
            h = json.loads(c.getresponse().read())
            c.close()
            return h["model"]
        except OSError:
            return None

    def start_strata_by_hand(self, tag):
        p = subprocess.Popen(["sh", str(self.strata / f"run-{tag}.sh")], stdout=subprocess.DEVNULL)
        self.engines.append(p)
        self.assertTrue(wait_for(lambda: self.strata_serving() is not None))
        return p

    def managed(self):
        try:
            return json.loads((self.dest / "run" / "managed.json").read_text())
        except OSError:
            return None


class InstallTest(Base):
    def test_install_is_idempotent(self):
        out = self.run_tool("install", "--select").stdout
        self.assertIn("selected", out)
        self.assertTrue((self.dest / "strata-bridge").is_file())
        llama = self.dest.parent / LLAMA                     # hard links: they outlive LM Studio deleting LLAMA
        self.assertTrue(os.path.samefile(self.dest / "libllama.so", llama / "libllama.so"))
        self.assertFalse((self.dest / "libllama.so").is_symlink())
        self.assertEqual(os.readlink(self.dest / "libllama-common.so"), "libllama-common.so.0")
        self.assertTrue(os.path.samefile(self.dest / "llama-server-fallback", llama / "llama-server"))
        self.assertFalse((self.dest / "llama-server").exists())
        m = json.loads((self.dest / "backend-manifest.json").read_text())
        self.assertEqual((m["name"], m["engine"], m["engine_protocol_server"]["executable_relative_path"]),
                         ("strata-linux-x86_64-nvidia-cuda12", "llama.cpp", "strata-bridge"))
        links = sorted(p.name for p in (self.home / "models" / "strata" / CODER).iterdir())
        self.assertEqual(links, ["Coder-00001-of-00002.gguf", "Coder-00002-of-00002.gguf"])
        self.assertEqual(self.selected(), "strata-linux-x86_64-nvidia-cuda12")
        cfg = json.loads((self.dest / "strata-bridge.json").read_text())
        self.assertEqual(Path(cfg["fallback_backend"]).name, LLAMA)
        start = cfg["models"][0]["start"]                    # the run script's command, without --open
        self.assertEqual(start["argv"][1:4], [str(self.strata / "serve" / "server.py"), "--engine", "strata"])
        self.assertNotIn("--open", start["argv"])
        self.assertTrue(start["from"].endswith("run-coder-iq1_m.sh"))
        self.assertIn("Nothing to change.", self.run_tool("install", "--select").stdout)

    def test_a_vision_projector_is_linked_and_dropped_with_vision(self):
        self.run_tool("install")
        folder = self.home / "models" / "strata" / SWIFT
        self.assertEqual(os.readlink(folder / "mmproj-Swift-BF16.gguf"), str(self.gguf[SWIFT].parent / "mmproj-Swift-BF16.gguf"))
        self.assertFalse(any(p.name.startswith("mmproj") for p in (self.home / "models" / "strata" / CODER).iterdir()))
        self.assertIn("Nothing to change.", self.run_tool("install").stdout)
        cfg = self.strata / "strata-swift-iq3_xxs.json"
        c = json.loads(cfg.read_text())
        c["args"].remove("--vision")                          # vision turned off in Strata's run config
        cfg.write_text(json.dumps(c))
        self.assertIn("removed", self.run_tool("install").stdout)
        self.assertFalse((folder / "mmproj-Swift-BF16.gguf").exists())
        self.assertTrue((folder / self.gguf[SWIFT].name).is_symlink())

    def test_a_changed_file_is_put_back(self):
        self.run_tool("install")
        (self.dest / "display-data.json").write_text("edited")
        (self.dest / "libllama.so").unlink()
        out = self.run_tool("install").stdout
        self.assertIn("updated", out)
        self.assertIn("linked", out)
        self.assertIn("2 change(s).", out)

    def test_an_old_version_and_a_dropped_model_are_cleaned_up(self):
        self.run_tool("install")
        old = self.home / "extensions" / "backends" / "strata-linux-x86_64-nvidia-cuda12-0.0.9"
        old.mkdir()
        (old / "backend-manifest.json").write_text(json.dumps({"name": "strata-linux-x86_64-nvidia-cuda12"}))
        gone = self.home / "models" / "strata" / "old-model"
        gone.mkdir()
        (gone / "x.gguf").symlink_to(self.gguf[CODER])
        out = self.run_tool("install").stdout
        self.assertFalse(old.exists())
        self.assertFalse(gone.exists())
        self.assertIn("removed", out)

    def test_a_changed_library_copy_is_replaced_and_a_stray_file_removed(self):
        self.run_tool("install")
        (self.dest / "libllama.so").unlink()
        (self.dest / "libllama.so").write_bytes(b"changed")
        (self.dest / "libold.so").write_bytes(b"from another llama.cpp version")
        out = self.run_tool("install").stdout
        self.assertTrue(os.path.samefile(self.dest / "libllama.so", self.dest.parent / LLAMA / "libllama.so"))
        self.assertFalse((self.dest / "libold.so").exists())
        self.assertIn("2 change(s).", out)

    def test_an_old_symlinked_install_is_moved_to_copies(self):
        self.run_tool("install")
        lib = self.dest / "libllama.so"                       # how 0.1.0 linked the libraries
        lib.unlink()
        lib.symlink_to(self.dest.parent / LLAMA / "libllama.so")
        self.assertIn("updated", self.run_tool("install").stdout)
        self.assertFalse(lib.is_symlink())

    def test_a_replaced_llama_server_is_refused(self):
        (self.home / "extensions" / "backends" / LLAMA / "llama-server").write_text("#!/bin/sh\n")
        r = self.run_tool("install", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("reinstall that runtime", r.stderr)

    def test_uninstall_is_idempotent(self):
        self.run_tool("install", "--select")
        out = self.run_tool("uninstall").stdout
        self.assertEqual(self.selected(), LLAMA.rsplit("-", 1)[0])
        self.assertFalse(self.dest.exists())
        self.assertFalse((self.home / "models" / "strata").exists())
        self.assertTrue(self.gguf[CODER].is_file())          # the model itself is never touched
        self.assertIn("removed", out)
        self.assertIn("Nothing to change.", self.run_tool("uninstall").stdout)

    def test_lmstudio_settings_are_checked(self):
        settings = self.home / "settings.json"
        settings.write_text(json.dumps({"useLlamaCppEngineProtocolRuntime3": True, "modelLoadingGuardrails": {
            "mode": "custom", "customThresholdBytes": 100 * 2 ** 30}}))
        self.assertNotIn("WARN", self.run_tool("install").stdout)
        settings.write_text(json.dumps({"useLlamaCppEngineProtocolRuntime3": False, "modelLoadingGuardrails": {
            "mode": "custom", "customThresholdBytes": 2}}))     # smaller than the 8-byte fake model
        out = self.run_tool("install").stdout
        self.assertIn("WARN engine protocol", out)
        self.assertIn("WARN load guardrail", out)
        self.assertIn("Memory Limit to at least 1 GB", out)
        settings.write_text(json.dumps({"modelLoadingGuardrails": {"mode": "relaxed"}}))   # LM Studio's default
        out = self.run_tool("install").stdout
        self.assertIn("hold Alt and click Load Anyway", out)
        self.assertNotIn("WARN engine protocol", out)         # missing means LM Studio's default: on
        self.assertIn("ok   engine protocol", self.run_tool("status").stdout)

    def test_other_models_survive_lmstudio_deleting_that_llama_cpp(self):
        self.run_tool("install", "--select")
        backends = self.home / "extensions" / "backends"
        newer = backends / LLAMA.replace("2.56.0", "2.57.0")    # LM Studio's runtime update: a new version ...
        shutil.copytree(backends / LLAMA, newer, symlinks=True)
        (newer / "llama-server").unlink()
        (newer / "llama-server").write_text(FAKE_LLAMA_SERVER.replace("real", "newer") + "#" * 5000)
        (newer / "llama-server").chmod(0o755)
        self.assertIn("./install.sh --fallback " + newer.name, self.run_tool("status").stdout)
        shutil.rmtree(backends / LLAMA)                         # ... and the old one deleted
        out = subprocess.run([str(self.dest / "strata-bridge"), "--model", "/x/other.gguf", "--port", "1"],
                             capture_output=True, text=True, timeout=10).stdout
        self.assertEqual(out.strip(), "real llama-server --model /x/other.gguf --port 1")
        self.assertIn("LM Studio has since deleted that folder", self.run_tool("status").stdout)
        self.run_tool("install", "--select")                   # a re-run moves to the newest one
        cfg = json.loads((self.dest / "strata-bridge.json").read_text())
        self.assertEqual(Path(cfg["fallback_backend"]).name, newer.name)
        out = subprocess.run([str(self.dest / "strata-bridge"), "--model", "/x/other.gguf"],
                             capture_output=True, text=True, timeout=10).stdout
        self.assertEqual(out.strip(), "newer llama-server --model /x/other.gguf")
        self.run_tool("uninstall")
        self.assertEqual(self.selected(), newer.name.rsplit("-", 1)[0])

    def test_status_runs(self):
        self.assertIn("not installed", self.run_tool("status").stdout)
        self.run_tool("install", "--select")
        out = self.run_tool("status").stdout
        self.assertIn("(Strata)", out)
        self.assertIn("started and swapped by the bridge", out)


class BridgeTest(Base):
    """Requests through a loaded Strata model (Strata started by hand, so these do not depend on the managing)."""

    def setUp(self):
        super().setUp()
        self.run_tool("install", "--select")
        self.start_strata_by_hand("coder-iq1_m")
        self.p, self.bport = self.load(CODER)
        self.assertTrue(self.healthy(self.bport))

    def test_key_health_props_chat(self):
        self.assertEqual(self.request(self.bport, "/health", key=None)[0], 401)
        code, props = self.request(self.bport, "/props")
        p = json.loads(props)
        self.assertEqual(code, 200)
        self.assertEqual(p["default_generation_settings"]["n_ctx"], 131072)
        self.assertTrue(p["model_path"].endswith(self.gguf[CODER].name))
        self.assertEqual(p["modalities"], {"vision": False, "video": False, "audio": False})
        code, out = self.chat(self.bport)
        self.assertEqual(code, 200)
        self.assertIn(b"Hi from " + CODER.encode(), out)
        sent = json.loads((self.strata / "chats.log").read_text().splitlines()[-1])
        self.assertEqual(sent["model"], CODER)                # the bridge names Strata's model
        self.assertIn("chat: 1 messages", (self.dest / "strata-bridge.log").read_text())

    def test_tools_are_passed_on_unchanged(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "weather in a city",
                                                   "parameters": {"type": "object", "properties": {
                                                       "city": {"type": "string"}}, "required": ["city"]}}}]
        msgs = [{"role": "user", "content": "weather in Paris?"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                    "name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]
        for stream in (True, False):
            code, _ = self.request(self.bport, "/v1/chat/completions", "POST",
                                   {"messages": msgs, "tools": tools, "tool_choice": "auto", "stream": stream})
            self.assertEqual(code, 200)
            sent = json.loads((self.strata / "chats.log").read_text().splitlines()[-1])
            self.assertEqual((sent["tools"], sent["tool_choice"], sent["messages"], sent["stream"]),
                             (tools, "auto", msgs, stream))
        self.assertIn("chat: 3 messages stream=False max_tokens=None tools=1", (self.dest / "strata-bridge.log").read_text())

    def fail(self, *modes):
        (self.strata / "fail.json").write_text(json.dumps(list(modes)))

    def chats_sent(self):
        return len((self.strata / "chats.log").read_text().splitlines())

    def test_an_error_before_the_first_token_is_retried_once_unseen(self):
        for modes in (["error_first"], [500], [503, 503]):
            self.fail(*modes)
            before = self.chats_sent() if (self.strata / "chats.log").exists() else 0
            code, out = self.chat(self.bport)
            self.assertEqual(code, 200, modes)
            self.assertIn(b"Hi from " + CODER.encode(), out)
            self.assertNotIn(b"out of memory", out)
            self.assertEqual(out.count(b'"role"'), 1)             # the failed attempt's role chunk is not passed on
            self.assertEqual(self.chats_sent() - before, len(modes) + 1)
        self.assertIn("retry: Strata's reply failed before its first token", (self.dest / "strata-bridge.log").read_text())

    def test_a_second_error_or_one_after_a_token_is_passed_on(self):
        self.fail("error_first", "error_first")
        code, out = self.chat(self.bport)
        self.assertEqual(code, 200)
        self.assertIn(b"out of memory", out)
        self.assertEqual(self.chats_sent(), 2)                   # retried once, not more
        self.fail("error_after_token")
        code, out = self.chat(self.bport)
        self.assertIn(b"Hi from", out)
        self.assertIn(b"out of memory", out)
        self.assertEqual(self.chats_sent(), 3)                   # a reply under way is never sent twice

    def test_strata_down_after_the_load_is_503_not_a_crash(self):
        self.engines[0].kill()                                # the Strata started by hand
        self.engines[0].wait()
        self.assertTrue(wait_for(lambda: self.request(self.bport, "/health")[0] == 503, 5))
        self.assertIsNone(self.p.poll())

    def test_other_models_go_to_llama_server(self):
        out = subprocess.run([str(self.dest / "strata-bridge"), "--model", "/x/other.gguf", "--port", "1"],
                             capture_output=True, text=True, timeout=10).stdout
        self.assertEqual(out.strip(), "real llama-server --model /x/other.gguf --port 1")


class ManagedTest(Base):
    """The bridge starts, swaps and stops Strata as LM Studio loads and unloads its models."""

    def setUp(self):
        super().setUp()
        self.run_tool("install", "--select")

    def test_load_starts_strata_with_the_run_scripts_command(self):
        p, port = self.load(CODER)
        self.assertTrue(self.healthy(port))
        m = self.managed()
        self.assertEqual(m["model"], CODER)
        argv = json.loads((self.strata / "argv.log").read_text().splitlines()[-1])
        self.assertEqual(argv, ["--engine", "strata", "--config", str(self.strata / "strata-coder-iq1_m.json"),
                                "--port", str(self.port)])   # run-coder-iq1_m.sh's, without --open
        self.assertIn(b"Hi from " + CODER.encode(), self.chat(port)[1])

    def test_unload_stops_the_strata_it_started(self):
        p, port = self.load(CODER)
        self.assertTrue(self.healthy(port))
        pid = self.managed()["pid"]
        p.send_signal(signal.SIGTERM)                         # LM Studio unloads the model
        self.assertEqual(p.wait(70), 0)
        self.assertTrue(wait_for(lambda: not Path(f"/proc/{pid}").exists(), 5))
        self.assertIsNone(self.strata_serving())

    def test_unload_leaves_a_strata_started_by_hand_running(self):
        by_hand = self.start_strata_by_hand("coder-iq1_m")
        p, port = self.load(CODER)
        self.assertTrue(self.healthy(port))
        self.assertIsNone(self.managed())                     # used, not started: not the bridge's to stop
        p.send_signal(signal.SIGTERM)
        p.wait(10)
        self.assertIsNone(by_hand.poll())
        self.assertEqual(self.strata_serving(), CODER)

    def test_loading_the_other_model_swaps_strata_and_drops_the_first(self):
        a, aport = self.load(CODER)
        self.assertTrue(self.healthy(aport))
        self.assertTrue(wait_for(lambda: f"ready: Strata serves {CODER}" in
                                 (self.dest / "strata-bridge.log").read_text(), 5))
        first = self.managed()["pid"]
        b, bport = self.load(SWIFT)                           # LM Studio loads swift while coder is loaded
        self.assertTrue(self.healthy(bport, 30))
        self.assertEqual(self.strata_serving(), SWIFT)
        self.assertFalse(Path(f"/proc/{first}").exists() and b"server.py" in Path(f"/proc/{first}/cmdline").read_bytes())
        self.assertEqual(a.wait(10), 0)                       # the coder's engine ends: LM Studio drops coder
        self.assertIn("now serves", a.stderr.read())
        self.assertIn(b"Hi from " + SWIFT.encode(), self.chat(bport)[1])
        self.assertEqual(self.managed()["model"], SWIFT)

    def test_loading_swaps_a_strata_started_by_hand(self):
        by_hand = self.start_strata_by_hand("coder-iq1_m")
        p, port = self.load(SWIFT)
        self.assertTrue(self.healthy(port, 30))
        self.assertIsNotNone(by_hand.poll())                  # stopped (SIGTERM), as closing its window does
        self.assertEqual(self.strata_serving(), SWIFT)

    def test_a_port_used_by_another_program_fails_the_load(self):
        other = socket.socket()
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind(("127.0.0.1", self.port))
        other.listen()
        try:
            p, _ = self.load(CODER)
            self.assertEqual(p.wait(10), 1)
            self.assertIn("used by another program", p.stderr.read())
        finally:
            other.close()


class KeepRunningTest(Base):
    install_args = ("--keep-strata-running",)

    def test_unload_leaves_it_running(self):
        self.run_tool("install", "--select")
        p, port = self.load(CODER)
        self.assertTrue(self.healthy(port))
        p.send_signal(signal.SIGTERM)
        p.wait(10)
        self.assertEqual(self.strata_serving(), CODER)


class UnmanagedTest(Base):
    """--no-manage: you start Strata; a load waits for it, and fails at once when it serves another model."""
    install_args = ("--no-manage", "--wait-for-strata", "2")

    def setUp(self):
        super().setUp()
        self.run_tool("install", "--select")

    def test_strata_serving_another_model_fails_the_load_at_once(self):
        self.start_strata_by_hand("swift-iq3_xxs")
        t = time.time()
        p, _ = self.load(CODER)
        self.assertEqual(p.wait(10), 1)
        self.assertLess(time.time() - t, 4)
        self.assertIn(f"Strata is serving '{SWIFT}'", p.stderr.read())
        self.assertEqual(self.strata_serving(), SWIFT)        # not swapped

    def test_strata_not_running_fails_the_load_after_the_wait(self):
        p, port = self.load(CODER)
        self.assertEqual(self.request(port, "/health")[0], 503)
        self.assertEqual(p.wait(15), 1)
        self.assertIn("did not become ready", p.stderr.read())

    def test_strata_started_while_waiting_loads(self):
        p, port = self.load(CODER)
        self.start_strata_by_hand("coder-iq1_m")
        self.assertTrue(self.healthy(port))
        time.sleep(2)                                         # past the 2 s wait: it is ready, so it stays
        self.assertIsNone(p.poll())

    def test_a_chat_after_strata_switched_models_is_refused_then_the_engine_ends(self):
        by_hand = self.start_strata_by_hand("coder-iq1_m")
        p, port = self.load(CODER)
        self.assertTrue(self.healthy(port))
        by_hand.terminate()
        by_hand.wait()
        self.start_strata_by_hand("swift-iq3_xxs")            # restarted by hand with the other model
        code, body = self.chat(port)
        if code != 503:                                       # the engine may already have ended (that is fine)
            self.assertIsNotNone(p.poll())
        else:
            self.assertIn(b"restart Strata", body)
        self.assertEqual(p.wait(10), 0)                       # and it ends: LM Studio drops the model
        self.assertFalse((self.strata / "chats.log").exists())   # never answered by the wrong model


class CaptureToolTest(Base):
    def run_capture(self, cmd, check=True):
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "capture_engine_protocol.py"), cmd,
                            "--lmstudio-home", str(self.home), "--python", sys.executable],
                           capture_output=True, text=True)
        if check and r.returncode:
            self.fail(r.stdout + r.stderr)
        return r

    def test_install_and_uninstall_are_idempotent_and_guarded(self):
        srv = self.home / "extensions" / "backends" / LLAMA / "llama-server"
        srv.write_bytes(b"\x7fELF" + b"\0" * 5000)               # a real program
        self.run_capture("install")
        self.assertEqual((srv.parent / "llama-server.real").read_bytes()[:4], b"\x7fELF")
        self.assertIn("Nothing to change.", self.run_capture("install").stdout)   # never wraps the wrapper
        self.assertEqual((srv.parent / "llama-server.real").read_bytes()[:4], b"\x7fELF")
        self.run_capture("uninstall")
        self.assertEqual(srv.read_bytes()[:4], b"\x7fELF")
        self.assertFalse((srv.parent / "llama-server.real").exists())
        self.assertIn("Nothing to change.", self.run_capture("uninstall").stdout)

    def test_a_lost_program_is_reported_not_made_worse(self):
        srv = self.home / "extensions" / "backends" / LLAMA / "llama-server"
        srv.write_text("#!/bin/sh\n")                           # both copies are shims (what happened once)
        (srv.parent / "llama-server.real").write_text("#!/bin/sh\n")
        for cmd in ("install", "uninstall"):
            r = self.run_capture(cmd, check=False)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("reinstall this runtime", r.stderr)


if __name__ == "__main__":
    unittest.main()


ORIGINAL_MODELS = """class Service:
    def __init__(self):
        self.started_at = time.time()

def make_handler(svc):
    def do_GET(self, path):
            if path == "/health":
                pass
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    loaded = svc.loaded()
                    model = {"id": svc.model, "object": "model", "status": {"value": "loaded"},
                             "meta": {"n_ctx": svc.reported_ctx()}}
                    return model
"""


class PatchTest(Base):
    """strata_server_patch.py, alone and through install/uninstall."""

    def setUp(self):
        super().setUp()
        self.server = self.strata / "serve" / "server.py"
        self.server.write_text(FAKE_STRATA + "\n" + ORIGINAL_MODELS)
        self.server.chmod(0o640)

    def patcher(self, cmd):
        return subprocess.run([sys.executable, str(ROOT / "strata_server_patch.py"), cmd, "--strata-dir",
                               str(self.strata)], capture_output=True, text=True, check=True).stdout

    def test_apply_and_revert_are_idempotent(self):
        before = self.server.read_text()
        self.assertIn("not patched", self.patcher("status"))
        self.assertIn("patched: /v1/models lists", self.patcher("apply"))
        after = self.server.read_text()
        self.assertIn('"created": int(svc.started_at), "owned_by": "strata",', after)
        self.assertIn("(StrataBridge patch)", after)
        compile(after, "server.py", "exec")
        self.assertEqual(self.server.stat().st_mode & 0o777, 0o640)
        self.assertIn("unchanged", self.patcher("apply"))
        self.assertEqual(self.server.read_text(), after)
        self.assertIn("patch removed", self.patcher("revert"))
        self.assertEqual(self.server.read_text(), before)     # byte for byte
        self.assertIn("unchanged", self.patcher("revert"))

    def test_an_upstream_fix_or_changed_code_is_left_alone(self):
        upstream = (FAKE_STRATA + "\n" + ORIGINAL_MODELS).replace(
            '"object": "model", ', '"object": "model", "created": 1, "owned_by": "strata", ')
        self.server.write_text(upstream)
        self.assertIn("no patch needed", self.patcher("apply"))
        self.assertIn("unchanged", self.patcher("revert"))
        self.assertEqual(self.server.read_text(), upstream)
        changed = ORIGINAL_MODELS.replace('"object": "model"', '"object": "a-model"')
        self.server.write_text(changed)
        self.assertIn("code changed: not patched", self.patcher("apply"))
        self.assertEqual(self.server.read_text(), changed)

    def test_install_patches_and_uninstall_reverts(self):
        before = self.server.read_text()
        self.assertIn("patched", self.run_tool("install").stdout)
        self.assertIn("(StrataBridge patch)", self.server.read_text())
        self.assertIn("Nothing to change.", self.run_tool("install").stdout)
        self.assertIn("server.py        patched", self.run_tool("status").stdout)
        self.assertIn("reverted", self.run_tool("uninstall").stdout)
        self.assertEqual(self.server.read_text(), before)

    def test_no_patch_strata(self):
        before = self.server.read_text()
        self.run_tool("install", "--no-patch-strata")
        self.assertEqual(self.server.read_text(), before)

    def run_update(self, code):
        """./update-strata.sh with a fake Strata update.sh that records whether server.py was patched meanwhile."""
        upd = self.strata / "update.sh"
        upd.write_text(f'#!/bin/sh\ngrep -c "StrataBridge patch" serve/server.py > during.txt\nexit {code}\n')
        upd.chmod(0o755)
        env = {**os.environ, "LMS_LMSTUDIO_HOME": str(self.home), "PATH": f"{self.lms.parent}:{os.environ['PATH']}"}
        return subprocess.run([str(ROOT / "update-strata.sh"), "--strata-dir", str(self.strata)], env=env,
                              capture_output=True, text=True, timeout=120)

    def test_update_strata_takes_the_patch_out_while_strata_updates(self):
        self.run_tool("install", "--select")
        for code in (0, 3):                                   # a failed update gets the patch back too
            r = self.run_update(code)
            self.assertEqual(r.returncode, code, r.stdout + r.stderr)
            self.assertEqual((self.strata / "during.txt").read_text().strip(), "0")
            self.assertIn("(StrataBridge patch)", self.server.read_text())
