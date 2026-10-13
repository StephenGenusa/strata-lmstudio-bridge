"""lmstudio_backend.py - install, remove or check the "Strata" engine in LM Studio, so LM Studio (and LM Link) can
serve a Strata model.

LM Studio runs a GGUF model by starting its backend's llama-server and sending it GET /health, GET /props and
POST /v1/chat/completions. The Strata backend starts bridge/strata-bridge.py instead: for a Strata model it forwards
those requests to a running Strata server; every other model goes to the llama.cpp backend's own llama-server.

Every command is idempotent: it changes only what differs from the wanted state, says what it did, and a second run
reports "Nothing to change". Nothing outside LM Studio's backend folder and models/strata/ is written, except the
engine selection (through LM Studio's own `lms runtime select`) and a two-field patch to Strata's serve/server.py
(strata_server_patch.py; uninstall takes it out again, --no-patch-strata skips it).

  lmstudio_backend.py install [--select]     # install for every strata-*.json in the Strata folder
  lmstudio_backend.py uninstall              # remove it; selects llama.cpp again if Strata was selected
  lmstudio_backend.py status                 # what is installed, selected and running
"""
from __future__ import annotations

import argparse
import filecmp
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import strata_server_patch

HERE = Path(__file__).resolve().parent
BRIDGE_SRC = HERE / "bridge" / "strata-bridge.py"
NAME = "strata-linux-x86_64-nvidia-cuda12"
VERSION = "0.1.0"
BRIDGE = "strata-bridge"
FALLBACK_EXE = "llama-server-fallback"                     # the fallback's llama-server, kept next to its libraries
OWN_FILES = ("backend-manifest.json", "display-data.json", "engine-protocol-server-artifacts.json", BRIDGE,
             "strata-bridge.json", "strata-bridge.log")
changes = 0


def say(what: str, path: Path | str, quiet: bool = False) -> None:
    global changes
    if what != "unchanged":
        changes += 1
    if what != "unchanged" or not quiet:
        print(f"  {what:9} {path}")


# --------------------------------------------------------------------------------------------- idempotent writes

def write(path: Path, data: bytes, mode: int = 0o644) -> None:
    old = path.read_bytes() if path.is_file() and not path.is_symlink() else None
    if old == data and (path.stat().st_mode & 0o777) == mode:
        return say("unchanged", path, True)
    if path.is_symlink():
        path.unlink()
    path.write_bytes(data)
    path.chmod(mode)
    say("written" if old is None else "updated", path)


def link(path: Path, target: Path) -> None:
    if path.is_symlink():
        if os.readlink(path) == str(target):
            return say("unchanged", path, True)
        path.unlink()
        path.symlink_to(target)
        return say("relinked", path)
    if path.exists():
        sys.exit(f"{path} exists and is not a link: not touching it")
    path.symlink_to(target)
    say("linked", path)


def share(path: Path, src: Path) -> None:
    """Make path a copy of the fallback llama.cpp's file src that does not depend on that folder: a hard link (no
    extra space, and it stays when LM Studio deletes that llama.cpp version after an update), a real copy across file
    systems, or for a symlink (libfoo.so -> libfoo.so.0.6.0) the same relative symlink."""
    there = path.exists() or path.is_symlink()
    if src.is_symlink():
        if path.is_symlink() and os.readlink(path) == os.readlink(src):
            return say("unchanged", path, True)
        if there:
            path.unlink()
        path.symlink_to(os.readlink(src))
        return say("updated" if there else "linked", path)
    if path.is_file() and not path.is_symlink() and (os.path.samefile(path, src) or filecmp.cmp(path, src, False)):
        return say("unchanged", path, True)
    if there:
        path.unlink()
    try:
        os.link(src, path)
    except OSError:                                         # another file system
        shutil.copy2(src, path)
    say("updated" if there else "linked", path)


def remove_tree(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
        say("removed", path)


# --------------------------------------------------------------------------------------------- LM Studio

def lms_home(arg: str | None) -> Path:
    home = Path(arg or os.environ.get("LMS_LMSTUDIO_HOME") or Path.home() / ".lmstudio").expanduser()
    if not (home / "extensions" / "backends").is_dir():
        sys.exit(f"no LM Studio backends folder under {home}: is LM Studio installed? (--lmstudio-home)")
    return home


def backends(home: Path) -> Path:
    return home / "extensions" / "backends"


def dest_dir(home: Path) -> Path:
    return backends(home) / f"{NAME}-{VERSION}"


def our_backends(home: Path) -> list[Path]:
    """Every Strata backend folder (this version and older ones), recognised by the manifest's name."""
    found = []
    for d in backends(home).glob(f"{NAME}-*"):
        try:
            if json.loads((d / "backend-manifest.json").read_text()).get("name") == NAME:
                found.append(d)
        except (OSError, ValueError):
            pass
    return sorted(found)


def selected_gguf(home: Path) -> str | None:
    """The GGUF engine LM Studio has selected, as a backend folder name (name-version)."""
    try:
        prefs = json.loads((home / ".internal" / "backend-preferences-v1.json").read_text())
    except (OSError, ValueError):
        return None
    for p in prefs:
        if p.get("model_format") == "gguf":
            return f"{p['name']}-{p['version']}"
    return None


def version_key(d: Path) -> list[int]:
    return [int(x) for x in d.name.rsplit("-", 1)[-1].split(".") if x.isdigit()]


def fallback_backend(home: Path, arg: str | None) -> Path:
    """The llama.cpp backend that runs every non-Strata model (and lends the Strata backend its libraries)."""
    if arg:
        cand = Path(arg) if os.sep in arg else backends(home) / arg
    else:
        sel = selected_gguf(home)
        cand = backends(home) / sel if sel and not sel.startswith(NAME) else None
        if cand is None:                           # Strata is selected (a re-run): keep the fallback it has
            try:
                cand = Path(json.loads((dest_dir(home) / "strata-bridge.json").read_text())["fallback_backend"])
            except (OSError, ValueError, KeyError):
                cand = None
        if cand is None or not cand.is_dir():      # else the newest CUDA 12 llama.cpp
            found = sorted(backends(home).glob("llama.cpp-linux-x86_64-nvidia-cuda12-avx2-*"), key=version_key)
            cand = found[-1] if found else None
    if cand is None or not (cand / "backend-manifest.json").is_file():
        sys.exit("no llama.cpp backend found to fall back to: install one in LM Studio, or pick one with --fallback")
    m = json.loads((cand / "backend-manifest.json").read_text())
    if m.get("engine") != "llama.cpp" or m.get("engine_protocol_server", {}).get("runtime_kind") != "llama-server":
        sys.exit(f"{cand.name} is not a llama.cpp engine-protocol backend")
    if not (cand / "llama-server").is_file() or (cand / "llama-server").stat().st_size < 4096:
        sys.exit(f"{cand / 'llama-server'} is missing or is not LM Studio's program: reinstall that runtime "
                 f"(lms runtime remove / lms runtime get)")
    return cand


def newer_llama(home: Path, fb: Path) -> Path | None:
    """A newer version of the fallback's llama.cpp that LM Studio has installed (after one of its runtime updates)."""
    family = fb.name.rsplit("-", 1)[0]
    found = [d for d in backends(home).glob(f"{family}-*") if d.name.rsplit("-", 1)[0] == family
             and (d / "llama-server").is_file()]
    best = max(found, key=version_key, default=None)
    return best if best is not None and version_key(best) > version_key(fb) else None


def lms_exe(home: Path, arg: str | None) -> str:
    return arg or shutil.which("lms") or str(home / "bin" / "lms")


def lms(exe: str, *a: str) -> None:
    print(f"  running   lms {' '.join(a)}")
    subprocess.run([exe, *a], check=True)


def as_alias(folder: str) -> str:
    name, version = folder.rsplit("-", 1)                  # backend folder name-version -> lms alias name@version
    return f"{name}@{version}"


# --------------------------------------------------------------------------------------------- Strata

def strata_dir(arg: str | None) -> Path:
    d = Path(arg or os.environ.get("STRATA_DIR") or HERE.parent / "Strata").expanduser().resolve()
    if not d.is_dir():
        sys.exit(f"Strata folder {d} not found: pass --strata-dir or set STRATA_DIR")
    return d


def start_command(sdir: Path, cfg: Path, port: int) -> dict:
    """How Strata is started for this run config: the command of the run-<model>.sh Strata's setup wrote next to it
    (the same server, config and port as when you start it yourself), without --open (no browser from LM Studio).
    Without a run script: the same command, built from the Strata folder's .venv."""
    script = sdir / ("run-" + cfg.stem[len("strata-"):] + ".sh")
    if script.is_file():
        cwd, argv = str(sdir), None
        for line in script.read_text().splitlines():
            w = shlex.split(line)
            if w[:1] == ["cd"] and len(w) == 2:
                cwd = w[1]
            elif w[:1] == ["exec"]:
                argv = [x for x in w[1:] if x != "--open"]
        if argv:
            return {"argv": argv, "cwd": cwd, "from": str(script)}
    py = sdir / ".venv" / "bin" / "python"
    return {"argv": [str(py), str(sdir / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg),
                     "--port", str(port)], "cwd": str(sdir), "from": "built (no run script)"}


def run_configs(sdir: Path, paths: list[str], manage: bool = True) -> list[dict]:
    """The Strata models, from the run configs Strata's setup writes (strata-*.json in the Strata folder)."""
    files = [Path(p).resolve() for p in paths] if paths else sorted(sdir.glob("strata-*.json"))
    models = []
    for f in files:
        c = json.loads(f.read_text())
        a = c.get("args", [])
        if "--native" not in a or not c.get("model_name"):
            print(f"  skipped   {f} (no --native model or model_name)")
            continue
        host = c.get("host") or "127.0.0.1"
        mmproj = (c.get("vision") or {}).get("mmproj") if "--vision" in a else None
        port = int(c.get("port", 8080))
        models.append({"gguf": a[a.index("--native") + 1], "name": c["model_name"],
                       "url": f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}",
                       "api_key": c.get("api_key"), "start": start_command(sdir, f, port) if manage else None,
                       "config": str(f), "mmproj": mmproj})
    if not models:
        sys.exit(f"no Strata run config (strata-*.json) in {sdir}: run Strata's setup first, or pass --config")
    return models


def shards(gguf: Path) -> list[Path]:
    """A split GGUF's parts (name-00001-of-0000N.gguf), else the file itself."""
    if "-00001-of-" in gguf.name:
        base = gguf.name.split("-00001-of-")[0]
        return sorted(gguf.parent.glob(f"{base}-*-of-*.gguf"))
    return [gguf]


# --------------------------------------------------------------------------------------------- commands

def install(a) -> None:
    home = lms_home(a.lmstudio_home)
    fb = fallback_backend(home, a.fallback)
    sdir = strata_dir(a.strata_dir)
    models = run_configs(sdir, a.config, manage=not a.no_manage)
    python = a.python or str(HERE / ".venv" / "bin" / "python")
    if not Path(python).is_file():
        sys.exit(f"{python} not found: run ./install.sh (it creates the venv with uv)")
    dest = dest_dir(home)
    print(f"backend {dest}\n  (llama.cpp for other models: {fb.name})")
    for old in our_backends(home):
        if old != dest:                                     # a Strata backend of another version
            remove_tree(old)
    dest.mkdir(exist_ok=True)

    m = json.loads((fb / "backend-manifest.json").read_text())
    m.update(name=NAME, version=VERSION, domains=["llm"],
             engine_protocol_server={"runtime_kind": "llama-server", "executable_relative_path": BRIDGE})
    write(dest / "backend-manifest.json", (json.dumps(m, indent=2) + "\n").encode())
    write(dest / "display-data.json", (json.dumps([["en", {
        "langKey": "en", "displayName": "Strata",
        "description": f"Runs Strata models on a running Strata server; other GGUF models go to llama.cpp ({fb.name})",
        "releaseNotes": [{"version": VERSION, "releaseNotes": "- First build of the Strata bridge\n"}]}]]) + "\n").encode())

    libs = sorted(p.name for p in fb.iterdir() if p.name not in OWN_FILES and p.name != "llama-server"
                  and not p.name.startswith(("llama-server.", BRIDGE)))
    art = {"schema_version": 1, "runtime_kind": "llama-server", "executable_relative_path": BRIDGE,
           "files": [{"relative_path": n, "executable": False} for n in libs if n.endswith((".so", ".node"))
                     or ".so." in n] + [{"relative_path": BRIDGE, "executable": True}]}
    write(dest / "engine-protocol-server-artifacts.json", (json.dumps(art, indent=2) + "\n").encode())

    src = BRIDGE_SRC.read_text().split("\n", 1)[1]           # the source without its #! line
    write(dest / BRIDGE, f"#!{python} -I\n{src}".encode(), 0o755)
    cfg = {"fallback_backend": str(fb), "log_dir": str(dest), "wait_for_strata_s": a.wait_for_strata,
           "stop_on_unload": not a.keep_strata_running,
           "models": [{k: v for k, v in x.items() if k != "config"} for x in models]}
    write(dest / "strata-bridge.json", (json.dumps(cfg, indent=2) + "\n").encode())

    for n in libs:                                          # the libraries LM Studio may load for this engine
        share(dest / n, fb / n)
    share(dest / FALLBACK_EXE, fb / "llama-server")          # runs the other models, with those libraries
    for p in dest.iterdir():                                # files left from another llama.cpp version
        if not p.is_dir() and p.name not in libs and p.name not in OWN_FILES and p.name != FALLBACK_EXE:
            p.unlink()
            say("removed", p)

    wanted = set()
    for x in models:
        folder = home / "models" / "strata" / x["name"]
        print(f"model {x['name']} -> {x['url']}\n  ({x['config']}; "
              + (f"started with {x['start']['from']})" if x["start"] else "Strata started by you)"))
        parts = shards(Path(x["gguf"]))
        missing = [p for p in parts if not p.is_file()] or ([] if parts else [Path(x["gguf"])])
        if missing:
            print(f"  skipped   {folder}: {missing[0]} is missing")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        wanted.add(folder)
        for p in parts:
            link(folder / p.name, p)
        if x.get("mmproj"):                # LM Studio takes images for a model with an mmproj-*.gguf next to it
            proj = Path(x["mmproj"])
            if proj.is_file():
                link(folder / (proj.name if proj.name.startswith("mmproj") else "mmproj-" + proj.name), proj)
            else:
                print(f"  skipped   {proj}: missing, so LM Studio will not send this model images")
        for p in folder.iterdir():         # a link that is no longer wanted (a dropped vision projector)
            if p.is_symlink() and p.name not in {q.name for q in parts} and not (
                    x.get("mmproj") and Path(x["mmproj"]).is_file() and os.path.samefile(p, x["mmproj"])):
                p.unlink()
                say("removed", p)
    prune_models(home, keep=wanted)

    if not a.no_patch_strata:
        patch_strata(sdir)

    if a.select:
        if selected_gguf(home) == dest.name:
            say("unchanged", "engine selection (Strata)", True)
        else:
            lms(lms_exe(home, a.lms), "runtime", "select", as_alias(dest.name))
            say("selected", "engine selection: Strata for GGUF")
    print_settings(home, models, only_problems=True)
    if newer := newer_llama(home, fb):
        print(f"note: LM Studio has a newer llama.cpp ({newer.name}); other models keep running on {fb.name}. "
              f"To move them: ./install.sh --fallback {newer.name}")


def patch_strata(sdir: Path) -> None:
    """Strata's /v1/models gets the two fields strict OpenAI clients need (strata_server_patch.py)."""
    path = sdir / "serve" / "server.py"
    print(f"Strata {path}")
    what = strata_server_patch.apply(path)
    if what in ("patched", "unchanged"):
        say(what, f"{path.name}: /v1/models lists created and owned_by", what == "unchanged")
    else:
        print(f"  {'skipped':9} {strata_server_patch.EXPLAIN[what]}")


def prune_models(home: Path, keep: set[Path]) -> None:
    """Remove the model links (only links) under models/strata/ that are not wanted, and emptied folders."""
    root = home / "models" / "strata"
    if not root.is_dir():
        return
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if folder in keep:
            continue
        for p in folder.iterdir():
            if p.is_symlink():
                p.unlink()
                say("removed", p)
        if not any(folder.iterdir()):
            folder.rmdir()
            say("removed", folder)
    if not any(root.iterdir()):
        root.rmdir()
        say("removed", root)


def read_json(p: Path) -> dict:
    try:
        d = json.loads(p.read_text())
        return d.get("json", d) if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def gib(n: float) -> str:
    return f"{n / 2 ** 30:.1f}"


def lmstudio_settings(home: Path, models: list[dict]) -> list[tuple[bool, str, str]]:
    """LM Studio's settings that matter for the Strata engine, as (ok, name, explanation). Read only: LM Studio owns
    these files and rewrites them while it runs, so they are changed in LM Studio (see the README's Quick Start)."""
    s = read_json(home / "settings.json")
    out = []

    on = s.get("useLlamaCppEngineProtocolRuntime3", True)    # LM Studio 0.4.26's default is on
    out.append((on is not False, "engine protocol",
                "on: LM Studio starts each engine as its own program, so it starts strata-bridge" if on is not False else
                "OFF (useLlamaCppEngineProtocolRuntime3 in settings.json): LM Studio then runs llama.cpp inside its "
                "own process and never starts strata-bridge. Turn on 'Use engine protocol runtimes' (Developer "
                "settings) or set it to true while LM Studio is closed"))

    sizes = []
    for x in models:
        try:
            proj = [Path(x["mmproj"])] if x.get("mmproj") else []    # LM Studio counts the projector too
            sizes.append((sum(p.stat().st_size for p in shards(Path(x["gguf"])) + proj), x["name"]))
        except OSError:
            pass
    g = s.get("modelLoadingGuardrails") or {}
    mode = g.get("mode", "?")
    if sizes:
        big, name = max(sizes)
        need = f"the biggest Strata model ({name}) is {gib(big)} GB on disk"
        if mode == "off":
            out.append((True, "load guardrail", f"off; {need}"))
        elif mode == "custom":
            limit = int(g.get("customThresholdBytes") or 0)
            ok = limit >= big
            out.append((ok, "load guardrail", f"custom, Memory Limit {gib(limit)} GB; {need}" + (
                "" if ok else f": LM Studio refuses it. Set Model Loading Guardrails > Custom > Memory Limit to at "
                              f"least {int(big / 2 ** 30) + 1} GB")))
        else:
            anyway = g.get("alwaysAllowLoadAnyway")
            out.append((False, "load guardrail", f"{mode}; {need}, and LM Studio refuses a load that big here "
                        f"unless you {'click' if anyway else 'hold Alt and click'} Load Anyway. Set Model Loading "
                        f"Guardrails > Custom > Memory Limit to at least {int(big / 2 ** 30) + 1} GB"))

    link = read_json(home / ".internal" / "lm-link-config.json")
    if link:
        ok = link.get("allowLoadingModelsOnThisMachine") is not False and not link.get("forceDisabled")
        out.append((ok, "LM Link", ("other devices may load models on this PC" if ok else
                                    "'Allow loading models on this machine' is off: other devices cannot use the "
                                    "Strata models") + f" (device name {link.get('deviceName', '?')})"))

    srv = read_json(home / ".internal" / "http-server-config.json")
    ttl = (s.get("developer") or {}).get("jitModelTTL") or {}
    if srv.get("justInTimeModelLoading") and ttl.get("enabled"):
        out.append((True, "JIT unload", f"a model loaded on demand by an API request is unloaded after "
                    f"{ttl.get('ttlSeconds', '?')} s unused, and with it a Strata the bridge started"))
    return out


def print_settings(home: Path, models: list[dict], only_problems: bool) -> None:
    rows = lmstudio_settings(home, models)
    rows = [r for r in rows if not r[0]] if only_problems else rows
    if rows:
        print("LM Studio settings" + (" to change:" if only_problems else ""))
    for ok, name, text in rows:
        print(f"  {'ok  ' if ok else 'WARN'} {name:15} {text}")


def running(pid: int) -> bool:
    """Running and not a zombie (a stopped process stays one until its parent reaps it)."""
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, ValueError, IndexError):
        return False


def managed_strata(d: Path) -> dict | None:
    """The Strata server the bridge started (run/managed.json), if it still runs."""
    try:
        m = json.loads((d / "run" / "managed.json").read_text())
        cmd = Path(f"/proc/{m['pid']}/cmdline").read_bytes()
        return m if b"serve/server.py" in cmd and running(m["pid"]) else None
    except (OSError, ValueError, KeyError):
        return None


def stop_managed(d: Path) -> None:
    m = managed_strata(d)
    if not m:
        return
    try:
        os.killpg(m["pid"], signal.SIGTERM)                  # its own session, started by the bridge
    except OSError:
        pass
    for _ in range(600):
        if not running(m["pid"]):
            break
        time.sleep(0.1)
    say("stopped", f"Strata (pid {m['pid']}, {m['model']}) that the bridge started")


def uninstall(a) -> None:
    home = lms_home(a.lmstudio_home)
    sel = selected_gguf(home)
    if sel and sel.startswith(NAME):                         # LM Studio needs a GGUF engine: give llama.cpp back
        try:
            fb = Path(json.loads((backends(home) / sel / "strata-bridge.json").read_text())["fallback_backend"])
        except (OSError, ValueError, KeyError):
            fb = None
        if fb is None or not fb.is_dir():
            fb = fallback_backend(home, a.fallback)
        lms(lms_exe(home, a.lms), "runtime", "select", as_alias(fb.name))
        say("selected", f"engine selection: {fb.name} for GGUF")
    for d in our_backends(home):
        stop_managed(d)                                     # a Strata you started yourself is not touched
        remove_tree(d)
    prune_models(home, keep=set())
    path = strata_server_patch.server_py(a.strata_dir)       # only this project's own patch is taken out
    if path.is_file() and strata_server_patch.revert(path) == "reverted":
        say("reverted", f"{path}: the /v1/models patch")


def status(a) -> None:
    home = lms_home(a.lmstudio_home)
    print(f"LM Studio home   {home}")
    found = our_backends(home)
    print(f"Strata backend   {', '.join(d.name for d in found) if found else 'not installed'}")
    sel = selected_gguf(home)
    print(f"GGUF engine      {sel or '?'}{'  (Strata)' if sel and sel.startswith(NAME) else ''}")
    for d in found:
        try:
            cfg = json.loads((d / "strata-bridge.json").read_text())
        except (OSError, ValueError):
            print("  strata-bridge.json missing: run ./install.sh")
            continue
        fb = Path(cfg["fallback_backend"])
        own = d / FALLBACK_EXE
        ok = own.is_file() and own.stat().st_size >= 4096
        print(f"fallback         {fb.name} for other GGUF models "
              + ("(own copy ok" + ("" if fb.is_dir() else "; LM Studio has since deleted that folder") + ")"
                 if ok else "(own copy missing: run ./install.sh)"))
        if newer := newer_llama(home, fb):
            print(f"  newer llama.cpp {newer.name}: ./install.sh --fallback {newer.name} moves other models to it")
        broken = [p.name for p in d.iterdir() if p.is_symlink() and not p.exists()]
        if broken:
            print(f"  broken links   {', '.join(broken)}: run ./install.sh")
        exe = (d / BRIDGE).read_text().split("\n", 1)[0][2:].split()[0]
        print(f"bridge python    {exe} ({'ok' if Path(exe).is_file() else 'missing: run ./install.sh'})")
        mode = ("not managed (you start Strata)" if not any(x.get("start") for x in cfg["models"]) else
                "started and swapped by the bridge" + ("" if cfg.get("stop_on_unload", True) else
                                                       ", kept running after unload"))
        m = managed_strata(d)
        print(f"Strata           {mode}"
              + (f"; running: pid {m['pid']} for {m['model']} (started by the bridge)" if m else ""))
        for x in cfg["models"]:
            link_dir = home / "models" / "strata" / x["name"]
            try:
                with urllib.request.urlopen(x["url"] + "/health", timeout=2) as r:
                    h = json.loads(r.read())
                up = (f"serving {h.get('model')}" + ("" if h.get("loaded") else " (loading)")
                      if h.get("model") == x["name"] else f"serving another model ({h.get('model')})")
            except (OSError, ValueError):
                up = "not running"
            print(f"model            {x['name']}: {'linked' if link_dir.is_dir() else 'not linked'}; "
                  f"Strata at {x['url']} {up}")
        print_settings(home, cfg["models"], only_problems=False)
        path = strata_server_patch.server_py(a.strata_dir)
        if path.is_file():
            print(f"server.py        {strata_server_patch.EXPLAIN[strata_server_patch.state(path.read_text())]}")
        log = d / "strata-bridge.log"
        if log.is_file():
            tail = log.read_text().splitlines()[-3:]
            print("bridge log       " + "\n                 ".join(tail))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("install", "uninstall", "status"):
        p = sub.add_parser(name)
        p.add_argument("--lmstudio-home", help="LM Studio's folder (default $LMS_LMSTUDIO_HOME or ~/.lmstudio)")
        p.add_argument("--lms", help="the lms command (default: on PATH, else <LM Studio home>/bin/lms)")
        p.add_argument("--fallback", help="the llama.cpp backend folder for other models (default: the one "
                       "selected in LM Studio, else the newest CUDA 12 llama.cpp)")
        p.add_argument("--strata-dir", help="the Strata folder (default $STRATA_DIR or ../Strata)")
        if name == "install":
            p.add_argument("--config", action="append", default=[],
                           help="a Strata run config (repeatable; default every strata-*.json in the Strata folder)")
            p.add_argument("--python", help="the interpreter the bridge runs with (default: this project's .venv)")
            p.add_argument("--select", action="store_true", help="make Strata the engine LM Studio uses for GGUF")
            p.add_argument("--wait-for-strata", type=int, default=600, metavar="SECONDS",
                           help="how long a load waits for Strata to be ready before it fails (default 600)")
            p.add_argument("--no-manage", action="store_true",
                           help="never start, stop or swap Strata: you start it with the model you want")
            p.add_argument("--no-patch-strata", action="store_true",
                           help="leave Strata's serve/server.py alone (see strata_server_patch.py)")
            p.add_argument("--keep-strata-running", action="store_true",
                           help="leave a Strata the bridge started running when LM Studio unloads the model")
    a = ap.parse_args()
    {"install": install, "uninstall": uninstall, "status": status}[a.cmd](a)
    if a.cmd != "status":
        print(f"{changes} change(s)." if changes else "Nothing to change.")


if __name__ == "__main__":
    main()
