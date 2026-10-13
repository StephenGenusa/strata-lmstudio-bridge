"""tools/capture_engine_protocol.py - record what LM Studio sends its engine, to re-check the protocol the bridge
answers after an LM Studio update.

  capture_engine_protocol.py install     # wrap a llama.cpp backend's llama-server in the recording shim
  (load a llama.cpp model in LM Studio, chat, unload it; the record lands in captures/)
  capture_engine_protocol.py uninstall   # put the real llama-server back
  capture_engine_protocol.py status

Idempotent and guarded: `install` wraps only LM Studio's real program (an ELF binary) and does nothing when the shim
is already in place; `uninstall` moves back only a real program and does nothing when there is no shim. If the real
program is lost anyway, reinstall that runtime: lms runtime remove <name>@<version> -y; lms runtime get ... -y.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import lmstudio_backend as lb  # noqa: E402

SHIM = HERE / "engine-capture-shim.py"
CAPTURES = ROOT / "captures"


def is_elf(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            return f.read(4) == b"\x7fELF"
    except OSError:
        return False


def target(a) -> Path:
    home = lb.lms_home(a.lmstudio_home)
    if a.backend:
        return Path(a.backend) if os.sep in a.backend else lb.backends(home) / a.backend
    try:                                         # the backend the Strata bridge hands other models to
        return Path(json.loads((lb.dest_dir(home) / "strata-bridge.json").read_text())["fallback_backend"])
    except (OSError, ValueError, KeyError):
        pass
    sel = lb.selected_gguf(home)
    if sel:
        return lb.backends(home) / sel
    found = sorted(lb.backends(home).glob("llama.cpp-linux-x86_64-nvidia-cuda12-avx2-*"), key=lb.version_key)
    if not found:
        sys.exit("no llama.cpp backend found: pass --backend")
    return found[-1]


def state(b: Path) -> str:
    srv, real = b / "llama-server", b / "llama-server.real"
    if is_elf(srv) and not real.exists():
        return "original"
    if is_elf(real) and srv.is_file() and not is_elf(srv):
        return "wrapped"
    return "broken"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("install", "uninstall", "status"))
    ap.add_argument("--lmstudio-home")
    ap.add_argument("--backend", help="the llama.cpp backend folder (default: the one the Strata bridge falls "
                    "back to, else the selected one)")
    ap.add_argument("--python", default=str(ROOT / ".venv" / "bin" / "python"))
    a = ap.parse_args()
    b = target(a)
    s = state(b)
    srv, real = b / "llama-server", b / "llama-server.real"
    print(f"backend {b}: {s}")
    if s == "broken":
        sys.exit("llama-server is neither LM Studio's program nor the shim over it: reinstall this runtime "
                 f"(lms runtime remove {lb.as_alias(b.name)} -y; lms runtime get ... -y)")
    if a.cmd == "install":
        if s == "wrapped":
            print("Nothing to change.")
            return
        shim = f"#!{a.python} -I\n" + SHIM.read_text().split("\n", 1)[1].replace("@CAPTURE_DIR@", str(CAPTURES))
        srv.rename(real)
        srv.write_text(shim)
        srv.chmod(0o755)
        print(f"  wrapped   {srv} (the real program is {real}); records go to {CAPTURES}")
    elif a.cmd == "uninstall":
        if s == "original":
            print("Nothing to change.")
            return
        real.replace(srv)
        print(f"  restored  {srv}")
    if CAPTURES.is_dir():
        logs = sorted(CAPTURES.glob("session-*.log"))
        print(f"records {len(logs)} in {CAPTURES}" + (f", newest {logs[-1].name}" if logs else ""))


if __name__ == "__main__":
    main()
