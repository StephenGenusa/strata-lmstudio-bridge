"""strata_server_patch.py - add "created" and "owned_by" to the model Strata's /v1/models lists, in Strata's
serve/server.py.

The OpenAI schema requires both fields. Strict OpenAI clients (LM Studio's openai-compat-endpoint plugin, Bionic)
drop Strata's model list without them, so Strata's model does not show up there. The LM Studio engine does not need
it (LM Studio never asks the bridge for /v1/models); it is for every other app that lists Strata's models.

Idempotent: `apply` changes the file only when the patch is missing, `revert` only removes this script's own patch
(recognised by its marker), and a second run of either says "unchanged". When Strata's code already lists both fields
(the fix made upstream), or the code around it changed, the file is left alone.

  strata_server_patch.py apply  [--strata-dir DIR]
  strata_server_patch.py revert [--strata-dir DIR]
  strata_server_patch.py status [--strata-dir DIR]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = "(StrataBridge patch)"
ORIGINAL = re.compile(r'^(?P<i>[ \t]*)model = \{"id": svc\.model, "object": "model", "status": \{"value": "loaded"\},\n',
                      re.M)
PATCHED = re.compile(r'^(?P<i>[ \t]*)# [^\n]*' + re.escape(MARKER) + r'\n'
                     r'[ \t]*model = \{"id": svc\.model, "object": "model", "created": int\(svc\.started_at\), '
                     r'"owned_by": "strata",\n[ \t]*"status": \{"value": "loaded"\},\n', re.M)


def patched_text(i: str) -> str:
    return (f'{i}# created/owned_by are required by the OpenAI schema: strict clients (LM Studio, Bionic) drop the '
            f'list without them {MARKER}\n'
            f'{i}model = {{"id": svc.model, "object": "model", "created": int(svc.started_at), "owned_by": "strata",\n'
            f'{i}         "status": {{"value": "loaded"}},\n')


def original_text(i: str) -> str:
    return f'{i}model = {{"id": svc.model, "object": "model", "status": {{"value": "loaded"}},\n'


def server_py(strata_dir: str | None) -> Path:
    d = Path(strata_dir or os.environ.get("STRATA_DIR") or HERE.parent / "Strata").expanduser().resolve()
    return d / "serve" / "server.py"


def state(text: str) -> str:
    """'applied' (this script's patch is in), 'missing' (it can be applied), 'upstream' (Strata lists both fields
    itself) or 'unknown' (the code changed: this script does not know where the patch goes)."""
    if len(PATCHED.findall(text)) == 1:
        return "applied"
    models = text.find('"/v1/models"')
    if models >= 0 and '"owned_by"' in text[models:models + 1500]:
        return "upstream"
    if len(ORIGINAL.findall(text)) == 1 and "self.started_at" in text:
        return "missing"
    return "unknown"


def save(path: Path, text: str) -> None:
    compile(text, str(path), "exec")                       # never write a server.py that does not parse
    tmp = path.with_name(path.name + ".strata-bridge.tmp")
    tmp.write_text(text)
    os.chmod(tmp, path.stat().st_mode & 0o7777)
    os.replace(tmp, path)


def apply(path: Path) -> str:
    """Patch path if needed; returns what happened: 'patched', 'unchanged', 'upstream' or 'unknown'."""
    text = path.read_text()
    s = state(text)
    if s == "missing":
        save(path, ORIGINAL.sub(lambda m: patched_text(m["i"]), text, count=1))
        return "patched"
    return "unchanged" if s == "applied" else s


def revert(path: Path) -> str:
    """Take this script's patch out of path; returns 'reverted' or 'unchanged'."""
    if not path.is_file():
        return "unchanged"
    text = path.read_text()
    if state(text) != "applied":
        return "unchanged"
    save(path, PATCHED.sub(lambda m: original_text(m["i"]), text, count=1))
    return "reverted"


EXPLAIN = {
    "applied": "patched: /v1/models lists created and owned_by",
    "patched": "patched: /v1/models lists created and owned_by",
    "missing": "not patched: /v1/models lacks created and owned_by (./install.sh patches it)",
    "upstream": "Strata's own /v1/models lists created and owned_by: no patch needed",
    "unknown": "the /v1/models code changed: not patched (Strata's model may not show in strict OpenAI clients)",
    "unchanged": "unchanged",
    "reverted": "patch removed",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("apply", "revert", "status"))
    ap.add_argument("--strata-dir", help="the Strata folder (default $STRATA_DIR or ../Strata)")
    a = ap.parse_args()
    path = server_py(a.strata_dir)
    if not path.is_file():
        sys.exit(f"{path} not found: pass --strata-dir or set STRATA_DIR")
    what = {"apply": apply, "revert": revert, "status": lambda p: state(p.read_text())}[a.cmd](path)
    print(f"{path}: {EXPLAIN[what]}")


if __name__ == "__main__":
    main()
