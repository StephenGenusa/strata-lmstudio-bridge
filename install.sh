#!/usr/bin/env bash
# Install (or bring up to date) the Strata engine in LM Studio and make it the GGUF engine. Safe to run again:
# it changes only what differs. Options are passed on to `lmstudio_backend.py install` (see --help), e.g.
#   ./install.sh --strata-dir /path/to/Strata
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed: see https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

uv sync --quiet                      # creates .venv (uv's own Python 3.12) the first time; then nothing to do
exec uv run --no-sync python lmstudio_backend.py install --select "$@"
