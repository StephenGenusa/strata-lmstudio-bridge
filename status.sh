#!/usr/bin/env bash
# Show what is installed, which GGUF engine LM Studio uses, whether Strata is running, and the bridge log's end.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
uv sync --quiet
exec uv run --no-sync python lmstudio_backend.py status "$@"
