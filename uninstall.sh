#!/usr/bin/env bash
# Remove the Strata engine from LM Studio: selects llama.cpp again for GGUF if Strata was selected, deletes the
# Strata backend folder and the model links under models/strata/. Safe to run again: a second run has nothing to do.
#   ./uninstall.sh            # LM Studio back to how it was; this project folder stays
#   ./uninstall.sh --purge    # also delete this project's .venv
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

purge=0
args=()
for a in "$@"; do
  if [ "$a" = "--purge" ]; then purge=1; else args+=("$a"); fi
done

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed: see https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

uv sync --quiet
uv run --no-sync python lmstudio_backend.py uninstall "${args[@]+"${args[@]}"}"

if [ "$purge" = 1 ] && [ -d .venv ]; then
  rm -rf .venv
  echo "  removed   $(pwd)/.venv"
fi
