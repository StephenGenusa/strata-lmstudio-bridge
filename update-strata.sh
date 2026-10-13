#!/usr/bin/env bash
# Update Strata with its own update.sh, then bring the Strata engine in LM Studio up to date (./install.sh).
# Strata's update.sh runs `git pull --ff-only`, which refuses while serve/server.py has a local change, so this
# project's patch to it (strata_server_patch.py) is taken out first and put back by ./install.sh afterwards, also
# when the update fails. Safe to run again.
#   ./update-strata.sh                          # Strata in $STRATA_DIR or ../Strata
#   ./update-strata.sh --strata-dir DIR [...]   # other options go to Strata's update.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

dir_args=()
args=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--strata-dir" ] && [ $# -ge 2 ]; then dir_args=(--strata-dir "$2"); shift 2
  else args+=("$1"); shift; fi
done

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed: see https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi
uv sync --quiet
strata=$(uv run --no-sync python -c 'import sys, strata_server_patch as p; print(p.server_py(sys.argv[1] or None).parents[1])' \
  "${dir_args[1]:-}")
[ -x "$strata/update.sh" ] || { echo "$strata/update.sh not found: pass --strata-dir" >&2; exit 1; }

uv run --no-sync python strata_server_patch.py revert --strata-dir "$strata"
rc=0
(cd "$strata" && ./update.sh "${args[@]+"${args[@]}"}") || rc=$?
[ "$rc" = 0 ] || echo "Strata's update.sh failed (exit $rc): putting the patch back anyway" >&2
./install.sh --strata-dir "$strata" || rc=$?
exit "$rc"
