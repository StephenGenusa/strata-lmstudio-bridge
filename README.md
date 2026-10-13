# Strata Bridge

Run [Strata](https://github.com/Niko1221/Strata) models inside LM Studio, and share them with your other devices
over **LM Link**.

LM Studio can only run, list and share the models its own engines run. Strata is a separate engine with its own
server, so LM Studio cannot see its models. Strata Bridge adds an engine named **Strata** to LM Studio: loading a
Strata model in LM Studio starts Strata with that model (or uses a Strata server already serving it), and unloading
it stops the server again. To LM Studio, and therefore to LM Link, a Strata model is an ordinary local model.

Developed against LM Studio 0.4.26 with the llama.cpp runtime 2.56.0 (CUDA 12) on Linux.

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Installation options](#installation-options)
- [Usage notes](#usage-notes)
- [LM Studio settings](#lm-studio-settings)
- [Strata's /v1/models patch](#stratas-v1models-patch)
- [Updating Strata](#updating-strata)
- [Uninstall](#uninstall)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [License](#license)

## Requirements

- **Linux with an NVIDIA GPU.**
- **LM Studio** with its **CUDA 12 llama.cpp runtime**. `~/.lmstudio/bin/lms runtime ls` must list a
  `llama.cpp-linux-x86_64-nvidia-cuda12-avx2@…` runtime; install one from LM Studio's runtime settings or with
  `~/.lmstudio/bin/lms runtime get 'llama.cpp:cuda12' -y`. The bridge borrows this runtime's libraries and uses its
  `llama-server` for every non-Strata model.
- **Strata**, installed with its own setup and at least one model, so that its folder holds a `strata-<model>.json`
  run config and a `run-<model>.sh` script per model.
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)**, which provides the Python 3.12 the bridge runs
  with. The bridge uses only the Python standard library.

## Quick start

1. **Clone next to Strata.** The installer looks for Strata in `../Strata` by default.

   ```bash
   cd /path/to/parent-of-Strata
   git clone https://github.com/StephenGenusa/strata-lmstudio-bridge
   cd strata-lmstudio-bridge
   ./install.sh                     # or: ./install.sh --strata-dir /path/to/Strata
   ```

   The installer creates the Strata engine, adds the Strata models to LM Studio's model list and selects Strata
   as the GGUF engine. Any `WARN` line at the end names an LM Studio setting to change. Re-running it is safe; it
   reports `Nothing to change.` when everything is in place.

2. **Raise LM Studio's memory guardrail.** LM Studio estimates memory from file size and refuses large Strata
   models with "insufficient system resources", although Strata keeps only part of a model on the GPU. Set
   **Model Loading Guardrails → Custom → Memory Limit** to at least the size of your largest Strata model
   (`./status.sh` prints it), or hold **Alt** and click **Load Anyway** for each load.

3. **Load a Strata model in LM Studio.** Strata starts with that model; you do not start it yourself. Chat in
   LM Studio or use its server at `http://localhost:1234/v1`. Tool calls are supported, and models whose Strata run
   config enables vision accept images.

4. **Share over LM Link.** On the machine running Strata, enable LM Link's **Allow loading models on this
   machine**. Your other LM Link devices can then use the Strata models.

`./status.sh` shows the state of everything; `./uninstall.sh` reverts all changes.

## How it works

LM Studio runs every GGUF model in a separate engine program: it starts the engine's `llama-server` on a random
local port and talks to it over HTTP. The protocol is small:

1. LM Studio starts the program with `--model <file.gguf> --host 127.0.0.1 --port <random> --api-key <random>`,
   plus context, GPU and batch settings.
2. It polls `GET /health` every 0.25 s until it receives `200 {"status":"ok"}`. A `503` means "still loading", and
   LM Studio keeps waiting.
3. It requests `GET /props` once (context size, slots, chat template).
4. It sends every chat as a streamed `POST /v1/chat/completions` with OpenAI-style messages.
5. It stops the program with SIGTERM on unload. If the program exits on its own, LM Studio drops the model.

Whether LM Studio accepts images for a model is decided before the engine starts, from an `mmproj-*.gguf` vision
projector in the model's folder.

Strata's server already answers these requests. The Strata engine is a copy of LM Studio's llama.cpp engine with
`llama-server` replaced by `strata-bridge`:

```
LM Studio ──(engine protocol)──> strata-bridge ──> Strata server (127.0.0.1:8080)   for a Strata model
                                       └─────────> llama.cpp llama-server            for any other GGUF model
```

- **Strata models:** the bridge makes Strata serve the requested model, verifies LM Studio's API key, forwards the
  requests, and reports the loaded file's path in `/props`.
- **Other GGUF models:** LM Studio uses one engine for all GGUF files, so the bridge starts LM Studio's llama.cpp
  `llama-server` with the same arguments. These models behave as before. The bridge runs its own hard-linked copy,
  `llama-server-fallback`, which survives LM Studio deleting that runtime version.

### Starting, swapping and stopping Strata

A Strata server runs one model at a time, on the port from its run config (8080 by default).

| In LM Studio you… | The bridge… |
|---|---|
| load a Strata model and Strata is not running | starts Strata with the command from Strata's `run-<model>.sh`, without `--open` |
| load a model that Strata already serves | uses the running server, whoever started it |
| load a Strata model while Strata serves another | stops that server and starts Strata with the new model; LM Studio then drops the previous model |
| unload a Strata model | stops Strata if the bridge started it; a server you started yourself keeps running |

A server started by the bridge logs to `run/strata-<model>.log` in the engine folder, in addition to Strata's own
log. A lock in `run/` serializes concurrent loads.

To manage Strata yourself, install with `--no-manage`: loads then use the running server, wait while it starts,
and fail immediately if it serves a different model.

## Installation options

`./install.sh` runs `uv sync` and then:

1. creates the engine at `~/.lmstudio/extensions/backends/strata-linux-x86_64-nvidia-cuda12-0.1.0/` with its
   manifest, the bridge, the bridge's configuration, and hard links to the llama.cpp runtime's libraries and
   `llama-server` (no extra disk space);
2. links each model named in a `strata-*.json` into `~/.lmstudio/models/strata/<model name>/`, including the vision
   projector as `mmproj-….gguf` when the run config enables `--vision`; Strata's files are linked, never copied;
3. applies the [/v1/models patch](#stratas-v1models-patch) to Strata's `serve/server.py`;
4. selects Strata as LM Studio's GGUF engine (`lms runtime select`).

It is idempotent: it changes only what differs and reports each change. Run it again after Strata's setup adds or
changes a model, after moving the Strata folder, or after an LM Studio runtime update.

| Option | Meaning |
|---|---|
| `--strata-dir DIR` | Strata folder (default: `$STRATA_DIR`, else `../Strata`) |
| `--config FILE` | use only this run config (repeatable; default: every `strata-*.json`) |
| `--no-manage` | never start, stop or swap Strata |
| `--keep-strata-running` | leave a bridge-started Strata running when LM Studio unloads the model |
| `--wait-for-strata SECONDS` | how long a load waits for Strata to become ready (default: 600) |
| `--no-patch-strata` | leave Strata's `serve/server.py` unchanged |
| `--fallback NAME` | llama.cpp runtime for other models (default: the one selected in LM Studio, else the newest CUDA 12 runtime) |
| `--lmstudio-home DIR` | LM Studio folder (default: `$LMS_LMSTUDIO_HOME`, else `~/.lmstudio`) |

`./install.sh --help` lists all options.

## Usage notes

- **Model identity is enforced.** Strata answers any model name with the model it is running, so the bridge checks
  which model Strata serves. A chat for a model Strata no longer serves is refused with
  `Strata is serving '…', not '…'`, and that model's engine exits so LM Studio drops it.
- **GPU sharing.** Strata sizes its expert cache to the GPU memory free when it starts. Load other models
  *before* a Strata model; loading one afterwards fails with `CUDA error: out of memory`. For full Strata
  performance, unload other models first.
- **One Strata for all LM Link devices.** Loading a different Strata model from any device or API client switches
  the shared server, drops the previous model, and fails chats in progress on it.
- **Retry before the first token.** If Strata's reply fails before its first token, or Strata returns `503` while
  its engine restarts, the bridge waits until Strata is ready (up to `--wait-for-strata`) and resends the request
  once. Once a token has been sent, errors are passed through unchanged. Retries are logged as `retry:`.
- **Load settings do not apply.** Context length, GPU offload and parallel slots from LM Studio's load dialog are
  ignored; Strata uses its run config. Per-chat settings such as temperature are passed through.
- **Other API formats work.** LM Studio translates its Anthropic-style `/v1/messages` and OpenAI `/v1/responses`
  endpoints into chats, so they work without bridge support.
- **Starting Strata manually** with its run script is still possible, for its web interface or API. LM Studio uses
  that server when it loads the same model and leaves it running on unload.
- **`lms unload --all` affects LM Link peers.** It unloads models on every device in the link; unload by name
  instead.

### Runtime updates

The engine runs non-Strata models from its own hard-linked copy of one llama.cpp runtime (`./status.sh` names it),
so LM Studio's automatic updates and clean-ups are safe:

- if LM Studio deletes that runtime, other models keep running on the copy;
- if a newer runtime is installed, `./status.sh` and `./install.sh` report it; switch with
  `./install.sh --fallback <runtime folder>`, or run `./install.sh` once the old folder is gone;
- if LM Studio selects the new runtime itself, Strata is no longer the GGUF engine; `./install.sh` selects it again.

## LM Studio settings

The bridge never edits LM Studio's settings, which LM Studio rewrites while running. `./install.sh` warns about any
setting below that needs attention; `./status.sh` shows them all.

| Setting | Stored as | Required | Notes |
|---|---|---|---|
| **Model Loading Guardrails** | `modelLoadingGuardrails` in `~/.lmstudio/settings.json` | Custom, limit ≥ largest Strata model | The default guardrail refuses large Strata models |
| Engine protocol runtimes | `useLlamaCppEngineProtocolRuntime3` in `settings.json` | on (default) | When off, LM Studio runs llama.cpp in-process and never starts the bridge. If `./status.sh` reports it off, set it to `true` while LM Studio is closed |
| GGUF runtime selection | `~/.lmstudio/.internal/backend-preferences-v1.json` | Strata | Set by `./install.sh`; choosing another runtime by hand disables the bridge |
| LM Link: **Allow loading models on this machine** | `allowLoadingModelsOnThisMachine` in `.internal/lm-link-config.json` | on, for LM Link | Lets other devices use the Strata models |
| Just-in-Time loading and auto-unload | `justInTimeModelLoading`, `developer.jitModelTTL` | any | A JIT-loaded model is unloaded after its TTL, stopping a bridge-started Strata |
| Auto-update / auto-delete runtime packs | `developer.autoUpdateExtensionPacks`, `developer.autoDeleteExtensionPacks` | any | Safe: the engine keeps its own runtime copy |

## Strata's /v1/models patch

The OpenAI schema requires `created` and `owned_by` on every entry of `/v1/models`. Strata omits them, and strict
OpenAI clients, such as LM Studio's openai-compat-endpoint plugin, then discard Strata's model list. `./install.sh`
adds both fields with `strata_server_patch.py`:

```python
model = {"id": svc.model, "object": "model", "created": int(svc.started_at), "owned_by": "strata",
         "status": {"value": "loaded"},
```

The LM Studio engine does not need this (LM Studio never queries the engine's `/v1/models`); it helps other clients
that list Strata's models. A running Strata picks it up at its next start.

The patch writes only when needed, validates the result as Python before saving, and preserves file permissions.
A `(StrataBridge patch)` marker identifies the change so that `revert` removes exactly it. If Strata already
provides both fields, or the surrounding code has changed, the file is left untouched.

```bash
uv run python strata_server_patch.py status    # or apply / revert; --strata-dir DIR
```

Use `./install.sh --no-patch-strata` to skip it.

## Updating Strata

Strata's `./update.sh` runs `git pull --ff-only`, which refuses to run while `serve/server.py` is modified. Use:

```bash
./update-strata.sh                    # Strata in ../Strata or $STRATA_DIR
./update-strata.sh --strata-dir DIR   # remaining options are passed to Strata's update.sh
```

It reverts the patch, runs Strata's `./update.sh`, then runs `./install.sh` to reapply the patch and pick up changed
run configs. The patch is reapplied even if the update fails, and the exit code is the update's. If Strata's
`./update.sh` already stopped at `git pull`, run `uv run python strata_server_patch.py revert` in this project's
folder, then `./update-strata.sh`.

## Uninstall

```bash
./uninstall.sh            # restore LM Studio; this folder and its .venv remain
./uninstall.sh --purge    # also delete .venv
```

This reselects the llama.cpp runtime for GGUF models, stops a bridge-started Strata, deletes the engine folder,
removes the model links under `~/.lmstudio/models/strata/` (Strata's model files are never touched) and reverts the
`server.py` patch. It is idempotent.

The installed engine runs this folder's `.venv/bin/python`. Before moving or deleting this folder, run
`./uninstall.sh`, or run `./install.sh` again from the new location.

## Limitations

- **Unofficial.** The bridge relies on LM Studio's engine protocol and manifest format, which may change. LM
  Studio requires the manifest's `"engine"` field to be `llama.cpp` and `"runtime_kind"` to be `llama-server`.
  Check that your LM Studio licence permits modifying its files.
- **Not yet verified:** tool calls and images from a remote LM Link device; a real LM Studio runtime update (tested
  only against a simulated LM Studio folder); `./update-strata.sh` against a real Strata update (tested only
  against a simulated Strata).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Load refused with "insufficient system resources" | LM Studio's guardrail: use **Load Anyway** or raise the limit |
| Load fails with `exited before becoming healthy` | See `strata-bridge.log` and LM Studio's developer log: Strata's start command failed, Strata was not ready within `--wait-for-strata` (see `run/strata-<model>.log`), the port is taken, or with `--no-manage` Strata serves another model |
| A loaded Strata model disappears | Another Strata model was loaded, or Strata was restarted with a different model |
| Chat fails with `Strata not reachable` | Strata stopped or crashed while loaded; load the model again |
| First request fails with `verify: instantiate: out of memory` in Strata's log | Strata restarts its engine; the bridge resends the request once it is ready (logged as `retry:`). A second failure is returned |
| `… does not support image inputs` | The vision projector is not linked; run `./install.sh` and reload the model |
| `llama-server … is missing or is not LM Studio's program` | The llama.cpp runtime is damaged; reinstall it with `lms runtime remove <runtime>@<version> -y` and `lms runtime get 'llama.cpp:cuda12@<version>' -y`, then run `./install.sh` |
| `… exists and is not a link: not touching it` | Move your own file out of `~/.lmstudio/models/strata/<model>/` and run `./install.sh` |
| Strata's `./update.sh` fails at `git pull` citing `serve/server.py` | Run `uv run python strata_server_patch.py revert`, then `./update-strata.sh` |
| Strata missing from LM Studio's engine list | Run `./install.sh`, then check `lms runtime ls` |

The bridge logs each load, each start, swap and stop of Strata with its reason, and one line per chat, to
`strata-bridge.log` in the engine folder.

## Development

### Tests

```bash
uv run python -m unittest discover -s tests -v
```

The 35 tests need no LM Studio, GPU or model. They use a simulated LM Studio folder, a stand-in `lms`, placeholder
GGUF files, and a simulated Strata whose `serve/server.py` and `run-*.sh` the bridge starts, swaps and stops. They
cover idempotent install and uninstall, runtime copies and updates, the settings checks, the bridge's protocol
handling (authentication, health, props, streaming, tool calls, retries), vision projector linking, starting,
swapping and stopping Strata, `--no-manage`, port conflicts, the protocol recorder's safeguards, and the
`server.py` patch including `./update-strata.sh`.

### Recording the engine protocol

After an LM Studio update, record what LM Studio sends its engine and compare it with [How it works](#how-it-works):

```bash
uv run python tools/capture_engine_protocol.py install     # wraps the llama.cpp runtime's llama-server
# load a non-Strata model in LM Studio, send a chat, unload it by name
uv run python tools/capture_engine_protocol.py uninstall   # restores the original llama-server
ls captures/                                               # one log per engine start, API keys redacted
```

The recorder passes traffic through unchanged. It only wraps the genuine `llama-server` binary and never wraps
twice, and `uninstall` only restores a genuine binary.

### Files

| File | Purpose |
|---|---|
| `install.sh`, `uninstall.sh`, `status.sh` | Entry points: `uv sync`, then `lmstudio_backend.py` |
| `update-strata.sh` | Updates Strata with the patch temporarily reverted, then runs `install.sh` |
| `lmstudio_backend.py` | Installs, removes and checks the Strata engine |
| `bridge/strata-bridge.py` | The engine program LM Studio starts |
| `strata_server_patch.py` | The `/v1/models` patch (apply, revert, status) |
| `tools/` | The engine protocol recorder |
| `tests/test_strata_bridge.py` | Test suite |
| `pyproject.toml`, `.python-version`, `uv.lock` | uv project: Python 3.12, no dependencies |

## License

[MIT](LICENSE)
