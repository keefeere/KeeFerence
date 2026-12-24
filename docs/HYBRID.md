# The hybrid: one engine that switches models under the hood

This is the direction of KeeFerence. The product is an **engine**, not a router: one process, one `/v1`, which
keeps the list of installed models and loads/unloads a model for a request itself, like M-Strata or PolyStrata,
but on the core that was the fastest in our lab (Xolotl).

## Why the first version was not it

`keeference/dispatcher.py` is an **external supervisor** (the idea of M-Strata's `dispatcher/`, 290 lines): it keeps
one resident engine process and switches whole engines by stopping and starting them. That is a router. It does
not make Xolotl multi-model, and it adds a proxy hop and a second process manager. What remains useful from it is
the registry, the model list, the launch invariants and the tests: tooling, not the product.
See [ARCHITECTURE.md](ARCHITECTURE.md).

## What the engines really had (checked 14.11.2026)

| What | Xolotl | PolyStrata | M-Strata |
| --- | --- | --- | --- |
| `serve/server.py` | 11 346 lines | 7 900 lines | 8 717 lines |
| `serve/models.py`, a registry of installed models (from `strata-*.json`, aliases, quant, status/problem) | **absent** | **present, 222 lines** | absent |
| `serve/model_gate.py`, serialising a model switch/unload | **absent** | **present, 115 lines** | absent |
| `serve/test_models.py`, tests for all that | absent | 673 lines | absent |
| `switch_on_request`, a config key | **0 files** (a dead key in configs) | **3 files** (`runconfig.py`, `server.py`, `test_models.py`) | 0 files |
| `strata_control/acquisition.py` | 84 lines | no such file | 84 lines, **byte-identical to Xolotl** |
| `strata_control/discovery.py` | 415 lines | no such file | 415 lines, identical to Xolotl |
| `serve/*.py` shared between Xolotl and PolyStrata | 68 files, **only 33 identical** | | |

A direct quote from PolyStrata's `serve/runconfig.py` about `switch_on_request`: "List every installed model in
`/v1/models` and load the one a request names". The mechanism in `server.py`: a request naming another installed
model loads it first, with checks of tokenizers/chat template and an idle unload.

### Why it "was not turned on" in Xolotl

The evidence-based answer: **there was nothing to turn on**. Xolotl lacked both files that read this key
(`serve/models.py`, `serve/model_gate.py`), and the key was not mentioned in `serve/` at all:
`grep -rIl switch_on_request --include=*.py` over Xolotl, M-Strata and Strata gave 0 matches. The key got into
Xolotl configs from a config template (the same format as PolyStrata's) and was inert. Not "a disabled option" but
**feature #38, which that fork did not have**.

### Where the "selector and downloader" live upstream

M-Strata (upstream `shift-f10/m-strata`, main `71db351`):

| Component | Where | Licence there |
| --- | --- | --- |
| Models / Download models / Monitor screens | `secure_frontend/web/{app.js,index.html}` | AGPL-3.0 |
| downloader: HF source, DAU/SMA-200, free space, queue | `secure_frontend/src/{download_manager.cpp,hf_source.cpp,frontend_config.cpp}` (516 .cpp/.hpp files) | AGPL-3.0 |
| engine supervisor and resident state | `secure_frontend/src/`, `tests/engine_supervisor_test.cpp` | AGPL-3.0 |
| registry of installations and folders | `strata_control/{discovery.py,folders.py,gguf_preflight.py}` | the same bytes as in Xolotl (MIT base) |
| "serve never downloads" | `strata_control/acquisition.py`, `apps/host/server/acquisition.mjs` | MIT base |

`acquisition.py` is not a downloader but an invariant: `forbidden()` / `require()` / `AcquisitionRefused`,
`STRATA_NO_ACQUIRE=1`. Models that _the user chose_ to download are "a different, explicit action with its own
progress and consent", past `require()`. That is the right profile for the hybrid: serve does not reach for the
network by itself, and a download is a separate explicit action with its own progress.

### Decisions

- The source of truth about models is the **hybrid's library**: the GGUFs on disk (header → architecture, quant,
  context; `gguf_preflight.py` is already in the base), a status (`ready` / `needs-prep` / `broken` + a reason),
  aliases, and **the link from a file to a working launch config**.
- The download queue belongs to the hybrid too, behaving like M-Strata's: browsing an HF repo, DAU + SMA-200 before
  a transfer, a free-space check before and a last-file check after, an explicit choice of the destination folder.
- Xolotl's own UI is kept. The tabs Generation / Memory & GPU / Speed / Templates / Calibration / Files / Defaults
  write the **same declared keys** of `serve/runconfig.py` (`temperature`, `top_p`, `top_k`, MTP, DAMS,
  `longest-answer`, speculative tokens, `idle_unload_s`, `switch_on_request`), so the page is not decorative.
- **The download engine is an external `hfdownloader`** or the built-in fetcher, not a port of M-Strata's C++
  frontend. The transitive `#include` closure of that frontend was measured: `hf_source.cpp` 22 files / 2 904
  lines, `download_manager.cpp` 97 files / 22 963 lines, `engine_supervisor.cpp` 91 files / 18 425 lines.
  None of that C++ code is in this repository.
- The Models / Downloads / Settings **web UI** (`serve/web/models-ui.js` and the matching parts of `app.css` and
  `index.html`) is adapted from M-Strata's web frontend; the backend behind it (`serve/strata_ui.py`) is our own.
  See [`NOTICE.md`](../NOTICE.md) for what that means for licensing.

What `hfdownloader` provides:

| Capability | Flag / command | Why the hybrid needs it |
| --- | --- | --- |
| a plan without a transfer | `download --dry-run --plan-format json` | show the size and the file list before downloading |
| machine-readable progress | `--json` (progress / plan / results) | a progress bar and logs in the UI without parsing text |
| real files, not HF symlinks | `--local-dir <dir>` | the model in our folder, directly available to the engine |
| no duplicated space | `--link-mode auto\|hardlink\|copy` | what is already in the HF cache does not cost disk twice |
| variant filters | `-F <filter>` / `--exact` | pull one quant, not the whole repo |
| a per-repo manifest | `hfd.yaml` (written after a download) | the source of "N models · M on this PC" |
| an overview of what is downloaded | `list`, `list --scan`, `info`, `analyze` | an inventory of other downloads without a new transfer |
| mirror/endpoint | `--endpoint`, `--proxy-*` | when HF is slow |
| politeness | `--max-active 3`, multipart ≥ 32 MiB, retry backoff | do not flood the network/disk |

## Architecture of the hybrid

```
KeeFerence
├── engine/xolotl/      # the base: Xolotl (MIT), upstream = Indras-Mirror/Xolotl, with our changes on top
│   └── serve/          # + models.py, model_gate.py (the #38 port from PolyStrata), hybrid.py, strata_ui.py, hooks in server.py
├── keeference/         # the dispatcher front and console; not the product
├── configs/            # launch configs (host-owned, not in git)
├── deploy/             # launcher, systemd unit, engine build scripts, patches
└── docs/
```

The behaviour of one process:

1. Start: read the registry (`strata-*.json` / `keefer-*.json` in `configs/`) → a full `/v1/models` with
   aliases, quant, context and status (`ready` / `needs-prep` / `broken`); no model is in VRAM yet.
2. A request with `model=<another installed model>`: the gate serialises → unload the resident model → load →
   answer. A cold start within one generation, as in PolyStrata.
3. `switch_on_request=false` → one model; `idle_unload_s` → unload on a timeout.
4. Fallback backends (llama.cpp for GGUFs that Xolotl does not take) are a separate runtime in the same registry,
   not an external router.

## Phases

**A. Porting the mechanism (CPU, no risk).** A port of `models.py` + `model_gate.py` + the `server.py` hooks from
PolyStrata into the Xolotl core. The forks diverged (33/68 shared files identical), so a function is ported, not
a diff, together with adapted tests. Done.

**B. The list and statuses.** `/v1/models` from the registry `configs/keefer-*.json`; the status `needs-prep`
instead of unreliable guessing. Done.

**C. A GPU window.** The first run of the hybrid on a **small** config: cold start, `/v1/models`, switching
between two models, and that neighbouring services are not touched. Done on 15.11.2026.

**D. Measurements that make the name honest.** The same GGUF/pack/tokenizer, the same MTP on/off and layer split,
warm and cold separately (the cache difference has exceeded the difference between engines), ≥3 story/code pairs;
logs in `bench/`. Not done.

## Starting without models

`deploy/run-keeference.sh` starts the API/UI with a separate local profile
`configs/keeference-server.json` in `--lazy` mode. The profile is created only if
it does not exist yet; it is not a model by itself. Downloads, the inventory and card
management are available even without a single GGUF or while a model is still downloading. `/v1/models`
does not advertise a fictitious model, and a request without a chosen working model gets an error.
On a switch to a real model its own tokenizer/config are used.

KeeFerence Downloads use `~/KeeFerence-data/models` by default.
Old cards imported from Xolotl/PolyStrata may point to external weights,
packs and a vision mmproj: those are references, not own copies; cleaning those folders breaks them.
A card shows missing files and the vision sidecar. The search for a new vision mmproj does not
pick up other engines' data. Turning Pictures off lets a text model start
without an mmproj, but no files or user configs are changed automatically.
The presence of files and of a GGUF header is not a full integrity check of a download.

In Downloads, for pinned catalogue models there is a choice of `hfdownloader` or the built-in
downloader (`tools/keeference_fetch.py`): the latter checks SHA-256,
resumes `.keeference.part` and does not overwrite existing different files. A custom URL currently
needs hfdownloader. For supported Qwen3.8 models Vision and MTP can be chosen together with the
model or added to an already installed card in the KeeFerence folder. Vision is downloaded
from the repo/revision given in the catalogue and checked by hash. MTP uses the vendored
`mtp_fetch.py` (pinned tensor ranges and hashes) followed by `mtp_pack.py` and `mtp_rt.py`;
that is about 5.2 GB of download plus space for intermediate and runtime files. A card change
takes effect at the model's next start.

### Inkling 2 Mini

This was the first integration through llama.cpp (kept as a fallback). The native maya-ik2, XQ and SQ-15 cards,
the comparison and the conclusions are in [`INKLING-2-MINI.md`](INKLING-2-MINI.md).

Downloads has **Inkling-2-Mini UD-Q8_K_XL** (22.9 GB): for the built-in
downloader the file version and SHA-256 are pinned. Custom link accepts
a file link `https://huggingface.co/…/blob/main/…gguf`, the URI
`hf://unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q8_K_XL.gguf` or the whole
Hugging Face line `hf download hf://…`. That is only an input format: KeeFerence
does not execute the pasted command, it hands the file to its downloader.

That file is a build for Unsloth, **for download only**. The working card
**Inkling 2 Mini (UD-Q8_K_XL)** uses a separate GGUF
`inkling2_loop` from **Mainline_Support**. In `deploy/inkling2-dual-gpu.sh`
the `prepare` command installs that file and llama.cpp `b12651` CUDA 13.5
(`f5e6915c2`), checking SHA-256. `register CONFIGS_DIR` adds the card
without overwriting configs. `smoke` is a separate check that needs free GPUs.

The card works through the same ModelGate and `/v1/chat/completions` (text and
inline PNG/JPEG/WebP in `image_url` as a data URL). `prepare` also downloads and
verifies `mmproj-Inkling-2-Mini-Q8_0.gguf`; `register` adds it to the config. KeeFerence starts a child
llama-server on a protected loopback and unloads it on a switch. Memory & GPU offers
a context of 4–256K and KV (Auto, F16, Q8_0). At 256K
Auto sets Q8_0 with Flash Attention, batch/ubatch 16 and an unchanged
`--split-mode layer --tensor-split 40,60`. After a memory change the card
reloads; on failure the old profile is restored.
256K was confirmed as an allocated context, and a live request with 4532 input
tokens returned `PONG`. A run with 256K input tokens was not performed.
If a full layer offload and weight buffers on **both**
GPUs are not confirmed at start, the launch is rejected; on a switch the previous model is restored.
Anthropic Messages and Responses are not wired for Inkling.

Verified on a two-GPU host: Gyro-M → Inkling → Gyro-M and `PONG` on the main API,
with and without SSE. A separate request with a PNG through the same API correctly
named the colour red; health reported `images: true`. Weight buffers: **12 043 MiB on the RTX 3090** and
**8 870 MiB on the RTX 5070 Ti**. The proportion sets layers, not bytes: `60,40` in an earlier test
left only 883 MiB of weights on the 5070 Ti. The `tensor` mode is not used
([PR #32751](https://github.com/ggml-org/llama.cpp/pull/32751)).

## Delivery to a remote host

`deploy/sync-remote.sh HOST [PATH]` copies the current files known to Git (including
uncommitted changes, but not untracked files). `--check` compares code, not `configs/`.
Every file in `configs/` on the remote host belongs to the runtime: the script copies only missing
initial files there and never overwrites existing ones. It deletes nothing remotely.
A sync does not restart the service; Python changes apply after a separate
safe restart, which clears the live RAM cache of the model.

## Python environment

`deploy/run-keeference.sh` uses its own `.venv` in the checkout with Python 3.14,
not another project's venv, which can lose access to its packages after a system Python upgrade:

```bash
cd ~/KeeFerence
uv python install 3.14
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r engine/xolotl/requirements.txt
```

CUDA runtime libraries from a pip toolkit (`…/site-packages/nvidia/cu13`) are passed with
`KEEFERENCE_CUDA_DIR`; see `deploy/keeference.env.example` for every setting.

## Live calibration in the web UI (15.11.2026)

`POST /v1/strata/models/calibrate` returns 202 and starts
`serve/live_calibration.py` as a background job. Progress and the result are in the model card,
cancellation is `/calibrate/cancel`, the Markdown report is `/calibrate/report`.

The current scope: **qwen4exp / Qwen3.8 / Swift**, PCIe share and, if MTP is on, draft confidence.
This is not M-Strata's full tuner: workers/cache/context sweeps, a tool workload, resume,
a memory probe, restoring foreign results and automatic recalibration are not implemented.
Unsupported options are rejected explicitly instead of imitating success.

Measurements use the already loaded engine, its `strata_tune` and `decode_ms`;
the model lease and the inference FIFO are held until the end. Chat waits, there is no second engine.
Quick/thorough alternate the candidates and then run three paired confirmations.
New flags are saved **for the next start** only if the gain exceeds 3%,
the baseline noise does not exceed 10% and the greedy token trace of a control prompt did not change.
That is a limited output check, not a proof of the model's general accuracy.
A cancellation/error keeps the previous result; intermediate estimates are not applied.

On an RTX 3090 host Quick/Swift really completed 22 probes in 25 s: baseline 131.3 tok/s on
a synthetic prompt, settings left unchanged. That is not a model comparison or an
estimate of ordinary chat speed. Cancellation and a following chat were also verified through the API.
