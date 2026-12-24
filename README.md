<p align="center"><img src="engine/xolotl/serve/web/icon-512.png" alt="KeeFerence" width="128"></p>

<h1 align="center">KeeFerence</h1>

Yet another Strata clone. One local inference server with one OpenAI-compatible `/v1`, which keeps a list of the
models installed on the machine and loads the one a request names, unloading the previous one.

It is a **compilation**, not original research: the engine is a vendored [Xolotl](https://github.com/Indras-Mirror/Xolotl)
with a multi-model switch ported from [PolyStrata](https://github.com/VecSzn/PolyStrata), a Models / Downloads UI
adapted from [M-Strata](https://github.com/shift-f10/m-strata), ports from [Basalt](https://github.com/jesdga95/basalt),
a loop guard after [Project Maya](https://github.com/mw00/project-maya), and cards that launch
[maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini), [Strata](https://github.com/Niko1221/Strata)
and [llama.cpp](https://github.com/ggml-org/llama.cpp) as external runtimes. [vLLM](https://github.com/vllm-project/vllm), [jitllm](https://jitllm.org), [Speedy](https://github.com/DevDock-AI/Speedy)
and [QEngine](https://github.com/bpx03/QEngine) were the comparison points. Who wrote what is in [`NOTICE.md`](NOTICE.md).

This is a personal lab project for one PC with consumer GPUs. It is published as is, with no support promise.

## Screenshots

The monitor while two conversations share the GPU (one is generating, the other is reading its prompt):

![Monitor under load](docs/screenshots/monitor-live.png)

| Models: cards and their settings | Downloads: pinned catalogue |
| --- | --- |
| ![Models tab](docs/screenshots/models.png) | ![Downloads tab](docs/screenshots/downloads.png) |

<details><summary>The monitor at idle</summary>

![Monitor at idle](docs/screenshots/monitor-idle.png)

</details>

## What is in here

| Path | What |
| --- | --- |
| `engine/xolotl/` | the engine and its server: upstream Xolotl plus the model registry, the switch gate, the Models/Downloads/Settings UI, live calibration, Inkling runtimes and a monitor |
| `keeference/` | the first version: a thin dispatcher that switches whole engine processes behind one port. Kept as a console and fallback; see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| `deploy/` | the launcher, a systemd user unit, engine build scripts, patches for maya-inkling-mini |
| `bench/` | an answer-quality suite (`bench/quality/`) and an A/B recipe |
| `AGENTS.md` | rules for contributors and coding agents: what must never be committed to this public repository |
| `docs/` | [`HYBRID.md`](docs/HYBRID.md) (the design), [`INKLING-2-MINI.md`](docs/INKLING-2-MINI.md) and [`NATIVE-INKLING.md`](docs/NATIVE-INKLING.md) (Inkling 2 Mini on four engines, with measurements), [`QWEN4.md`](docs/QWEN4.md), [`BASALT-PORTS-041.md`](docs/BASALT-PORTS-041.md) |

## Run the tests

No GPU and no network needed. The server tests are skipped without `jinja2` and `regex`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r engine/xolotl/requirements.txt
.venv/bin/python -m unittest discover -s tests
```

## Run the server

Build an engine binary first (`engine/xolotl/README.md`, or `deploy/build-native-xolotl.sh` for the Inkling target),
then:

```bash
mkdir -p ~/.config/keeference && umask 077 && openssl rand -hex 24 > ~/.config/keeference/front-token.txt
cp deploy/keeference.env.example ~/.config/keeference/env    # edit: engine binary, allowed hosts, CUDA directory
set -a; . ~/.config/keeference/env; set +a
./deploy/run-keeference.sh
```

It listens on `127.0.0.1:9945` and starts with no model loaded; open the page, download or register a model on the
Models tab, and requests can name it. `deploy/keeference.service` is the same thing as a systemd user unit.
Model cards (`configs/keefer-*.json`) hold paths of your machine and are not part of the repository.

The API key is the only guard. Do not expose the port beyond a LAN you trust.

## The dispatcher front

```bash
python3 -m keeference.cli validate --families configs/families.example.json
python3 -m keeference.dispatcher --families configs/families.example.json
python3 -m keeference.cli status
```

A registry maps a family to an engine command line, an internal port and aliases; the `model` of a request picks
the family, and the front stops the active engine and starts the needed one. Backends must listen on loopback:
`validate` refuses a config that binds `0.0.0.0` and asks for a derived copy (`python3 -m keeference.derive`).

## Honest limits

- Measurements in `docs/` come from one host (RTX 3090 + RTX 5070 Ti) and single prompts; they are lab notes, not
  benchmarks of the upstream projects.
- A comparison of this hybrid against its sources under equal warm/cold conditions has not been done, so nothing
  here claims to be the fastest.
- The vendored engine is a snapshot. For the real thing, go to the upstream repositories.

## Licence

AGPL-3.0-only, see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md). The vendored Xolotl and the other MIT sources
keep their own licence files.
