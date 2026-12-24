# Notices

## This program

KeeFerence
Copyright (C) 2026 keefeere

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General
Public License as published by the Free Software Foundation, version 3 of the License (AGPL-3.0-only).

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more
details. A copy of it is in [`LICENSE`](LICENSE); if it is missing, see <https://www.gnu.org/licenses/>.

The repository as a whole is AGPL-3.0-only because part of its web UI is adapted from M-Strata, which is under that
licence (see below). The MIT-licensed code it builds on keeps its own notices, listed here and kept beside the code.

## What comes from where

KeeFerence is a compilation: almost everything valuable in it was written by other people. This is the record of
whose work is where.

| Project | Licence | What is used here |
| --- | --- | --- |
| [Xolotl](https://github.com/Indras-Mirror/Xolotl), Indras Mirror (Malich Coory) and the Xolotl contributors | MIT | the whole of `engine/xolotl/`: a vendored copy at commit `bb566744`, with our changes on top (listed below). Its `LICENSE`, `CREDITS.md` and `README.md` are kept unchanged; its `.github/` directory was removed |
| [Strata](https://github.com/Niko1221/Strata), Niko1221 and the Strata contributors | MIT | the engine Xolotl, PolyStrata, M-Strata and Basalt are all built from; also the `strata-inkling` runtime that a card can launch |
| [M-Strata](https://github.com/shift-f10/m-strata), shift-f10 and the Secure Strata contributors | AGPL-3.0-only | the Models / Downloads / Settings web UI: `engine/xolotl/serve/web/models-ui.js` and the matching parts of `serve/web/app.css` and `serve/web/index.html` are adapted from `secure_frontend/web/` at commit `71db351`. The idea of the family dispatcher (`keeference/`) and the behaviour of the calibration and download flows follow M-Strata as well; that code is our own |
| [PolyStrata](https://github.com/VecSzn/PolyStrata) | MIT | `serve/model_gate.py` (ported unchanged) and `serve/models.py` (ported and adapted): the multi-model `switch_on_request` mechanism. The `strata-poly` binary is an external runtime for the Qwen4 card; `deploy/patches/polystrata-poly16-*.patch` is our change to its source at `v0.2.20-poly.16` |
| [Project Maya](https://github.com/mw00/project-maya), Peasant Smith and the Project Maya contributors | MIT | the design of `serve/loop_guard.py` (tool-call loop guard). Xolotl itself vendors parts of Maya, see `engine/xolotl/third_party/project-maya/NOTICE.md` |
| [maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini), alesha-pro | MIT | not vendored: `deploy/build-maya-ik2.sh` builds it at commit `27daec5e` and applies `deploy/patches/maya-ik2-27daec5e-*.patch` (our changes to its source) |
| [Basalt](https://github.com/jesdga95/basalt), Jesus Gulfo | MIT | the long-key suffix drafter (`97bf1f1`, `d7558e4`) in `src/spec/suffix_drafter.*` and the prompt attention kernel port in `src/program/inkling_fused.cu`; see `docs/BASALT-PORTS-041.md` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp), the ggml authors | MIT | an external `llama-server` runtime for the fallback Inkling card; ggml is part of the vendored engine |
| [vLLM](https://github.com/vllm-project/vllm), [jitllm](https://jitllm.org), [Speedy](https://github.com/DevDock-AI/Speedy), [QEngine](https://github.com/bpx03/QEngine) | their own | no code from them is in this repository; they were the engines this lab compared against and took ideas from |

Licence statements for the MIT projects above are as their authors published them at the commits named; check the
upstream repository before relying on them.

## Our changes inside `engine/xolotl/`

Relative to upstream Xolotl `bb566744`.

Added: `serve/benchmark_probe.py`, `serve/downloads_catalog.json`, `serve/engine_log.py`, `serve/hybrid.py`, `serve/inkling_compat.py`, `serve/live_calibration.py`, `serve/loop_guard.py`, `serve/model_gate.py`, `serve/models.py`, `serve/qwen4.py`, `serve/strata_ui.py`, `serve/test_loop_guard.py`, `serve/test_telemetry_engine_share.py`, `serve/web/icon-16.png`, `serve/web/icon-180.png`, `serve/web/icon-192.png`, `serve/web/icon-32.png`, `serve/web/icon-512.png`, `serve/web/icon-maskable-512.png`, `serve/web/manifest.webmanifest`, `serve/web/models-ui.js`, `tools/keeference_fetch.py`.

Modified: `CMakeLists.txt`, `include/strata/spec/suffix_drafter.hpp`, `serve/frontend.py`, `serve/inkling.py`, `serve/runconfig.py`, `serve/server.py`, `serve/structured.py`, `serve/telemetry.py`, `serve/test_monitor.py`, `serve/test_parallel.py`, `serve/test_parallel_yield.py`, `serve/test_reasoning_loop_recovery.py`, `serve/test_restore_reasoning.py`, `serve/test_server.py`, `serve/test_web_i18n.py`, `serve/web/app.css`, `serve/web/app.js`, `serve/web/favicon.svg`, `serve/web/index.html`, `serve/web/sprite.svg`, `src/program/inkling_fused.cu`, `src/program/inkling_main.cpp`, `src/spec/suffix_drafter.cpp`, `src/spec/suffix_drafter_test.cpp`, `tools/_paths.py`, `tools/strata_tokenizer.py`.

Removed: `.github/`.

## Strata's licence notice

Kept as its terms require; it covers Strata and, with the additional copyright line, Xolotl (`engine/xolotl/LICENSE`):

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2026 Indras Mirror (Malich Coory) and the Xolotl contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
