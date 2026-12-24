# Native Inkling in KeeFerence

> A chronological lab journal. The current state, the engine comparison and the conclusions are in
> [`INKLING-2-MINI.md`](INKLING-2-MINI.md). The statements below are dated and may be out of date.
> "The test host" is a PC with an RTX 3090, an RTX 5070 Ti (both on external links) and a Radeon 780M.

Vendored Xolotl update: `db25febd` → `bb566744ee76f64cbb2b4e3367fe20c05538c819` (squash subtree). The hybrid, Downloads, Monitor and our changes are kept. `serve/inkling.py` is upstream now; the temporary llama.cpp path stays separately in `serve/inkling_compat.py` only as a fallback and for the old card, not as the path of the native test.

The build target is `xolotl-inkling`, CUDA sm86 and sm120a. `deploy/build-native-xolotl.sh` builds it in a separate tree. `deploy/native-inkling-config.py` creates a new lab profile for 256K, KV k8v4 and in-engine Vision; `--dspark` enables a separate configuration for an A/B. Needed are three GGUFs from `IndrasMirror/Inkling-2-Mini-XQ-Uncensored` (`3af7a115d6a0a6d082cc95a8475930bfe2e3f55b`) and a tokenizer exported by `tools/inkling/export_tokenizer.py` and checked against the GGUF.

## What two GPUs mean

In this pin Xolotl Inkling has one CUDA backend (`ggml_backend_cuda_init(0)`); `--cpu-exps` moves the computation of selected experts to the CPU, `--peer-vram` is HTTP memory coordination, not a split of the model. Do not set `gpu: [0, 1]` in the profile: the generic launcher would add `--layer-split`, which `xolotl-inkling` does not support.

Strata `v0.2.19` has EP on two GPUs. The newer Strata `main` (`6a6db7ff`) already has a **layer split** for Inkling CUDA (`--layer-split auto` / layer boundaries), including a choice between P2P and a pinned-host fallback. It works with its own `.strata` packs. It is the candidate for two GPUs and a source of implementation for assessing a port into Xolotl, but the speed over OCuLink + USB4 had not been measured at that point. Single-card Xolotl is a diagnostic baseline, not acceptance for a two-card setup.

## Verified on the test host

- `deploy/build-native-strata-inkling.sh` builds the pinned Strata `6a6db7ff`, `deploy/native-strata-inkling-config.py` registers SQ-15 behind the same ModelGate and `/v1`. The card `inkling-2-mini-sq15` ran at 256K (later maya-ik2 became the main one). In the log: GPU0 L0–13, GPU1 L14–23, 0 experts in RAM. The Vision companion is loaded but not wired yet: this runner accepts `image=` in GEN, while our Xolotl Vision interface uses ENC/GENI.
- One lab measurement on the same uncached prompt of 1 978 tokens: Xolotl XQ 1759.8 / 112.7 tok/s (prefill/decode, one RTX 3090); Strata SQ-15 372.2 / 63.7 tok/s (both GPUs). These are different quants, not an isolated A/B of the engine and not a guarantee of speed at a filled 256K context. DSpark is off in these measurements.
- A live `/v1/chat/completions` answered `PONG`, `/metrics` got a line with 66.5 decode tok/s. The earlier llama.cpp card is kept as a spare.

## Downloading XQ and Vision

There is a Downloads entry for **Inkling 2 Mini XQ (Xolotl)**, and for the exact GGUF
from IndrasMirror the profile `Inkling XQ (native Xolotl · 1 GPU)` in Custom link.
Both paths use the built-in downloader with a pinned revision
and SHA-256. `Include Vision` adds the F16 mmproj; or, after the card is created,
choose Vision in Downloads and press **Download Vision**. The weights are not
downloaded again. If XQ is already active, a new projector needs the card to be
unloaded and started again, or a switch to it from another model.

The host needs `configs/inkling-xq-runtime.json` with absolute paths:
`exe` to `xolotl-inkling` and `tokenizer` to the exported tokenizer,
and the `gpu` index (0 by default). This is the host's config, not data from a URL.
On the test host local weights were reused, the card was created through the downloads
API and the mmproj was fetched as a separate operation. A request with a PNG through the main
`/v1/chat/completions` returned `red`; SQ-15 was restored after the test.
This does not add Vision to Strata SQ-15.

## XQ prefix parking

A profile with a local build can enable `XOLOTL_INKLING_PARK_PREFIXES=1` in
`env`. That is up to two full RAM snapshots of the KV when moving between different long
prefixes (a checkpoint from 4096 tokens), not `--park-idle`. For Vision
the engine checks the tokens as well as the exact bytes and positions of the image embeddings.
A match can pass through unchanged images, and a changed row limits
the reuse. The cache does not survive a restart.
The `prefix-cache` diagnostics contain only counters and the reason for a hit/miss.
One RAM snapshot of the global KV can have a later point, a spare one at 8192 and
a point before the first image. `deploy/smoke-inkling-vision-cache.py` on
an isolated GPU API verified 8424/8425 reused with the old image
(the resident cache and a restore from RAM), then 5869/8425 with a replaced
image, which the model correctly recognised as `blue`. On a text A → B → A′ with a different tail
8192 of 12000 were restored, prefill 1.80 s against 4.91 s for a cold A′; 24 greedy
tokens matched. That is the spare point, not the limit of reuse. DSpark is supported with a limited global ring,
not the full positional DSpark KV. Snapshots copy the whole global KV: RAM use depends on the
context. On the test host A → B → A was verified through the engine protocol at 256K with
DSpark and two 6000-token prompts: 5999 tokens reused,
24 greedy tokens matched. Long 180K prompts and concurrent agents were not tested.

## Inkling settings and speed

Every Inkling card has Generation and Memory & GPU. The native XQ and SQ-15 show
Prefill chunk on Speed (`--ubatch` and `--chunk` respectively). XQ with
a drafter installed also has DSpark on/off, Adaptive DSpark
(`XOLOTL_DSPARK_ADAPT`) and Maximum draft tokens (`XOLOTL_DSPARK_MAXD`, 1–7).
These are not hidden presets: changes of arguments/environment reload the model,
and Generation updates the defaults without losing the active process's KV. Draft counts
in `DONE` now come from `SpecStats` instead of 0/0.

First measurements with `deploy/bench-native-inkling.py` on an RTX 3090, XQ, 256K k8v4,
384 output tokens. **Correction:** the early harness passed `temp=1`, which
the engine ignored. This table is in fact greedy, not sampling:

| Prompt | DSpark off | 7 | 4 | 4 adaptive |
|---|---:|---:|---:|---:|
| 9898, Python | 107.40 | 67.06 | 64.43 | 86.03 |
| 9898, a Ukrainian explanation | 107.42 | 58.76 | 55.12 | 85.25 |
| 126025, Python | 75.16 | 41.49 | — | — |

These are one-off decode tok/s on synthetic prompts, not a quality measurement. At 126K
cold prefill took 56.7 s without DSpark and 129.3 s with it; 163 of 618 drafts were accepted.
A repeat with the correct `temperature=`, 72001 prompt / 72000 reused, 384 output,
the same code prompt: sampled **80.94** without DSpark / **66.88** with depth 7;
greedy **81.36** / **51.93** tok/s. In sampled DSpark, of 5.74 s of decode:
verify 4.15 s (~72%), draft 1.37 s (~24%), post 0.21 s. The host→GPU logits copy
is 13 ms; together with the GPU sampler and the synchronous return of the ID 118 ms
(~2%, partly already in post). These are not separate addends of the total time.
242/545 drafts were accepted; optimising H2D alone will not give 150 tok/s.
The profile is enabled in the lab through `XOLOTL_INKLING_PROFILE_DECODE`.

Repeats (three times with the same seed, temperature 1, 256 output, warm prefix):

| Prompt | Variant | Median decode tok/s |
|---|---|---:|
| 40815 | DSpark off / depth 7 / depth 7 window 8K / adaptive depth 4 window 8K | 99.97 / 55.47 / 60.71 / 87.54 |
| 91193 | DSpark off, split cap 512 / 256 / 128 | 89.02 / 91.43 / 91.74 |

A smaller drafter window cut draft from ~1.35 to 0.85 s per 256 tokens, but
verify stayed at ~3.2 s. Split cap 128 gave about 3% on one prompt;
there were no repeats on other contexts and no parity gate for this flag.
None of these lab modes changed the live defaults.

In real interleaved Vision sessions after the cache fix
230063/231113 and 231112/232257 reused were observed. That confirms parking of almost the whole
unchanged prefix, but not 150 tok/s of decode. (On 24.11 DSpark in XQ was turned off.)

### RTX 3090 against RTX 5070 Ti

The same XQ binary/weights, 32768 context, k8v4, Vision and DSpark
off in the lab profiles, `temperature=1`, seed 23. Both prompts are
31379 tokens, 31378 of them reused; 256 output, three measurements each.

| Median decode tok/s | RTX 3090 | RTX 5070 Ti |
|---|---:|---:|
| Code, the same `--ubatch 1024` | 101.35 | 107.45 |
| Ukrainian, the same `--ubatch 1024` | 100.85 | 107.35 |
| Code, stock auto-ubatch | 98.76 | 107.34 |
| Ukrainian, stock auto-ubatch | 98.63 | 107.35 |

In auto the engine chose 2048 for the 3090 and 1024 for the 5070 Ti; the control run
with the same chunk was done in the reverse GPU order. That is +6–6.5% at 32K,
not a confirmation that XQ 256K runs in 16 GiB and not a quality comparison.

## Acceptance

State on 25.11: items 1–2 are done for XQ, maya and SQ-15; item 3 was not accepted for two GPUs: two cards
do not speed up one dialogue, and the single-card maya-ik2 became the main one (see INKLING-2-MINI.md).

1. Build the native binary in the lab; do not change the running service at this step.
2. In an agreed GPU window: text/image through the lab API, a 256K allocation and a real long request; measure uncached prefill, TTFT, decode, VRAM. Separately an A/B of DSpark off/on on the same prompts.
3. Before changing the production card, confirm the two-card runtime on the target topology and pass Gyro → Inkling → Gyro, the UI and Monitor. Do not replace two GPUs with one without a separate decision.

### Decode profile and first optimisations (23 Nov)

`nsys` 2026.6.1 (driver `deploy/profile-native-inkling.py`), XQ on an RTX 5070 Ti, 32K, no DSpark and no Vision,
128 tokens after a warm-up. The GPU is busy 94% of the time; ggml already executes the graph through
CUDA Graphs, so kernel launch overhead is not the bottleneck. Per token
9.8 ms: kernels 8.77 ms, logits copies (800 KB D2H + H2D for the sampler) and idle gaps
between them ~0.8 ms. The heaviest kernels per token: Q8_0 attention projections 2.2 ms
(48 layer passes because of the loop), NVFP4 experts 1.6, global attention 0.87,
sliding attention 0.58, the Q6_K output head 0.45, `quantize_q8_1` 0.42 ms.

Changes in `xolotl-inkling` (all can be turned off with environment variables):

1. `XOLOTL_INKLING_DEVICE_LOGITS` (default 1): in decode without DSpark the logits stay
   on the GPU and the sampler reads them directly. Tokens are identical (the same sha).
2. Attention skips 32-position groups fully masked for all heads
   (the stale half of the SWA ring) and does not read the K of masked rows. Tokens are
   identical.
3. `XOLOTL_INKLING_DECATTN_EVEN` (default 1, from 4096 positions): the number of splits
   is chosen so that a split gets an even number of 64-position chunks, and
   a block of 4 warps takes 128 positions per pass. A different summation order, so at
   temperature=1 the tokens differ, but each variant is deterministic.

RTX 3090, XQ, `temperature=1`, seed 23, 256 output, medians (32K/117K three
repeats, 228K two):

| Context | Before | After |
|---|---:|---:|
| 32K | 101.4 | **109.9** |
| 117K | 90.3* | 92.7 |
| 228K | 77.3* | 78.0 |

\* already with masked groups skipped. A fixed cap of 128 gave +2.8% at 32K
but slowed 117K down to 87.8, so it was not enabled. At 228K global attention
reads the KV at ~76% of the 3090's throughput, so a long context is bounded here by
the KV volume. RTX 5070 Ti, 32K: 107.4 → ~117.5.

Logits on the GPU apply only to decode without DSpark. Reaching 150 tok/s at 32K lacks ~2.4 ms per
token; that means fusing small kernels (norms, the loop controller, quantize) or
a smaller quant for the attention projections, not presets.

### The XQ Speed tab (24 Nov)

The XQ card shows every working engine switch on the Speed tab: DSpark
(on/off, Adaptive, depth 1–7, drafter window, the confidence threshold `tau`,
DSpark for sampled requests), conversation parking, the sampler on GPU logits,
balanced attention splits and their cap. A value equal to the engine's default
removes the variable from the config; any change reloads the model.
Debugging `*_REF`/`DEBUG` variables were not exposed in the UI.

### The maya-ik2 card (24 Nov)

Runtime `maya-ik2` (alesha-pro/maya-inkling-mini @27daec5e, MIT). The engine is built for
sm_86/120 (`deploy/build-maya-ik2.sh`); `maya-vision` with
`-DSTRATA_VISION_CUDA=ON` and `nvml.h` from the pip package `nvidia-nvml-dev` 13.5.
Weights: Unsloth `Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf` (arch `inkling2`;
the engine does not read the current main GGUF in the `inkling2_loop` layout), `mtp.safetensors`,
`mmproj-BF16.gguf`. The config `configs/keefer-inkling-2-mini-maya.json`: the model with
the drafter on the RTX 3090 (23.5 GB, 256K, FP8 KV, `IK2_DRAFT_CTX=65536`), Vision
as a separate process on the RTX 5070 Ti (`vision.cuda_device: 1`, ~1 GB; later a device
choice in the card, the Radeon 780M by default). The server does not
add `--vision` for this runtime (the engine exits on an unknown argument).
On Speed: the drafter, window width, adaptivity, drafter context, parking
(`IK2_SLOT_KEEP`), batched prefill; KV is on Memory.

Verified through `/v1`: text, a PNG (`Red`), 600 tokens of greedy code in 2.8 s;
a two-turn dialogue of 22.6K: the second turn took 22 596 tokens from the cache, 0.24 s.

### maya-ik2 Vision on a Radeon 780M (24 Nov)

`maya-vision` is built with ggml Vulkan (RADV) in `build-vision-vk`: `-DGGML_VULKAN=ON`,
`LLAMA_DIR=third_party/llama.cpp-b12590`; a conda compiler does not see `/usr/include`,
hence an `-I` to a folder with symlinks to `vulkan`, `vk_video`, `spirv` only. The device
is chosen with `GGML_VK_VISIBLE_DEVICES=0` (0 = 780M, 1 = 3090, 2 = 5070 Ti in the current
Vulkan order) in the card's `env`; the CUDA engine ignores this variable. Encoding on the 780M:
1280×960 (768 tokens) 1.47 s, 512×512 0.29 s. The RTX 5070 Ti is free after that.
The CUDA build `build-vision` stays for going back (`vision.cuda_device: 1`).

### maya-ik2 drafts in Monitor (25 Nov)

maya-ik2 returned suffix-check counters in `DONE` (off by default),
so DSpark drafts did not reach KeeFerence. The patch
`deploy/patches/maya-ik2-27daec5e-done-drafts.patch` adds the accepted and
offered drafts of the current request to these fields (the difference of `SpecCtl` counters). Monitor
shows them in the Drafts column and in the total under the table; they also go to
`/metrics/prometheus` (`strata:drafts_*_total`). Verified: 109 tokens of greedy
code, 77 of 117 drafts accepted, 196 tok/s.

The switch Settings → Troubleshooting "Write the engine's own output to the
server log" (`debugging` in keeference-settings.json) is not read by the code: the engine's
output always goes to `~/.local/state/keeference/engine.log`.

### Reasoning effort and top_k for Inkling (25 Nov)

The reasoning effort path: the client (for example the Pi coding agent with `openai-completions`,
`reasoning: true` and the model's `thinkingLevelMap`) sends `reasoning_effort` → KeeFerence
`frontend.effort_kwargs` (for Inkling now the table `EFFORT_INKLING`, names pass
unchanged) → `inkling.render` writes `Thinking effort level: N` into the prompt (none 0, minimal
0.1, low 0.2, medium 0.7, high 0.9, xhigh/max 0.99) → the engine knows nothing about effort, it is
only prompt text. If a request passes no effort, KeeFerence takes the card's `reasoning_effort`
(the option "Reasoning effort", `minimal` by default).

The bug before the fix: Inkling went through Qwen's table, so `minimal` turned
reasoning off (0) and `high` became `xhigh` (0.99).

top_k: the official `generation_config.json` has only `temperature: 1.0`, no top_k.
Inkling cards and `model_card_sampling` now set `top_k: 0`. maya-ik2 accepts
`top_k=0` as "no limit" (1000 candidates, `engine.top_k_cap`); xolotl-inkling and
Strata have a hard maximum of 64 in the GPU sampler, so for them 0 is sent as 64.
Without this xolotl-inkling took its own default of 20.

### Pictures, parking in Monitor, loop protection (24–25 Nov)

The maya card: the Pictures option from `vision_devices` (780M Vulkan / 5070 Ti CUDA / CPU / Off). Monitor
parses `ik2 slots:` and `prefix-cache` in the Conversation cache block. Card settings
(`reasoning_loop_recovery`, parking) now apply on a model switch, not only at service
start: before the fix `wrap` did not work in maya. The maya-ik2 build is recorded in `deploy/build-maya-ik2.sh`.
