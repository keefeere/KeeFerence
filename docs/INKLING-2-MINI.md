# Inkling 2 Mini in KeeFerence

A summary as of 25.11.2026: what runs, on which engines, what was measured and what follows from it.
The chronology of experiments, raw measurements and patch details are in [`NATIVE-INKLING.md`](NATIVE-INKLING.md);
the first integration through llama.cpp is in [`HYBRID.md`](HYBRID.md#inkling-2-mini).

**The model.** Thinking Machines Inkling 2 Mini: a 26B MoE, 128 experts (8 per token), ~3B active;
24 layers, layers 6–17 are passed three times (48 passes per token, ≈5.4B effectively active parameters).
40 passes have a sliding window of 1024, 8 see the whole context. Multimodal (an mmproj encoder).
The official drafter is DSpark (`mtp.safetensors`, 3 layers). `generation_config.json`: only `temperature: 1.0`.

## Cards (the test host: RTX 3090 + RTX 5070 Ti + Radeon 780M)

| Card | runtime | Engine and weights | GPU | Role |
|---|---|---|---|---|
| `inkling-2-mini-maya` | `maya-ik2` | [alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) `27daec5e` + our patch; Unsloth `Old_Support/UD-Q4_K_XL`, `mtp.safetensors`, `mmproj-BF16` | model + drafter on the RTX 3090 (23.5 GB); Vision is a choice in the card | **main** |
| `inkling-2-mini-xq` | `xolotl-inkling-xq` | vendored Xolotl `bb566744` + our patches; IndrasMirror XQ Uncensored + F16 mmproj (in-engine) | RTX 3090 | spare, uncensored |
| `inkling-2-mini-sq15` | `strata-inkling-native` | Strata `6a6db7ff`, `.strata` pack SQ-15 | 3090 + 5070 Ti, layer split | lab, no Vision |
| `inkling-2-mini` | `inkling-llama` | llama.cpp `b12651`, UD-Q8_K_XL (Mainline_Support) | 3090 + 5070 Ti, layer split 40/60 | the first integration, a fallback |

Current values of the maya / XQ / SQ-15 cards: `reasoning_effort: minimal`, `top_k: 0`,
`reasoning_loop_recovery: "wrap"` (maya and XQ). maya: `temperature 1.0`, `top_p 1`, `min_p 0`, 256K, FP8 KV,
DSpark on, `IK2_DRAFT_CTX=65536`, parking of 8 conversations. XQ: DSpark off (`xq_disabled_dspark`),
`temperature 0`, the operator's choice. SQ-15 and the llama card occupy both NVIDIA cards: starting them takes
the 5070 Ti.

Pictures in maya (`vision_devices` in the card's config): **Radeon 780M (Vulkan)** by default,
**RTX 5070 Ti (CUDA)**, **CPU**, **Off**. A change reloads the model.

## Engine comparison (RTX 3090, 24.11)

`deploy/bench-native-inkling.py`, the same token ids, 256 output tokens, a warmed prompt, seed 23.
maya uses its authors' config (FP8 KV, chunk 2048, `IK2_DRAFT_CTX=65536`); XQ is k8v4, no Vision.

| Scenario, decode tok/s | maya plain | maya DSpark | XQ plain | XQ DSpark-7 |
|---|---:|---:|---:|---:|
| Short, code, `t=0` | 132.6 | **161–173** | 123.5 | 82 |
| Short, code, `t=0.7` | 132 | 140 | 122 | 89 |
| Short, Ukrainian, `t=0` | 132.9 | 124–126 | 123.3 | 68 |
| 31K, `t=1` | **118.7** | 109–114 | 108.9 | 53–65 |
| 117K, `t=1` | 97.2 | **100.6–111.8** | 89.6 | 49 |
| 228K, `t=1` | 78.1 | **91.8** | 68.5* | 49 |

\* Isolated, XQ at 228K gave 78; in this series it ran last (probably heat).
Prefill: maya 2784 / 2191 / 1706 tok/s, XQ 3082 / 2332 / 1744 tok/s (31K / 117K / 228K).
These measurements predate the top_k fix (see below).

For reference: the llama.cpp Q8 card gave 101 / 12.3 tok/s (prefill / decode), Strata SQ-15 on two GPUs 372 / 63.7.
The RTX 5070 Ti against the 3090 on XQ at 32K is only +6–6.5% decode.

## Real maya sessions (500 requests, 24–25.11)

| Context | Requests | p10 | Median | p90 |
|---|---:|---:|---:|---:|
| 16–64K | 103 | 119 | 153 | 201 |
| 64–128K | 151 | 104 | 128 | 179 |
| 128–192K | 134 | 95 | 134 | 179 |
| 192K+ | 78 | 90 | 125 | 168 |

Relative to maya without the drafter at the same context: p10 1.03×, median 1.34×, p90 1.90×; slower in only 3 of 470.
Short answers (64–256 tokens) 1.60×, long ones (1024+) 1.13×. **The speed spread is the drafter:**
tool calls and edits are predictable, long reasoning is not. 98.6% of prompt tokens came from the cache.
Later, with `top_k 0`: short code through `/v1` gave 211 tok/s, 192/277 drafts accepted.

## Conclusions

- **DSpark in XQ always slows things down.** A speculative step is ~40 ms (verify ~72%, draft ~24%), acceptance
  26–44%; breaking even needs >3.2 tokens per step. Copying logits is ~2%. In maya a 5-token window
  costs 15.6 ms against 7.8 ms per token: experts chosen by several tokens are read once, and the window is
  one CUDA graph. So DSpark is off in XQ and on in maya.
- **Decode is not limited by kernel launches.** `nsys` (XQ, 5070 Ti, 32K): the GPU is busy 94%, ggml already
  runs through CUDA Graphs. The heaviest: Q8_0 attention projections (2.2 ms/token because of the loop), NVFP4
  experts (1.6). At 228K global attention reads the KV at ~76% of the 3090's throughput: a long context is limited
  by the KV volume. Our XQ changes (logits on the GPU, skipping masked groups, paired splits) gave 101 → 110 tok/s
  at 32K.
- **Two GPUs do not speed up one dialogue.** There is no P2P between the cards on the test host (OCuLink + USB4);
  the SQ-15 layer split gives 64 tok/s; maya supports only expert/tensor parallel. A second card is more useful
  for Vision or another task.
- **`--parallel` in maya was rejected:** it turns parking off (`IK2_SLOT_KEEP` only with `--parallel 1`) and
  requires cutting the drafter's context to fit in 24 GB.
- **The promises of maya-inkling-mini** (128 plain, up to 212 with DSpark) were confirmed in part: plain ~133 on
  a short prompt, 200+ only on editing / copying / code through the server.

## Generation parameters

**Reasoning effort.** The path: the client's thinking level → the client sends `reasoning_effort`
(with the Pi coding agent, Inkling models need `reasoning: true` and a `thinkingLevelMap`: off→none,
minimal…xhigh as is, max disabled) → KeeFerence `frontend.effort_kwargs`
(`EFFORT_INKLING`) → `inkling.render` writes `Thinking effort level: N` into the prompt → the engine sees only text.
The template's levels: none 0, minimal 0.1, low 0.2, medium 0.7, high 0.9 (the model's default), xhigh/max 0.99, or
a number 0–0.99. Without an effort in the request the card's "Reasoning effort" option is used (minimal by default).
An explicit thinking level from the client overrides the default. Measured: none 9 tokens, minimal 84, high 105.

**Reasoning limit by level.** If neither the request nor the config sets `reasoning_budget_tokens`, Inkling
gets a limit by reasoning level: minimal 2048, low 4096, medium 8192 (in practice minimal uses 50–430 tokens). For
high and xhigh only the general limit applies (¾ of `max_tokens`, that is 12 288 of 16 384). The table can be
changed with the config field `reasoning_budget_by_effort` (`{"minimal": N, …}`, 0 = no limit). A percentage of the
context is not used, because a loop's length does not depend on the context.
The chain: client level → `reasoning_effort` → `Service.with_shared` (the card's level if the request has none) →
the limit by level → the template.

**A loop in the answer.** `wrap` closes the reasoning, but a quantised model could keep looping in the answer itself
(16 384 tokens, 54 KB of three rephrased sentences). Any `reasoning_loop_recovery` now checks the answer too
with the same measure and a threshold of 0.5 (0.25 in reasoning) and cuts it off as `length`.

**Conversation poisoning by a loop.** The template inserts the reasoning of all previous turns into the prompt. If
a turn looped (closed by `wrap` or by the limit), the following turns copied that block verbatim: 4 turns in a row
with 6055 identical characters at random seeds and t=0.7. So reasoning that ends with the forced-close sentence is
no longer substituted into the prompt (`Service.render_prompt`); the turn's answer and tool calls remain. Loop
frequency from the logs: t=1.0 gives 4 of 568 requests, t=0.7 gives 2–3% before poisoning and 13–50% in poisoned
conversations.

**maya's conversation cache: snapshot points.** Stateful layers cannot be rewound, so the engine returns only to a
snapshot. The stock engine took one snapshot at the prompt's end and required at least one token after it:
regenerate, a change of the last message and a new conversation with the same system prompt were read from scratch
(87K tokens, 40 s). The patch `deploy/patches/maya-ik2-27daec5e-snap-points.patch`: a snapshot before the prompt's
last token and at `snap=` points from the server (the end of the system block, the start of the last user message,
the start of the last message, `Service._inkling_snap_points`); when 8 snapshots are full the lowest one stays; a
parked conversation keeps the lowest snapshot and the last three, and a request sharing only a beginning with it is
restored from the nearest one (`park_restore_at`), which also works when other conversations cut in between
requests. Inside the last message there are more points at 64, 512 and 4096 tokens before the prompt's end
("a document + a different question": 0.2–0.6 s instead of 20 s at 53K).
A snapshot costs 80 MiB of RAM. `IK2_SNAP_POINTS=0` turns it off. Measured at 53K: regenerate 0.3 s,
a changed question 0.3 s, a new conversation with the same system prompt 0.2 s instead of 20 s; greedy answers
match a read from scratch.

**Part of the experts in RAM (IK2_KV_MANAGED=1, IK2_TIER=1, IK2_STAGE_COLD=1).** maya's mode for a 1M context:
the least used expert groups go to host memory, the resident path and the drafter stay. With it the drafter's Full
context starts on a 3090 (resident=1), but on an 87K prompt the speed is the same as with 128K (148–182 against
164–177 tok/s), and the conversation cache hardly works (5 of 6 requests read the prompt again, one took 106 s).
Not enabled.

**Tool calls.** Parsing is lenient: a markdown fence, commas/single quotes (`lenient_json`), the keys
`arguments`/`parameters`/`input`, arguments as a string or unwrapped under the name from the header. Truncated JSON
is not executed. A call that could not be parsed is written to the log (`an Inkling tool call could not be read`).

**From Xolotl (after the pin `bb566744`, separate commits, not a subtree pull).** `c7004cc9`: protection against
tool-call loops (`serve/loop_guard.py`): the same call 4 times in a row, or 3 times with the same result among the
last 12, and the model gets one short note in this prompt only; nothing is blocked; the config key is `"loop_guard"`.
`fa4ce3bc`: restored reasoning stays with its turn when an agent repeats a call (otherwise the prompt fell out of
the cache in the middle of the history).

**top_k.** Not set officially, that is 0 (off). maya treats 0 as "no limit" (1000 candidates,
`engine.top_k_cap = 1000`). The GPU sampler of XQ and Strata has a hard maximum of 64: 0 is sent as 64.

**temperature.** Officially 1.0. With greedy (`t=0`) the Q4 model looped in reasoning
(12 294 tokens of one sentence); maya now has `t=1`, and `reasoning_loop_recovery: "wrap"` closes
the reasoning when paragraphs repeat.

## Bugs found and fixed

| Bug | Consequence |
|---|---|
| Inkling went through Qwen's effort table | `minimal` turned reasoning off, `high` became 0.99 |
| The server replaced `top_k=0` with 64; without top_k XQ took its own 20 | a truncated tail of the distribution |
| Inkling models in the client without `reasoning: true` | the client's thinking level was lost |
| Card settings (`reasoning_loop_recovery` and others) were read only at service start | loop protection in maya did not work |
| maya returned suffix-check counters in `DONE` instead of DSpark's | Monitor showed drafts 0/0 (fixed by the done-drafts patch) |
| The bench passed `temp=1`, the engine reads `temperature=` | early "sampling" measurements were greedy |
| XQ parking skipped requests with images; an 8K match blocked a longer one | `Reused = 0` in real sessions |
| The Template tab offered a template choice for Inkling | `template_mode` is not read, the choice changed nothing; "built-in template" is shown now |
| The switch "Write the engine's own output to the server log" | read nowhere, the log is always written; not fixed |

## Monitor and metrics

- Recent requests: a **Drafts** column (percentage and accepted/offered), a total of accepted drafts.
- Conversation cache: slots, RAM, parking/restoring for maya (`ik2 slots:` in the log) and XQ
  (`prefix-cache ... snapshots=A->B`). maya does not log evictions, so they are not shown.
- `GET /metrics/prometheus` exists: `llamacpp:prompt_tokens_total`, `prompt_tokens_cached_total`,
  `tokens_predicted_total`, `*_seconds_total`, `strata:drafts_*_total`. `/metrics` (JSON) keeps only
  the last 500 requests. A token's price lacks an energy counter.
- The engine log: `~/.local/state/keeference/engine.log` (rotated at 10 MB), ~21 KB per 500 requests.

## Reproducing

- maya-ik2: `deploy/build-maya-ik2.sh SRC engine | vision-cuda | vision-vulkan | weights MODELS_DIR`
  (a pinned commit, the patch `deploy/patches/maya-ik2-27daec5e-done-drafts.patch`, SHA-256 of the weights).
- XQ: `deploy/build-native-xolotl.sh`, `deploy/native-inkling-config.py`; download through Downloads.
- SQ-15: `deploy/build-native-strata-inkling.sh`, `deploy/native-strata-inkling-config.py`.
- llama.cpp: `deploy/inkling2-dual-gpu.sh prepare | register | smoke`.
- Measurements: `deploy/bench-native-inkling.py` (XQ and maya: `--draft`, profiles `off`/`on`/depths),
  `deploy/profile-native-inkling.py` (nsys), `deploy/smoke-inkling-vision-cache.py`.

maya's weights live in the downloads folder `~/KeeFerence-data/models/inkling-2-mini-maya`.
A fragment of the maya card's config (`configs/keefer-inkling-2-mini-maya.json`, paths shortened):

```json
{
  "runtime": "maya-ik2", "arch": "inkling2", "gpu": 0,
  "exe": ".../maya-ik2-27daec5e/build/maya-ik2",
  "args": ["--model", ".../Inkling-2-Mini-UD-Q4_K_XL.gguf", "--max-context", "262144",
           "--chunk", "2048", "--draft", ".../mtp.safetensors"],
  "env": {"IK2_KV": "fp8", "IK2_GATE_TILE": "64", "IK2_GATE_BF16": "1", "IK2_Q8_UNROLL": "1",
          "IK2_BATCH_PREFILL": "1", "IK2_DRAFT_CTX": "65536", "GGML_VK_VISIBLE_DEVICES": "0"},
  "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0},
  "reasoning_effort": "minimal", "reasoning_loop_recovery": "wrap",
  "image_pad": "<|unused_200054|>", "vision_start": "<|content_image|>",
  "vision": {"exe": ".../build-vision-vk/bin/maya-vision", "mmproj": ".../mmproj-BF16.gguf",
             "model": ".../Inkling-2-Mini-UD-Q4_K_XL.gguf", "gpu": true, "max_tokens": 1024},
  "vision_device": "igpu",
  "vision_devices": [
    {"id": "igpu", "label": "Radeon 780M (Vulkan)", "exe": ".../build-vision-vk/bin/maya-vision", "gpu": true, "vk_device": 0},
    {"id": "rtx5070ti", "label": "RTX 5070 Ti (CUDA)", "exe": ".../build-vision/bin/maya-vision", "gpu": true, "cuda_device": 1},
    {"id": "cpu", "label": "CPU", "exe": ".../build-vision/bin/maya-vision"}]
}
```

`arch` must be `inkling2` (the Old_Support GGUF), otherwise the registry says "the config says 'inkling2_loop',
the file is 'inkling2'". The server does not add `--vision` for `maya-ik2`: the engine fails on an unknown argument.

## The Models tab: Downloads, Files, Calibration (01.12.2026)

- **Downloads → Inkling 2 Mini**: one card with a choice of engine and quantisation. maya-ik2 takes only
  `Old_Support/UD-Q4_K_XL` (+ `mmproj-BF16`, + the drafter `mtp.safetensors` from `thinkingmachines/Inkling-2-Mini`);
  Xolotl Inkling and llama.cpp (2 GPUs, layer split 40/60) take the same 10 Unsloth quants (main = `inkling2_loop`)
  in the shared folder `models/inkling-2-mini-<quant>/`; only llama.cpp + UD-Q8_K_XL is marked as verified (23.11),
  the rest is "untested here". llama.cpp appears when there is a `llama-server` (`deploy/inkling2-dual-gpu.sh prepare`,
  `configs/inkling-llama-runtime.json` or an existing llama card) and two NVIDIA GPUs; without that the files can be
  downloaded without a card. Vision for all main quants is Unsloth `Old_Support/mmproj-F16` (metadata and 422 tensors
  match the mmproj of ggml-org and XQ). All files are pinned (commit, size, SHA-256), the built-in downloader fetches
  them, `*.gguf_file` is saved as `*.gguf`; Cancel removes only `*.keeference.part`, because the shared folder may
  hold another engine's files.
  "Make its model card" creates `keefer-<variant>.json` on this PC's engine: maya takes exe/tokenizer/GPU/IK2_*
  settings and the Pictures devices from `configs/maya-ik2-runtime.json` or from an existing maya card; Xolotl takes
  them from `inkling-xq-runtime.json`, and the context is the longest that fits its GPU (weights = file − 0.46 GiB;
  k8v4 state = 0.46 GiB + 12.8 MiB/1K; ~1 GiB of buffers and projector; 0.8 GiB of headroom). Files already on disk
  → "Set up" (SHA-256 only).
- **Files**: "DSpark drafter" shows `--draft` (maya) / `--dspark` (XQ), also when the drafter is turned off on Speed;
  "Choose…" accepts only `*.safetensors` (maya) or a DSpark GGUF `dflash` (XQ). The block "Files and sizes" lists
  the sizes of the model (all shards), the pack, Vision and the drafter.
- **Calibration** for maya/XQ with the drafter on: every value is a separate engine start with a temporary copy of
  the config (`.calibrating-<card>.json`, not the card), requests wait at the gate. maya: window width 3/5/8,
  adaptive on/off; XQ: depth 3/5/7, adaptive, tau 0.2/0.35/0.5. By default a coding prompt, 256 greedy tokens after
  a warm-up. The card changes only after paired confirmations (>3%, variation ≤10%); the candidate's answer must
  match the baseline on the first 64 tokens (drafter settings do not change the model; late differences are the
  numerics of batched verify). At the end the card always starts as saved. About 9 starts (~8 s each); conversation
  parking is reset.

Measurements of 01.12 (RTX 3090, a coding prompt, greedy, 256 / 336 tokens; one prompt, not a universal conclusion):

| Card | decode tok/s | Drafts | VRAM |
|---|---:|---:|---|
| maya, width 8, adaptive (current) | **251** | 206/334 | 23.9 GB (256K) |
| maya, width 8, no adaptive | 254 (+1%, not applied) | 206/335 | |
| maya, width 5 / 3 | 235 / 178 | 192/249, 157/194 | |
| Xolotl + Unsloth UD-Q4_K_XL, no drafter | 119–120 | — | 19.5 GB (128K), 21.2 GB (256K) |

maya calibration: 4 starts in 47 s, all greedy answers matched in full, the card did not change. Xolotl
reads Unsloth main UD-Q4_K_XL (`inkling2_loop`): meaningful code, Vision with Unsloth `mmproj-F16` recognised a red
and a blue square, 15.95 GiB of weights + 3.72 GiB of state at 256K. Other Xolotl quants and all llama.cpp ones
except Q8_K_XL were not run.

## Risks and limits

- maya reads only `UD-Q4_K_XL` in the `inkling2` layout from `Old_Support`; if Unsloth removes that folder,
  the engine will not start without an upstream update. The model is censored (unlike XQ Uncensored).
- `vk_device: 0` is the Vulkan device number (here 0 = 780M, 1 = 3090, 2 = 5070 Ti); after a driver update
  the order may change, and then Vision fails with OOM on the 3090 or lands on the 5070 Ti.
- Encoding on the 780M: 1280×960 takes 1.47 s, 512×512 takes 0.29 s (faster on the 5070 Ti).
- Any service restart or card reload drops the parked conversations.
- If maya lacks VRAM for all experts at start, it silently goes to `resident=0`: the drafter is off and
  decode is 23–55 tok/s (seen after a reboot; a restart on a free 3090 gave `resident=1`).
  Check: `/metrics` → `engine.resident`. The field `engine.drafting` there is a generic Strata field and is always
  `off` for maya; look at the Drafts column.
- That all of maya's experts are in VRAM is a conclusion from 23.5 GB and the speed; the `resident` line does not
  reach our logs.

## Open questions

- A → B → A with the same 4.8K prompt in maya was not restored from parking, although restoring works in real
  sessions ("back to 223 606 tokens in 617 ms").
- The effect of `top_k 0` against 64 on draft acceptance was not measured on identical prompts.
- 150+ tok/s on XQ cannot be reached without porting maya's verify-window path; the port was not started.
- The `wrap` mechanism has not yet fired on a real loop.
- The dead switch `logging.engine_output`: remove it or wire it up.
- An energy counter for a token's price.
