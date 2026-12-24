# Basalt → Xolotl: a fresh delta survey (18.11.2026)

A continuation of [`engine/xolotl/docs/BASALT_PORTS.md`](../engine/xolotl/docs/BASALT_PORTS.md) (survey of 29.10.2026).
That survey went stale: Basalt reached 0.4.1 (16.11) and moved on along `main`.

The frame of this survey and everything below was obtained read-only from a local clone of `basalt`
(`c0fed865` = the last commit before 29.10.2026 → `63cb68ad` = `main` as of 18.11.2026):
**894 commits, 1021 changed files, 85 of them have a counterpart in the vendored `engine/xolotl`**
(path normalisation: `include/basalt/→include/strata/`, `src/models/qwen4exp/→src/qwen35/`,
`src/models/deepseek41/→src/dsv41/`). How to reproduce the list is at the end.

## Why this is a "port" again and not "someone else's engine"

Basalt is a fork of the same Strata (`strata::` → `basalt::`). For engines built from `src/`, porting
= a namespace rewrite + a review of the hunks. Nothing is copied for the separate DeepSeek engine (`tools/v41/`).
Basalt also requires **sm_120 + CUDA 13** and its own `.basalt` format (NVFP4/FP8, types 44/45), so it is
**not a candidate engine for an RTX 3090 (sm_86) host**; it is a code donor.

## What changed in the shared files, as understood before review

| File (+/−, commits) | Change | Verdict for this project |
|---|---|---|
| `src/core/expert_source.cpp` (+341/−1147, 18) | `#339` the RAM plan leaves the memory the engine takes after the plan, on top of `--ram-reserve-mib`; `#366/#369` the resident budget keeps the free slots of adaptive swap (decode halved on a 16 GB card); `#329` lend region; cgroup-aware `available_memory()` | **#339 is portable** (localised). `#366/#369` are **not a cherry-pick**: there is no `set_spares`/`home_given_up`/`exp_flag` here (the same #114 as in the previous survey). Measure first: is there a dip on 16 GB configs |
| `src/platform/memory.cpp` (+283/−41, 7) | RAM guard, `--ram-reserve-mib`, "critical only after 10 s", cgroup shared memory | a large surface; there is no RAM guard here. A new feature, not a patch |
| `include/strata/core/conversation_cache.hpp` (+155/−35, 5) | page-locked checkpoint blocks, idle batch slots beside the budget, system prompt + last three turn states | a separate decision about the checkpoint path; not for this window |
| `src/core/device.cu` (+87, 3) | `device_rates`: PCIe link and SM clock from the driver | useful for pricing (#107 is already opt-in); a small port when needed |
| `src/kernels/cuda/iq_kernels.cu` (+596/−105, 13) | grouped expert kernels: IQ3_XXS as a down format, Q5_0/Q2_K/Q3_K, decode-once, 8 lanes / 4 rows | bit-exact class, but large; the call site in `iq_kernels.cu` differs here (#112 showed it). Only behind a parity gate |
| `src/kernels/cuda/native_mmvq.cu` (+153/−94, 5) | staged Q6_K reads a warp's rows before the dots; Q6_K columns stage once | decode kernels, needs a GPU A/B |
| `src/prefill/moe_mmq.cu` (+98/−40, 9) | MMQ tiles ready before a long chunk's expert copies; `gather_q8` | prefill is the weak link here; a candidate after the tier questions |
| `src/kernels/cpu/pool.cpp` (+92/−149, 9) | parked worker yield 50 µs (our #98, overtaken upstream), down part prefetch rows, last parts a quarter | mostly present already after the upstream merge of 31.10 |
| `src/kernels/cpu/iq_avx512.cpp` (+278/−2) | exact AVX-512 rows: block once for up to 4 tokens; single-token dots IQ2_XXS/IQ2_XS/IQ1_M | not confirmed on our CPU; the earlier warning stands (AVX-512 gathers measured slower here) |
| `src/kernels/cuda/sampler.cu` (+441/−35, 6) | **speculative sampling `min(1,p/q)` + residual draw**; Philox in its own header; the wide path sorts on its own stream | interesting for sampled requests; check whether `src/core/verify.cpp` + MTP provide `q` |
| `src/spec/draft_policy.cpp` (+144/−23, 4) | the lookup-or-MTP window choice **does not read round times** → a greedy answer does not depend on the clock; windows by draft probability | **the next candidate**. `DraftPolicy` has a different shape here (bucket, robust clamp, `seed_costs`, `defer_cost`), so this is a ~10-line adaptation: `timed=false` → `round_ms = kShape[t]` |
| `src/spec/suffix_drafter.cpp` (+34/−16, 2) | an 8-gram table + reset clears only the filled slots | **PORTED**, see below |
| `serve/server.py`, `serve/frontend.py` (+310/−108, +263/−61) | session-affinity headers (`serve/handler.py`), `/slots`, `/tokenize`, `prompt_progress`, documents/video, `--max-payload-mib`, a check of model files at start | serving level, no GPU risk; useful for the hybrid. A grep for session-affinity/answer_now in the vendored engine is empty |
| `src/core/peer_experts.cpp` (+346/−70, 16), `#367` peer tiers, peer-Ada `#343` | second/third cards as expert tiers | **do not take without measurements**: mixed architectures (sm_86 + sm_120) on external links |
| refactors of 29–30.10 (`verify.cpp`→`src/core/verify/`, `prefill.cpp`, `generate.cpp`, MTP split) | −5052, −3037, −10704 lines in "our" files | the same upstream Strata refactor taken on 31.10 (0.2.8); not to be ported |

## Ported: the suffix drafter finds an old source hidden behind a frequent trigram

A port of Basalt `97bf1f1` + `d7558e4` (MIT, the same lineage) into the vendored engine:

- `include/strata/spec/suffix_drafter.hpp`, `src/spec/suffix_drafter.cpp`: a second table keyed by the last
  `LONG_ORDER = 8` tokens. A trigram slot holds only the `WAYS = 4` most recent repeats, so in a long context
  the old source of a quoted passage loses its slots and the proposal gets shorter; the long table keeps them,
  and the proposal takes the longest match of the two. `reset()` now clears only the slots filled by history (`dirty_`).
- `src/spec/suffix_drafter_test.cpp`: both Basalt test blocks added (an old source behind a frequent trigram;
  reset forgets all history).

Class: **output unchanged** — a longer proposal only widens the verify window, which the verifier checks anyway.
Our `propose_after` (`--lookup-chain`) inherits the long table automatically, because it calls `propose()`.

Evidence (CPU, x86-64, g++ 12.2, no GPU and no network):

```bash
cd engine/xolotl
g++ -std=c++20 -O1 -Iinclude src/spec/suffix_drafter.cpp src/spec/suffix_drafter_test.cpp -o /tmp/sfxB && /tmp/sfxB
# suffix_drafter unit tests: OK   (includes the randomized-soundness block)
/tmp/sfxA --simulate --k 8 /tmp/1-cpp.ids /tmp/3-python.ids /tmp/edits.ids   # before the port
/tmp/sfxB --simulate --k 8 /tmp/1-cpp.ids /tmp/3-python.ids /tmp/edits.ids   # after
```

| corpus | copy regime tok/step (before → after) | continue regime |
|---|---|---|
| 1-cpp | 8.05 → **8.92** (+10.8 %) | 1.13 → 1.13 |
| 2-cuda | 8.09 → 8.77 (+8.4 %) | 1.31 → 1.31 |
| 3-python | 8.75 → **8.97** (+2.5 %) | 1.08 → 1.08 |
| 4-docs | 8.90 → 8.95 (+0.6 %) | 1.01 → 1.01 |
| edits (synthetic "a file quoted twice") | 7.29 → **7.65** (+4.9 %) | 1.60 → 1.60 |
| 1-cpp, `--k 16` | 14.54 → **16.79** (+15.5 %) | 1.13 → 1.13 |

This is a **drafter-only simulation on text-as-ids** (word → id), not an engine measurement: it shows that the long
table finds longer matches where the output quotes the input (edits, repeated code) and leaves natural continuation
alone. The cost on the prompt path: ~0.1 µs/token extra (`append` does two inserts per token), 16 ms on a 16k prompt
against seconds of prefill. So the gain is on long chats/edits with `--suffix-draft` enabled; on short contexts it
is within noise (Basalt reports the same: 1–3K contexts within noise).

**Not done yet:** a GPU window with the same prompt/quant before and after (tok/s and accept%), so there is no
claim here that "KeeFerence got faster". `bench/basalt-sfx-ab.sh` is the prepared ABBA recipe for that window; the
acceptance bar is the one in `engine/xolotl/docs/BASALT_PORTS.md`: the delta must exceed the box's noise floor,
otherwise the result is "no measurable change", not "an improvement".

## The next two candidates

1. A clock-free `DraftPolicy` (Basalt `844be5c`): `timed=false` → every round costs `kShape[t]`.
   Gives **deterministic greedy answers** (same tokens → same windows), which makes an honest warm/cold A/B
   possible. A ~10-line adaptation in `src/spec/draft_policy.cpp` + `draft_policy_test`.
2. The `#339` RAM plan: +2 GiB on top of `--ram-reserve-mib` for the memory the engine takes after the plan. First
   grep `available_memory`/`ram_reserve` in the vendored engine and do one cold start measuring the lowest free
   RAM: the previous survey said "no RAM guard exists here", so the risk may not exist here.

## Reproducing the survey

```bash
git clone https://github.com/jesdga95/basalt /tmp/basalt-full
cd /tmp/basalt-full && BASE=$(git log --format=%h --before=2026-10-29 -1 | head -1)
git diff --name-only $BASE HEAD > /tmp/changed.txt   # 1021 files
# the intersection with the vendored engine after path normalisation: 85 files
```
