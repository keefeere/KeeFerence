# bench/quality — a small personal model-quality bench

This bench compares local models, quants and engines behind an OpenAI-compatible `/v1/chat/completions`.
The goal is to find differences like "this fast model is much dumber in agent work". Use it next to the speed
benchmarks; it does not replace public evals. It needs only the Python 3.12+ stdlib: no pytest, no LLM judge.

## Run

```bash
# on the host that serves the API (token: env BENCH_API_KEY, else --token-file; it is never printed)
python3 run.py --model qwen4-35b-a3b-pi-adapted-q4_k_m --efforts low,high --repeats 3
python3 run.py --model inkling-2-mini-maya --efforts low --repeats 3 --categories tools,agent --out runs/ink
python3 run.py --compare runs/A/results.jsonl runs/B/results.jsonl      # side-by-side table + per-task diffs
```

Options: `--base` (default `http://127.0.0.1:9945`), `--categories tools,agent,qa,longctx`, `--only REGEX`
(task ids), `--max-tokens 16384`, `--timeout 900` (per request), `--max-turns 15`, `--cmd-timeout 60` (agent
sandbox), and `--source-dir` (the longctx corpus; the default is `<repo>/engine/xolotl/serve`; pass it when the bench
directory has been copied out of the repo).

Output in `--out` (default `runs/<model>-<utc>`):
- `results.jsonl`: one line per task × effort × repeat with `pass`, `score` (0..1, the share of checks passed),
  `tokens_in`/`tokens_out` (summed over requests), `requests`, `seconds`, `error` and `detail` (what failed, the
  tool calls and the tail of the answer).
- `summary.md`: a category × effort table with the pass rate and its min–max across repeats, tokens and time,
  followed by every failure.
- `work/`: the sandbox directories of the agent tasks, kept for inspection.

Requests run one at a time; the bench never runs them concurrently, so it is safe on a server shared with live agents.
The effort is sent as `reasoning_effort`, and `--efforts default` omits it.

## Categories

| category | n | measures | check |
|---|---|---|---|
| `tools` | 16 | Single-agent tool use against canned tool results, 1–8 turns. It checks the right tool and argument shape, `bash` for ssh/curl/git instead of an invented tool, no tool call when the answer is already known, multi-step plans (test → open the failing file; error → list → re-read), reading the tool result correctly (an unhealthy container, the first tsc error) and staying read-only when asked. | Automatic: only offered tools are used, args are a JSON object with the required keys, regexes on required/forbidden calls, order, a call budget, and regexes on the final text. |
| `agent` | 6 | Real multi-turn work in a sandbox: fix a buggy module until its unittests pass, edit TOML without touching the rest, write a report script, add CLI flags without changing the default output, and log analysis with a distractor. One task is in Ukrainian. | The final state of the work directory, checked with commands: unittests, an exact stdout, hidden extra cases, and protected files left unchanged. |
| `qa` | 23 | Known-answer reasoning: word problems, logic, cron/subnet/RAID/bandwidth arithmetic, Python/JS output prediction with the usual traps, and 4 Ukrainian items. | The model ends with `ANSWER:`/`ВІДПОВІДЬ:`, checked by an exact normalized string or a number with a tolerance. |
| `longctx` | 4 | Retrieval and light reasoning over ~30K and ~100K tokens of this repo's own `engine/xolotl/serve/*.py`: a planted needle, two planted facts to combine, the file defining a function, and the value of a module constant. | Answers are computed from the corpus when the run starts, so they follow code changes. |

Agent sandbox: each run gets a fresh directory under `<out>/work/`. Tools (`bash`, `read`, `write`, `edit`) run
there with a minimal env (`PATH`, `HOME`=the work dir, `LANG`), the per-command timeout, at most 15 model turns, and
`read`/`write`/`edit` confined to that directory. `bash` runs under bubblewrap when it works: no network, the work
directory read-write, `/usr`, `/etc` and the library dirs read-only, nothing else of the filesystem (your home,
tokens and keys are not visible). Without bubblewrap it falls back to `unshare -rn` (no network, but the filesystem is
visible) with a WARNING, and without that to no isolation (`NOT isolated` in `summary.md`). Run it as an unprivileged
user; bubblewrap is a strong boundary for this use but not a guarantee against a kernel exploit.

## Caveats

- n is small (49 tasks), so one task is about 2–6 points of its category. Sampling noise is real: use `--repeats 3`
  or more, and look at the min–max spread before you trust a difference of one or two tasks.
- `tools` uses canned results. A model that explores more than the script expects gets a generic `(no output)` and may
  wander; the call budget (`max_calls`) is part of the score on purpose, because an efficient agent matters. Read
  `detail` before blaming the model. Tasks have stateful `after` rules, for example `cat` after an `edit` shows the
  edited file.
- Strong models are expected to score near 100% on `qa`. Its value is catching a weak model or a broken quant or
  template, not ranking strong ones.
- The longctx corpus depends on the checkout, so compare runs made from the same commit of `--source-dir`. The
  token count is approximate (3.3 chars/token); the real `prompt_tokens` is in `detail`.
- The `qa` answer parser takes the last `ANSWER:` line, or else the last line. A model that ignores the format
  loses points; this is intentional (instruction following), but note it when comparing.
- No LLM judge in v1, so free-form quality (explanations, code style) is not measured.

## Adding tasks

Tasks are data in `tasks/<category>.json`. See the existing entries for the fields: `responses`/`expect` for
tools; `files`/`protect`/`checks` for agent; `prompt`/`answer`/`kind`/`tol` for qa; `tokens`/`kind` for longctx.
Each new agent task must fail in its initial state and pass with a reference solution; check both by hand before
you commit. Keep the data free of private hostnames, tokens and personal data.
