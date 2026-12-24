"""In-process hardware tuning for the existing engine, not imported M-Strata scores.

Only per-request PCIe share and MTP draft-floor knobs are swept. The model gate
and inference FIFO are held for the run; no second engine/GPU owner is spawned.
"""
from __future__ import annotations

from contextlib import nullcontext
from serve import benchmark_probe
import hashlib
import json
import math
from pathlib import Path
import statistics
import time


class CalibrationStopped(RuntimeError):
    pass


def identity(cfg):
    """Bind a saved run to its configuration and actual engine/model files."""
    config = {k: v for k, v in cfg.items() if k not in ("auto_recalibrate", "calibration")}
    paths = [cfg.get("exe")]
    args = cfg.get("args", [])
    for flag in ("--native", "--model", "--ple-gguf", "--mtp", "--pack", "--draft", "--dspark"):
        if flag in args:
            paths.append(args[args.index(flag) + 1])
    inventory = []
    for value in paths:
        if not value:
            continue
        p = Path(value)
        for file in [p] if not p.is_dir() else [p / "index.txt", p / "native_experts.txt", p / "dense.bin"]:
            try:
                st = file.stat()
                inventory.append([str(file.resolve()), st.st_size, st.st_mtime_ns])
            except OSError:
                inventory.append([str(file), "missing"])
    return hashlib.sha256(json.dumps([config, inventory], sort_keys=True).encode()).hexdigest()


def _prompt(b):
    return b.get("custom_prompt") if b["workload"] == "custom" else (
        "Write a Python function merging two sorted lists, with a docstring and two tests."
        if b["workload"] == "coding" else
        "List twelve European capital cities and write one sentence about each city."
    )


def validate_benchmark(value, *, long_context=False):
    if value is not None and not isinstance(value, dict):
        raise ValueError("benchmark must be an object")
    b = dict(value or {})
    if b.get("mode", "quick") not in ("quick", "thorough"):
        raise ValueError("Calibration mode must be quick or thorough")
    if b.get("workload", "chat") not in ({"chat", "coding", "custom"} | ({"long_context"} if long_context else set())):
        raise ValueError("Unsupported workload for this engine")
    for key in ("resume", "compare_speed", "memory_probe"):
        if b.get(key):
            raise ValueError(f"Calibration {key} is not implemented in this backend")
    if not isinstance(b.get("label", ""), str) or len(b.get("label", "")) > 64:
        raise ValueError("Calibration label must be at most 64 characters")
    budget = b.get("budget_seconds", 1800)
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(budget) or not 1 <= budget <= 86400:
        raise ValueError("Calibration budget must be 1 to 86400 seconds")
    if b.get("workload") == "custom":
        prompt = b.get("custom_prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 16384:
            raise ValueError("Custom calibration prompt must be 1 to 16384 UTF-8 bytes")
    return {**b, "mode": b.get("mode", "quick"), "workload": b.get("workload", "chat"), "budget_seconds": budget}


def run(svc, name, cfg, benchmark, cancel, progress):
    """Return measurements plus selected config flags. Caller persists only on success."""
    b = validate_benchmark(benchmark)
    started = time.monotonic()
    trials = []
    rounds = 2 if b["mode"] == "quick" else 3
    prompt = _prompt(b)

    def check():
        if cancel.is_set():
            raise CalibrationStopped("Calibration cancelled or time budget reached; previous calibration retained")
        if time.monotonic() - started >= b["budget_seconds"]:
            raise CalibrationStopped("Calibration time budget reached; previous calibration retained")

    # use_model protects engine/tokenizer replacement. fifo also excludes normal
    # inference, image encoding, idle unload, and VRAM resize while measuring.
    with svc.use_model(name, cancel):
        while not svc.fifo.acquire(timeout=0.1):
            check()
        try:
            check()
            engine = svc.engine
            if getattr(engine, "batch", 0):
                raise ValueError("Calibration requires non-batched inference")
            info = getattr(engine, "info", {}) or {}
            args = cfg.get("args", [])

            def arg(flag, default):
                return float(args[args.index(flag) + 1]) if flag in args else float(default)

            baseline = {"pcie_frac": arg("--pcie-frac", info.get("pcie_frac", 0.55)),
                        "spec_min_p": arg("--spec-min-p", info.get("spec_min_p", 0.5))}
            ids = svc.encode_prompt([{"role": "user", "content": prompt}], None, {"enable_thinking": False})
            if getattr(svc, "answer_open_text", "") and getattr(svc, "thinking_model", False):
                ids += svc.tok.encode(svc.answer_open_text, parse_special=True)
            if len(ids) + 128 > engine.max_context:
                raise ValueError("Calibration prompt does not fit the model context")
            expected = None
            axes = [("pcie_frac", (0.2, 0.55, 0.9) if rounds == 2 else (0, 0.2, 0.35, 0.55, 0.75, 0.9, 1))]
            if "--mtp" in args and cfg.get("mtp") is not False:
                axes.append(("spec_min_p", (0.3, 0.5, 0.7)))
            total = 8 + rounds * sum(len(set(values) | {baseline[key]}) for key, values in axes)

            warm = {"tune": None}

            def sample(tune, stage):
                nonlocal expected
                check()
                progress(stage, len(trials), total)
                if warm["tune"] is not None and warm["tune"] != tune:
                    # A changed control is warmed before it is timed (M-Strata 71db3512): not recorded.
                    for _ in engine.generate(ids, WARM_TOKENS, {"temperature": 0, "strata_checkpoint": False,
                                             "strata_tune": tune}, cancel):
                        pass
                    check()
                warm["tune"] = dict(tune)
                tokens = [t for t in engine.generate(ids, 128, {"temperature": 0, "strata_checkpoint": False,
                          "strata_tune": tune}, cancel) if t is not None]
                check()
                last = dict(getattr(engine, "last", {}) or {})
                ms = float(last.get("decode_ms") or 0)
                if len(tokens) < 16 or ms <= 0:
                    raise ValueError("Calibration got fewer than 16 tokens or no engine decode timing")
                # Same metric as upstream tools/calibrate.py Session.rate.
                rate = len(tokens) * 1000 / ms
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError("Calibration got invalid engine timing")
                if expected is None:
                    expected = tokens
                equivalent = tokens == expected
                trials.append({"number": len(trials) + 1, "stage": stage,
                               "status": "passed" if equivalent else "rejected",
                               "reason": None if equivalent else "Greedy token trace differs from baseline",
                               "decode_tok_s": rate, "completion_tokens": len(tokens),
                               "prompt_tok_s": len(ids) * 1000 / last["prompt_ms"] if last.get("prompt_ms", 0) > 0 else None,
                               "settings": dict(tune)})
                progress(stage, len(trials), total)
                return rate

            sample(baseline, "warm-up")
            expected = None  # Cold/warm cache differences must not define the reference.
            before = sample(baseline, "baseline")
            chosen = dict(baseline)
            for key, values in axes:
                values = sorted(set(values) | {baseline[key]})
                scores = {v: [] for v in values}
                rejected = set()
                for r in range(rounds):
                    for v in values if r % 2 == 0 else reversed(values):
                        scores[v].append(sample({**chosen, key: v}, key))
                        if trials[-1]["status"] != "passed":
                            rejected.add(v)
                # Every sample must preserve the baseline token trace.
                valid = {v: statistics.median(rates) for v, rates in scores.items() if v not in rejected}
                if chosen[key] in valid:
                    best = max(valid, key=valid.get)
                    if valid[best] > valid[chosen[key]] * 1.03:
                        chosen[key] = best
            base_rates, candidate_rates = [], []
            for r in range(3):
                for tune, bucket in ((baseline, base_rates), (chosen, candidate_rates)) if r % 2 == 0 else ((chosen, candidate_rates), (baseline, base_rates)):
                    bucket.append(sample(tune, "confirmation"))
            base_score = statistics.median(base_rates)
            candidate_score = statistics.median(candidate_rates)
            variation = (max(base_rates) - min(base_rates)) / base_score * 100 if base_score else 100
            keep = (all(t["status"] == "passed" for t in trials if t["stage"] == "confirmation") and
                    min(base_rates) > 0 and min(candidate_rates) > 0 and variation <= 10 and
                    candidate_score > base_score * 1.03 and all(c > d for c, d in zip(candidate_rates, base_rates)))
            selected = chosen if keep else baseline
            flags = {"--pcie-frac": str(selected["pcie_frac"]), "--spec-min-p": str(selected["spec_min_p"])}
            return {"before": base_score, "after": candidate_score if keep else base_score,
                    "settings": flags, "applied": keep, "mode": b["mode"], "workload": b["workload"],
                    "label": b.get("label", ""),
                    "summary": {"decode_tok_s": candidate_score if keep else base_score,
                                "variation_pct": variation, "quality_pass": None},
                    "variation_pct": variation, "trials": trials, "completed": len(trials),
                    "estimated_trials": len(trials), "elapsed_s": time.monotonic() - started,
                    "remaining_s": 0, "outcome": "applied" if keep else "not_applied",
                    "notes": ["Measured on this KeeFerence engine, not imported M-Strata results.",
                              "Only PCIe share and (when enabled) MTP draft floor are tested; no worker/cache/context sweep.",
                              "Candidates must preserve the baseline greedy token trace on this prompt. This is not a model accuracy evaluation.",
                              "Selected flags apply on the next model start. Defaults are retained unless paired confirmations improve by over 3% without excessive noise."]}
        finally:
            svc.fifo.release()


# Settings an engine reads only at its start (the Inkling engines' DSpark drafter: maya-ik2, Xolotl Inkling): every
# tried value is a restart with it. The model stays the same; only how many tokens are guessed and checked changes.
WARM_TOKENS = 16         # an unrecorded answer after a runtime setting changes, before it is timed
TRACE_PREFIX = 64        # greedy tokens a candidate must reproduce exactly before its speed counts


def _diverged_at(tokens, reference):
    for i, (a, b) in enumerate(zip(tokens, reference)):
        if a != b:
            return i
    return None if len(tokens) == len(reference) else min(len(tokens), len(reference))


def run_restarts(svc, cfg, baseline, axes, benchmark, cancel, progress, *, load, apply, max_new=256):
    """Tune start-time settings by restarting the engine with each candidate (coordinate search, then paired
    baseline/candidate confirmations, each from a fresh start).

    `baseline`: {option: current value}; `axes`: [(option, values)]. `apply(cfg, {option: value})` is the config with
    those values; `load(cfg)` makes the engine run it. The caller holds the model gate for the whole run (no request
    runs meanwhile) and loads the card's final config afterwards. Returns the measurements and `config`: the
    selected config, `cfg` itself unless a candidate won its confirmation.
    """
    b = validate_benchmark(benchmark, long_context=cfg.get('runtime') == 'qwen4-poly')
    long_run = b['workload'] == 'long_context'
    if long_run:
        axes = []  # capacity probe, not a settings sweep
    started = time.monotonic()
    rounds = 2 if b["mode"] == "quick" else 3
    pairs = 2 if b["mode"] == "quick" else 3
    prompt = _prompt(b)
    trials = []
    state = {"ids": None, "reference": None, "restarts": 0}
    total = (1 + sum(len(set(values) - {baseline[name]}) for name, values in axes)) * rounds + (2 * pairs if axes else 0)  # at most

    def check():
        if cancel.is_set():
            raise CalibrationStopped("Calibration cancelled or time budget reached; previous calibration retained")
        if time.monotonic() - started >= b["budget_seconds"]:
            raise CalibrationStopped("Calibration time budget reached; previous calibration retained")

    def config_for(values):
        changed = {k: v for k, v in values.items() if v != baseline[k]}
        return apply(cfg, changed) if changed else cfg

    def measure(values, stage, samples):
        """(median decode tok/s, every sample reproduced the baseline's start, the rates) after a fresh start."""
        check()
        progress(stage + ": restarting the engine", len(trials), total)
        state["restarts"] += 1
        tele = getattr(svc, 'telemetry', None)
        first = len(trials)
        gpu = int(cfg.get('gpu', 0)) if cfg.get('runtime') == 'qwen4-poly' else None
        with tele.memory_window(gpu) if hasattr(tele, 'memory_window') else nullcontext({}) as memory:
            result = measure_start(values, stage, samples)
        for trial in trials[first:]:
            trial['memory'].update(memory)
        return result

    def measure_start(values, stage, samples):
        start = time.monotonic()
        load(config_for(values))
        load_ms = (time.monotonic() - start) * 1000
        check()
        engine = svc.engine
        if getattr(engine, "batch", 0):
            raise ValueError("Calibration requires non-batched inference")
        while not svc.fifo.acquire(timeout=0.1):
            check()
        rates, valid = [], True
        try:
            if state["ids"] is None:
                ids = svc.encode_prompt([{"role": "user", "content": prompt}], None, {"enable_thinking": False})
                if getattr(svc, "answer_open_text", "") and getattr(svc, "thinking_model", False):
                    ids += svc.tok.encode(svc.answer_open_text, parse_special=True)
                if long_run:
                    ids = benchmark_probe.long_prompt(svc, ids, prompt, min(engine.max_context, 262144) - max_new)
                if len(ids) + max_new > engine.max_context:
                    raise ValueError("Calibration prompt does not fit the model context")
                state["ids"] = ids
            for i in range(samples + 1):          # the first answer after a start warms the engine up: not counted
                check()
                tokens, sample = benchmark_probe.generate(engine, state['ids'], max_new, cancel)
                check()
                last = dict(getattr(engine, "last", {}) or {})
                ms = float(last.get("decode_ms") or 0)
                if len(tokens) < 16 or ms <= 0:
                    raise ValueError("Calibration got fewer than 16 tokens or no engine decode timing")
                rate = len(tokens) * 1000 / ms
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError("Calibration got invalid engine timing")
                if i == 0:
                    cold = sample
                    continue
                if state["reference"] is None:
                    state["reference"] = tokens
                at = _diverged_at(tokens, state["reference"])
                ok = at is None or at >= min(TRACE_PREFIX, len(state["reference"]))
                valid = valid and ok
                trials.append({"number": len(trials) + 1, "stage": stage, "status": "passed" if ok else "rejected",
                               "reason": None if at is None else (
                                   f"Greedy output differs from the baseline from token {at}" +
                                   ("" if ok else f", before token {TRACE_PREFIX}")),
                               "decode_tok_s": rate, "completion_tokens": len(tokens), "prompt_tok_s": cold['prompt_tok_s'],
                               "load_ms": load_ms, "ttft_ms": sample['ttft_ms'], "cold_ttft_ms": cold['ttft_ms'], "warm_ttft_ms": sample['ttft_ms'],
                               "warm_decode_tok_s": rate, "sustained_decode_tok_s": sample['sustained_decode_tok_s'], "prefix_pass": ok,
                               "memory": {"context_tokens": len(state['ids']), "target_context_tokens": min(engine.max_context, 262144) if long_run else engine.max_context,
                                          "coverage": 'long synthetic prompt' if long_run else 'short prompt only'},
                               "drafts_offered": last.get("drafts_offered"), "drafts_accepted": last.get("drafts_accepted"),
                               "settings": dict(values)})
                rates.append(rate)
                progress(stage, len(trials), total)
        finally:
            svc.fifo.release()
        return statistics.median(rates), valid, rates

    base_score, base_ok, base_rates = measure(baseline, "baseline", rounds)
    if not base_ok and not long_run:     # a benchmark compares nothing: a differing repeat is reported, not fatal
        raise ValueError("The engine's greedy output is not repeatable at its current settings, so settings cannot be compared")
    chosen, chosen_score = dict(baseline), base_score
    seen = {json.dumps(baseline, sort_keys=True): (base_score, True)}     # a combination is started once
    for name, values in axes:
        for value in values:
            if value == chosen[name]:
                continue
            candidate = {**chosen, name: value}
            if json.dumps(candidate, sort_keys=True) in seen:
                score, ok = seen[json.dumps(candidate, sort_keys=True)]
                if ok and score > chosen_score * 1.03:
                    chosen, chosen_score = candidate, score
                continue
            try:
                score, ok, _ = measure(candidate, name, rounds)
                seen[json.dumps(candidate, sort_keys=True)] = (score, ok)
            except CalibrationStopped:
                raise
            except Exception as exc:              # a setting the engine does not start with is a rejected trial
                trials.append({"number": len(trials) + 1, "stage": name, "status": "rejected",
                               "reason": f"The engine did not run with it: {exc}", "decode_tok_s": None,
                               "completion_tokens": 0, "prompt_tok_s": None, "settings": dict(candidate)})
                continue
            if ok and score > chosen_score * 1.03:
                chosen, chosen_score = candidate, score
    keep = False
    candidate_score = base_score
    variation = (max(base_rates) - min(base_rates)) / base_score * 100 if base_score else 100
    if chosen != baseline:
        base_rates, cand_rates, valid = [], [], True
        for r in range(pairs):
            order = ((baseline, base_rates), (chosen, cand_rates))
            for values, bucket in (order if r % 2 == 0 else tuple(reversed(order))):
                score, ok, _ = measure(values, "confirmation", 1)
                bucket.append(score)
                valid = valid and ok
        base_score = statistics.median(base_rates)
        candidate_score = statistics.median(cand_rates)
        variation = (max(base_rates) - min(base_rates)) / base_score * 100 if base_score else 100
        keep = (valid and variation <= 10 and candidate_score > base_score * 1.03 and
                all(c > d for c, d in zip(cand_rates, base_rates)))
    selected = chosen if keep else dict(baseline)
    tried = ", ".join(f"{name} {'/'.join(str(v) for v in values)}" for name, values in axes)
    return {"before": base_score, "after": candidate_score if keep else base_score,
            "settings": selected, "changed": {k: v for k, v in selected.items() if v != baseline[k]},
            "config": config_for(selected) if keep else cfg, "applied": keep,
            "mode": b["mode"], "workload": b["workload"], "label": b.get("label", ""),
            "summary": {**benchmark_probe.summarize([t for t in trials if t['settings'] == selected and (long_run or t.get('status') == 'passed')]),
                        "decode_tok_s": candidate_score if keep else base_score, "variation_pct": variation,
                        "quality_pass": None},
            "variation_pct": variation, "trials": trials, "completed": len(trials), "estimated_trials": total,
            "elapsed_s": time.monotonic() - started, "remaining_s": 0, "restarts": state["restarts"],
            "outcome": "benchmark_complete" if long_run else ("applied" if keep else "not_applied"),
            "notes": ["Long-context capacity benchmark, current settings only; not a retrieval test." if long_run else "Short prompt; this does not test the context limit.",
                      "Prefill is the first request after restart. TTFT excludes loading. Sustained decode is wall-clock throughput after the first token. Device and host memory are sampled (~1 s), not process allocations.",
                      "Measured on this KeeFerence engine; it restarted for every tried setting (parked conversations "
                      "were dropped).",
                      f"{('Tried: ' + tried) if tried else 'Current settings'}; up to {max_new} greedy tokens per answer, after one warm-up answer per start.",
                      f"A candidate's greedy answer must match the baseline's first {TRACE_PREFIX} tokens: these settings "
                      "change how tokens are guessed and checked, not the model. This is not an accuracy evaluation.",
                      "Selected settings are saved to the card only when paired restarts confirm a gain of over 3% "
                      "without excessive noise; otherwise the card is left as it was."]}
