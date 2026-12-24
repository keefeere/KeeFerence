"""Native two-shard Qwen4 cards for the standalone strata-poly executable."""
import json
import os
from pathlib import Path

from serve.frontend import OutputParser

RUNTIME = "qwen4-poly"
CONTEXTS = (32768, 65536, 131072, 262144, 524288, 1048576)
DEFAULT_CONTEXT = 262144
KV_FORMATS = ("q8_0", "fp16", "q4_0")
SAMPLING = {
    "temperature": ("Temperature", 1.0, 0, 2, "Default sampling temperature (0 = greedy)."),
    "top_p": ("Top P", 0.95, 0.000001, 1, "Nucleus sampling threshold when the request sends none."),
    "top_k": ("Top K", 20, 0, 64, "Limit sampling to the most likely tokens (0 = off)."),
    "min_p": ("Min P", 0.0, 0, 1, "Minimum probability relative to the most likely token."),
}
# Option name -> CLI flag, label, tab, engine default, bounds and UI help.
TUNING = {
    "vram_reserve": ("--vram-reserve-mib", "VRAM kept free (MiB)", "memory", 0, 0, 8192,
                     "0 = automatic; a manual reserve starts at 256 MiB."),
    "conversation_cache_mib": ("--conversation-cache-mib", "Parked conversations (MiB)", "memory", 0, 0, 32768,
                               "RAM budget for reusing a conversation after switching away (0 = off)."),
    "conversation_cache_slots": ("--conversation-cache-slots", "Parked conversation slots", "memory", 4, 1, 16,
                                 "How many conversations can be parked at once within the RAM budget."),
    "prompt_batch": ("--prompt-batch", "Prompt batch", "speed", 1024, 128, 4096,
                     "Tokens read together during prefill. Larger batches need more VRAM."),
    "prompt_cache": ("--prompt-cache", "Prompt checkpoints", "speed", 6, 0, 32,
                     "Checkpoints retained within a conversation (0 = off). Uses RAM."),
}


class Qwen4OutputParser(OutputParser):
    def _quoted_think_end(self, i):
        # Qwen4 closes reasoning immediately before the answer, without a newline.
        return False


def template_kwargs(kwargs):
    if kwargs.get("reasoning_effort") in ("medium", "max", "minimal", "none", "disabled"):
        return {**kwargs, "reasoning_effort": {
            "medium": "high", "max": "xhigh", "minimal": "off", "none": "off", "disabled": "off",
        }[kwargs["reasoning_effort"]]}
    return kwargs


def load_runtime(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Invalid strata-poly runtime configuration")
    exe = Path(str(data.get("exe") or "")).expanduser()
    libs = data.get("lib_dirs", [])
    gpu = data.get("gpu", 0)
    if (not exe.is_absolute() or not exe.is_file() or not os.access(exe, os.X_OK)
            or not isinstance(libs, list) or not all(isinstance(p, str) for p in libs)
            or type(gpu) is not int or gpu < 0):
        raise ValueError("Invalid strata-poly executable, libraries or GPU index")
    return {"exe": str(exe), "lib_dirs": [str(Path(p).expanduser()) for p in libs], "gpu": gpu}


def settings(args):
    def int_arg(flag, default):
        return int(args[args.index(flag) + 1]) if flag in args else default

    return {"max_context": int_arg("--max-context", DEFAULT_CONTEXT),
            "basinkv": "--basinkv" in args, "embedded_mtp": "--no-draft" not in args}


def arguments(model, *, context=DEFAULT_CONTEXT, basinkv=False, embedded_mtp=True):
    if context not in CONTEXTS:
        raise ValueError("Unsupported Qwen4 context size")
    if context > DEFAULT_CONTEXT and not basinkv:
        raise ValueError("Select BasinKV for Qwen4 contexts above 256K")
    args = ["--model", str(model), "--max-context", str(context), "--lookup", "0"]
    args += ["--basinkv"] if basinkv else ["--kv", "q8_0"]
    if not embedded_mtp:
        args += ["--no-draft"]
    return args


def make_card(runtime, model, model_id, quant):
    from strata_tokenizer import extract

    model = Path(model).resolve()
    suffix = "-00001-of-00002.gguf"
    if not model.name.endswith(suffix) or not model.is_file():
        raise ValueError("Select Qwen4's first GGUF shard")
    second = model.with_name(model.name.removesuffix(suffix) + "-00002-of-00002.gguf")
    if not second.is_file():
        raise ValueError(f"Missing Qwen4 PLE shard: {second.name}")
    pack = model.parent / "qwen4-pack"
    info = extract(model, pack)
    tok = pack / "tokenizer"
    if info.get("pre") != "qwen4" or not (tok / "chat_template.jinja").is_file():
        raise ValueError("Qwen4 GGUF must contain its tokenizer and chat template")
    return {**runtime, "runtime": RUNTIME, "arch": "qwen4exp", "model_name": model_id,
            "display_name": f"Qwen4-35B-A3B {quant} (PolyStrata)", "cwd": str(model.parent),
            "tokenizer": str(tok), "args": arguments(model), "engine_silence_s": 1800,
            "reasoning_effort": "low", "sampling": {"temperature": 1.0, "top_p": 0.95}}
