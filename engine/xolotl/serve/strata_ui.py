"""serve/strata_ui.py - Backend controller for M-Strata Models, Downloads, and Settings tabs.

Wires `/v1/strata/*` routes cleanly to KeeFerence's multi-model registry (`serve.models` / `serve.hybrid`),
run-config persistence (`serve.runconfig`), GGUF metadata inspection (`tools.gguf_reader`),
speed switches (`strata_control.speed_switches`), and `~/.local/bin/hfdownloader`.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from strata_control import atomic as _atomic_mod
from strata_control import folders as _folders_mod
from strata_control import speed_switches as _speed_switches
from serve import inkling_compat as _inkling
from serve import models as _models
from serve import qwen4 as _qwen4
from serve import runconfig as _runconfig

_ROOT = Path(__file__).resolve().parent.parent          # engine/xolotl
_REPO_ROOT = _ROOT.parent.parent
_CATALOG_PATH = Path(__file__).resolve().with_name("downloads_catalog.json")
_SETTINGS_FILENAME = "keeference-settings.json"

_XQ_ID = "inkling-2-mini-xq"
_XQ_PROFILE = "inkling-xq"
_NATIVE_INKLING = ("strata-inkling-native", "xolotl-inkling-xq", "maya-ik2")
# Inkling engines whose DSpark drafter is a separate file: runtime -> (its flag, the config key that keeps the file
# while drafting is switched off on Speed, the file types the engine reads).
_RELOAD_KEYS = ("exe", "args", "parallel", "gpu", "lib_dirs", "env", "cwd")
_INKLING_DRAFTERS = {
    "maya-ik2": ("--draft", "maya_disabled_draft", (".safetensors",)),
    "xolotl-inkling-xq": ("--dspark", "xq_disabled_dspark", (".gguf",)),
}
_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<n>\d{5})-of-(?P<of>\d{5})\.gguf$", re.IGNORECASE)
_MAYA_PROFILE = "inkling-maya"
# Inkling 2's template levels (reasoning_effort): the number it writes into the prompt as "Thinking effort level".
_INKLING_EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh"]
_INKLING_EFFORT_LABELS = ["none (0)", "minimal (0.1)", "low (0.2)", "medium (0.7)", "high (0.9)", "xhigh (0.99)"]


def _inkling_effort_option(cfg: dict) -> dict:
    value = cfg.get("reasoning_effort") or "minimal"
    return {"name": "thinking", "label": "Reasoning effort", "kind": "choice", "choices": _INKLING_EFFORTS,
            "choice_labels": _INKLING_EFFORT_LABELS, "default": "minimal",
            "value": value if value in _INKLING_EFFORTS else "minimal",
            "help": "The template's reasoning_effort when a request (or Pi's thinking level) sends none. "
                    "minimal/low suit agents and code; the model's own default is high (0.9)."}
# maya-ik2 (alesha-pro/maya-inkling-mini) Speed/Memory switches backed by engine environment variables:
# name -> (env key, kind, engine default, tab, label, help, needs the drafter, extra option fields).
_MAYA_ENV_OPTIONS = {
    "kv": ("IK2_KV", "choice", "f16", "memory", "KV cache precision",
           "fp8 halves the cache and is faster deep in a context. Reloads.", False, {"choices": ["fp8", "f16"]}),
    "draft_width": ("IK2_DRAFT_WIDTH", "integer", 5, "speed", "Maximum draft window",
                    "Widest drafter window (2-8 tokens). Reloads.", True, {"min": 2, "max": 8}),
    "draft_adaptive": ("IK2_DRAFT_ADAPT", "boolean", True, "speed", "Adaptive drafting",
                       "Draft only when recent acceptance makes it pay; off drafts every step at the full width. "
                       "Reloads.", True, {}),
    "draft_ctx": ("IK2_DRAFT_CTX", "integer", 0, "speed", "Drafter context window",
                  "Positions the drafter's global layer sees; Full needs ~1 GiB more VRAM at 256K. "
                  "16K accepted fewer tokens on long documents. Reloads.", True,
                  {"choices": [0, 16384, 32768, 65536, 131072], "choice_labels": ["Full", "16K", "32K", "64K", "128K"]}),
    "park_conversations": ("IK2_SLOT_KEEP", "integer", 8, "speed", "Parked conversations",
                           "Conversations of 2K+ tokens kept in host RAM (with the drafter state) when another request "
                           "takes the GPU; 0 turns parking off. Reloads (clears the cache).", False, {"min": 0, "max": 64}),
    "batch_prefill": ("IK2_BATCH_PREFILL", "boolean", False, "speed", "Batched expert prefill",
                      "Experts of a prompt chunk in batches: ~6% faster prompt reading. Reloads.", False, {}),
}


def _maya_env_value(env: dict, key: str, kind: str, default):
    raw = env.get(key)
    if raw is None:
        return default
    try:
        if kind == "boolean":
            return str(raw) != "0"
        if kind == "integer":
            return int(raw)
        return str(raw)
    except ValueError:
        return default
# Native Xolotl Inkling (XQ) Speed-tab switches backed by engine environment variables:
# name -> (env key, kind, engine default, label, help, needs DSpark, extra option fields).
# A value equal to the engine default removes the variable from the config.
_XQ_ENV_OPTIONS = {
    "dspark_window": ("XOLOTL_DSPARK_WINDOW", "integer", 32768, "DSpark context window",
                      "Tokens of history the drafter attends to; 0 = full context (disables conversation parking "
                      "while DSpark is on). Smaller windows draft faster but may accept fewer tokens. Reloads.",
                      True, {"choices": [0, 4096, 8192, 16384, 32768, 65536],
                             "choice_labels": ["Full", "4K", "8K", "16K", "32K", "64K"]}),
    "dspark_tau": ("XOLOTL_DSPARK_TAU", "decimal", 0.35, "DSpark confidence cutoff",
                   "Stop a draft once the drafter's cumulative top-1 confidence falls below this; higher = shorter, "
                   "safer drafts, 0 = always draft to the maximum. Reloads.", True, {"min": 0.0, "max": 1.0}),
    "dspark_sampled": ("XOLOTL_SPEC_SAMPLED", "boolean", True, "DSpark for sampled requests",
                       "Off: DSpark only for greedy (temperature 0) requests; sampled ones use plain decode, which "
                       "keeps logits on the GPU. Output distribution is unchanged either way. Reloads.", True, {}),
    "park_conversations": ("XOLOTL_INKLING_PARK_PREFIXES", "boolean", False, "Conversation parking",
                           "Keep up to two long conversation prefixes in RAM so switching back does not re-read "
                           "the prompt. Reloads (clears the cache).", False, {}),
    "device_logits": ("XOLOTL_INKLING_DEVICE_LOGITS", "boolean", True, "Sample on GPU logits",
                      "Plain decode samples straight from GPU memory instead of a host round trip "
                      "(+3-7% decode, identical tokens). Reloads.", False, {}),
    "attn_even_splits": ("XOLOTL_INKLING_DECATTN_EVEN", "boolean", True, "Balanced attention splits",
                         "Split long-context decode attention so every warp stays busy (+2% at 32K). "
                         "Changes summation order only. Reloads.", False, {}),
    "attn_max_split": ("XOLOTL_INKLING_DECATTN_MAXSPLIT", "integer", 512, "Attention split cap",
                       "Upper bound on decode attention splits. 128 was ~3% faster at 32K but slower at 117K. "
                       "Reloads.", False, {"choices": [128, 256, 512]}),
}


def _xq_env_value(env: dict, key: str, kind: str, default):
    raw = env.get(key)
    if raw is None:
        return default
    try:
        if kind == "boolean":
            return str(raw) != "0"
        return int(raw) if kind == "integer" else float(raw)
    except ValueError:
        return default
_NATIVE_SAMPLING = {
    "temperature": ("Temperature", 1.0, 0.0, 2.0),
    "top_p": ("Top P", 1.0, 1e-9, 1.0),
    "top_k": ("Top K (0 = off)", 0, 0, 64),
    "min_p": ("Min P", 0.0, 0.0, 1.0),
}

PROFILES = [
    {"key": "qwen", "display": "Qwen engine (upstream Strata)", "engine": "strata", "runnable": True},
    {"key": "swift", "display": "Swift engine", "engine": "strata", "runnable": True},
    {"key": "deepseek", "display": "DeepSeek engine", "engine": "deepseek", "runnable": True},
    {"key": "glm53", "display": "GLM-5.3 engine", "engine": "glm53", "runnable": True},
    {"key": "gemma4", "display": "Gemma 4 engine (strata-gemma4-engine)", "engine": "gemma4", "runnable": True},
    {"key": "minimax", "display": "MiniMax engine", "engine": "minimax", "runnable": True},
    {"key": "raon1", "display": "Raon-1 engine", "engine": "raon1", "runnable": True},
    {"key": "flint", "display": "flint engine", "engine": "flint", "runnable": True},
]

_SPEED_ENV_OPTIONS = {
    "speed_tail_skip": ("STRATA_TAIL_SKIP", "decimal", "0", 0.0, 1.0,
                        "Tail-expert skip fraction",
                        "May reduce accuracy: omit trailing experts up to this route weight fraction; 0 disables",
                        0.0),
    "speed_route_resident": ("STRATA_ROUTE_RESIDENT", "decimal", "0", 0.0, 1.0,
                             "Resident-expert route bonus",
                             "May reduce accuracy: add weight bias to experts already in VRAM; 0 disables",
                             0.0),
    "speed_route_prior": ("STRATA_ROUTE_PRIOR", "decimal", "1", 1.0, 2.0,
                          "Residency routing prior",
                          "May reduce accuracy: multiply weight of experts already in VRAM; 1 disables",
                          1.0),
    "speed_resident_mtp": ("STRATA_RESIDENT_MTP", "boolean", "0", None, None,
                           "Draft using VRAM-resident experts only",
                           "May reduce accuracy: skip uncached CPU/disk experts during speculative verification",
                           False),
    "speed_hc_req8": ("STRATA_HC_REQ8", "boolean", "0", None, None,
                      "Higher-compression request INT8",
                      "May reduce accuracy: trade extra quantization speed for tighter tolerances",
                      False),
    "speed_spec_prob": ("STRATA_SPEC_PROB", "decimal", "0", 0.0, 1.0,
                        "Minimum token probability for draft branching",
                        "May reduce accuracy: skip low-probability draft verification branches; 0 disables",
                        0.0),
    "speed_fast_math": ("STRATA_FAST_MATH", "boolean", "0", None, None,
                        "CUDA fast math",
                        "May change numerical accuracy: allow fast-math reductions where supported",
                        False),
}

_SAFE_FOLDER_NAME_RE = re.compile(r"^[^\\/\x00-\x1f]{1,128}$")
_JINJA_RISK_RULES = [
    ("dunder_attr", re.compile(r"__[a-zA-Z0-9_]+__"), "Accesses dunder attribute (for example __class__ or __globals__)."),
    ("builtin_helper", re.compile(r"\b(?:cycler|joiner|namespace|lipsum|range)\b"), "Calls Jinja helper object; inspect arguments."),
    ("bidi_control", re.compile(r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"), "Contains bidirectional text control characters."),
]

_HF_REPO = r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+"
_HF_URL_RE = re.compile(
    rf"https?://huggingface\.co/(?P<repo>{_HF_REPO})(?:/(?:blob|resolve|raw)/(?P<rev>[^/?#\s]+)/(?P<path>[^?#\s]+))?/?(?:[?#].*)?",
    re.IGNORECASE,
)
_HF_URI_RE = re.compile(rf"hf://(?P<repo>{_HF_REPO})(?:@(?P<rev>[^/?#\s]+))?/(?P<path>[^?#\s]+)")


def _default_downloads_root() -> Path:
    return Path.home() / "KeeFerence-data" / "models"


def _hfdownloader_bin() -> str:
    local = Path.home() / ".local" / "bin" / "hfdownloader"
    if local.exists():
        return str(local)
    found = shutil.which("hfdownloader")
    return found or str(local)


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _atomic_mod.replace(tmp, path)


def _get_arg(args: list, flag: str, default=None):
    for i, tok in enumerate(args[:-1]):
        if tok == flag:
            return args[i + 1]
    return default


def _set_arg(args: list[str], flag: str, value: str | None) -> list[str]:
    out: list[str] = []
    i = 0
    replaced = False
    while i < len(args):
        if args[i] == flag:
            if i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
                i += 2
            else:
                i += 1
            if value is not None and not replaced:
                out.extend([flag, str(value)])
                replaced = True
            continue
        out.append(args[i])
        i += 1
    if value is not None and not replaced:
        out.extend([flag, str(value)])
    return out


def _toggle_flag(args: list[str], flag: str, enabled: bool) -> list[str]:
    out = [a for a in args if a != flag]
    if enabled:
        out.append(flag)
    return out


def _profile_for_cfg(cfg: dict) -> str:
    arch = str(cfg.get("arch") or "").lower()
    name = str(cfg.get("model_name") or cfg.get("display_name") or "").lower()
    if cfg.get("runtime") == _qwen4.RUNTIME:
        return _qwen4.RUNTIME
    if cfg.get("runtime") == "xolotl-inkling-xq":
        return _XQ_PROFILE
    if cfg.get("runtime") == "maya-ik2":
        return _MAYA_PROFILE
    if cfg.get("runtime") == "strata-inkling-native":
        return "inkling2-native"
    if cfg.get("runtime") == "inkling-llama":
        return "inkling2"
    if "deepseek" in arch or "deepseek" in name:
        return "deepseek"
    if "glm" in arch or "glm" in name:
        return "glm53"
    if "gemma" in arch or "gemma" in name:
        return "gemma4"
    if "minimax" in arch or "minimax" in name:
        return "minimax"
    if "raon" in arch or "raon" in name:
        return "raon1"
    if "flint" in arch or "flint" in name:
        return "flint"
    if "swift" in name:
        return "swift"
    return "qwen"


def _guess_profile_from_text(text: str) -> str:
    low = text.lower()
    for key, needle in (
        ("deepseek", "deepseek"),
        ("glm53", "glm"),
        ("gemma4", "gemma"),
        ("minimax", "minimax"),
        ("raon1", "raon"),
        ("flint", "flint"),
        ("swift", "swift"),
        ("qwen36", "qwen3.6"),
        ("qwen", "qwen"),
    ):
        if needle in low:
            return key
    return "qwen"


def _arch_for_profile(profile: str) -> str:
    return {
        "deepseek": "deepseek41",
        "glm53": "glm5",
        "gemma4": "gemma4",
        "minimax": "minimax",
        "raon1": "raon1",
        "flint": "flint",
        "swift": "qwen4exp",
        "qwen": "qwen4exp",
        "qwen36": "qwen35moe",
    }.get(profile, "qwen4exp")


def _value_text(value) -> str:
    return ("on" if value else "off") if isinstance(value, bool) else str(value)


def _slug(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-.").lower()
    return cleaned or f"model-{int(time.time())}"


def _os_fact() -> str:
    pretty = ""
    rel_file = Path("/etc/os-release")
    if rel_file.is_file():
        try:
            for line in rel_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("PRETTY_NAME="):
                    val = line.split("=", 1)[1].strip()
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                        val = val[1:-1]
                    pretty = val
                    break
        except OSError:
            pass
    u = platform.uname()
    kernel = f"{u.system} {u.release}".strip() if u.system or u.release else ""
    if pretty and kernel:
        return f"{pretty} ({kernel})"
    return pretty or kernel or platform.platform()


def _probe_gpus() -> list[dict]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[dict] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            mib = int(float(parts[2]))
        except ValueError:
            continue
        gpus.append({"index": idx, "name": parts[1], "mem_bytes": mib * 1024 * 1024})
    return gpus


def _disk_info(folder: Path) -> dict:
    probe = folder
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        du = shutil.disk_usage(probe)
        free_b, total_b = int(du.free), int(du.total)
    except OSError:
        free_b, total_b = 0, 0
    return {"root": str(probe), "folder": str(folder), "free_bytes": free_b, "total_bytes": total_b}


def _scan_template_risks(source: str) -> list[dict]:
    risks: list[dict] = []
    for lineno, line in enumerate(source.splitlines(), start=1):
        for code, pat, msg in _JINJA_RISK_RULES:
            if pat.search(line):
                risks.append({"line": lineno, "end_line": lineno, "code": code, "message": msg})
    return risks


def _read_gguf_chat_template(gguf_path: Path) -> str | None:
    try:
        from tools import gguf_reader
        gf = gguf_reader.GGUFFile(gguf_path)
        tpl = gf.metadata.get("tokenizer.chat_template")
        if isinstance(tpl, str) and tpl.strip():
            return tpl
    except Exception:
        return None
    return None


def _parse_hf_url(url: str) -> tuple[str, str, str | None]:
    """Parse a Hugging Face file URL, hf:// URI, or repository identifier."""
    u = re.sub(r"^hf\s+download\s+(?=hf://)", "", url.strip())
    m = _HF_URI_RE.fullmatch(u) or _HF_URL_RE.fullmatch(u)
    repo = m.group("repo") if m else u
    if re.fullmatch(_HF_REPO, repo) and all(p not in (".", "..") for p in repo.split("/")):
        rev = unquote(m.group("rev") or "main") if m else "main"
        fpath = unquote(m.group("path")) if m and m.group("path") else None
        if fpath is not None and (any(p in ("", ".", "..") for p in fpath.split("/"))
                                  or re.search(r"[\\,\x00-\x1f]", fpath)):
            raise ValueError("Invalid Hugging Face file path.")
        return repo, rev, fpath
    raise ValueError("Use an https://huggingface.co/... link, hf://owner/repo/file.gguf, or owner/repo identifier.")


def _custom_download_source(req: dict) -> tuple[str, str, list[str]]:
    repo, rev, file = _parse_hf_url(str(req.get("url") or ""))
    paths = [file] if file else []
    for url in req.get("extra_urls") or []:
        if isinstance(url, str) and url.strip():
            part_repo, part_rev, part = _parse_hf_url(url)
            if (part_repo, part_rev) != (repo, rev) or not part:
                raise ValueError("All file links must be from the same Hugging Face repository and revision.")
            paths.append(part)
    if any(not path.lower().endswith(".gguf") for path in paths):
        raise ValueError("Only .gguf files can be downloaded from custom links.")
    if req.get("profile") and (repo.lower() == "unsloth/inkling-2-mini-gguf"
                               or any(Path(path).name.lower().startswith("inkling-2-mini-") for path in paths)):
        raise ValueError("Inkling 2 Mini needs an Inkling engine card: use Downloads > Inkling 2 Mini, pick the engine "
                         "and quantization there (or download this link without a card).")
    return repo, rev, list(dict.fromkeys(paths))


class StrataUIController:
    """Serves M-Strata UI routes (`/v1/strata/*`) backed by KeeFerence's registry and hfdownloader."""

    def __init__(self, svc: Any, config_path: str | Path | None = None,
                 *, hfdownloader_bin: str | None = None,
                 calibration_dir: str | Path | None = None):
        self.svc = svc
        self.config_path: str | None = str(config_path) if config_path else None
        self._lock = threading.RLock()
        self._hf_bin = hfdownloader_bin or _hfdownloader_bin()
        self._cal_dir: Path | None = Path(calibration_dir) if calibration_dir else None
        self._gpus_cache: list[dict] | None = None
        self._delete_codes: dict[str, tuple[str, float]] = {}
        self._dl_lock = threading.RLock()
        self._dl_proc: subprocess.Popen | None = None
        self._dl_active: dict | None = None
        self._dl_states: dict[str, dict] = {}
        self._custom_entries: dict[str, dict] = {}
        self._catalog: list[dict] = self._load_catalog()
        try:
            self._draft_layers = json.loads(_CATALOG_PATH.read_text(encoding='utf-8')).get('draft_layers') or {}
        except (OSError, ValueError):
            self._draft_layers = {}
        self._cal_running: str | None = None
        self._cal_cancel = threading.Event()
        self._cal_states: dict[str, dict] = {}
        self._size_cache: dict[str, tuple[float, int]] = {}

    def bind(self, config_path: str | Path | None) -> None:
        self.config_path = str(config_path) if config_path else None

    @property
    def active_config_path(self) -> str | None:
        return self.config_path or getattr(self.svc, "config_path", None)

    @property
    def configs_dir(self) -> Path:
        if self.active_config_path:
            return Path(self.active_config_path).resolve().parent
        cand = _REPO_ROOT / "configs"
        return cand if cand.exists() else _ROOT

    @property
    def settings_path(self) -> Path:
        return self.configs_dir / _SETTINGS_FILENAME

    def _load_catalog(self) -> list[dict]:
        if not _CATALOG_PATH.exists():
            return []
        try:
            data = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        items = data.get("models") if isinstance(data, dict) else None
        return list(items) if isinstance(items, list) else []

    def _load_settings(self) -> dict:
        defaults = {
            "pinned_model": None,
            "downloads_root": str(_default_downloads_root()),
            "default_root": str(_default_downloads_root()),
            "folders_shared": True,
            "folders_network": True,
            "pull_connections": 8,
            "debugging": False,
        }
        p = self.settings_path
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(raw, dict):
                    defaults.update({k: v for k, v in raw.items() if k in defaults})
            except (OSError, ValueError):
                pass
        return defaults

    def _save_settings(self, settings: dict) -> None:
        _atomic_write_json(self.settings_path, settings)

    def _downloads_root(self) -> Path:
        return Path(self._load_settings()["downloads_root"]).expanduser()

    def gpus(self) -> list[dict]:
        if self._gpus_cache is None:
            self._gpus_cache = _probe_gpus()
        return self._gpus_cache

    # ------------------------------------------------------------------ card discovery & helpers
    def _discover_entries(self, force: bool = True) -> list[dict]:
        h = getattr(self.svc, "hybrid", None)
        if h is not None:
            return list(h.models(force=force))
        return list(_models.discover(self.configs_dir))

    def _find_entry(self, name: str) -> dict | None:
        if not name:
            return None
        entries = self._discover_entries(force=True)
        hit = _models.find(entries, name)
        if hit is not None:
            return hit
        for e in entries:
            cfg_p = e.get("config")
            if cfg_p and Path(cfg_p).stem == name:
                return e
            if e.get("display_name") == name:
                return e
        return None

    def _entry_card_name(self, entry: dict) -> str:
        return str(entry.get("id") or Path(entry["config"]).stem)

    @staticmethod
    def _maya_options(cfg: dict) -> list[dict]:
        args = cfg.get("args") or []
        env = cfg.get("env") or {}
        sampling = cfg.get("sampling") or {}
        choices = [16384, 32768, 65536, 131072, 262144, 344064]
        ctx = int(_get_arg(args, "--max-context", 262144))
        if ctx not in choices:
            choices = sorted([*choices, ctx])
        options = [_inkling_effort_option(cfg)]
        options.extend({"name": key, "label": label, "kind": "integer" if type(default) is int else "decimal",
                        "default": default, "value": sampling.get(key, default), "min": lo, "max": hi}
                       for key, (label, default, lo, hi) in _NATIVE_SAMPLING.items())
        options.append({"name": "max_context", "label": "Context length", "kind": "integer", "choices": choices,
                        "choice_labels": [f"{n // 1024}K" for n in choices], "min": min(choices),
                        "max": max(choices), "default": 262144, "value": ctx,
                        "help": "Every expert must stay in VRAM: 256K fits with the drafter, 336K without. Reloads."})
        options.append({"name": "native_prefill_chunk", "label": "Prefill chunk", "kind": "integer", "tab": "speed",
                        "min": 0, "max": 4096, "default": 0, "value": int(_get_arg(args, "--chunk", 0)),
                        "help": "0 leaves the engine default. Affects prompt reading, not decode. Reloads."})
        devices = [d for d in (cfg.get("vision_devices") or []) if isinstance(d, dict) and d.get("id")]
        if devices and (cfg.get("vision") or cfg.get("vision_disabled")):
            current = cfg.get("vision_device") if isinstance(cfg.get("vision"), dict) else "off"
            ids = [str(d["id"]) for d in devices] + ["off"]
            options.append({"name": "vision", "label": "Pictures", "kind": "choice", "choices": ids,
                            "choice_labels": [str(d.get("label") or d["id"]) for d in devices] + ["Off"],
                            "default": ids[0], "value": current if current in ids else ids[0],
                            "help": "Where the image encoder runs. Off frees its memory and refuses pictures. Reloads."})
        drafter = bool(_get_arg(args, "--draft") or cfg.get("maya_disabled_draft"))
        if drafter:
            options.append({"name": "mtp", "label": "DSpark drafting", "kind": "boolean", "tab": "speed",
                            "default": True, "value": bool(_get_arg(args, "--draft")),
                            "help": "The official DSpark drafter: faster code and long contexts, slightly slower "
                                    "free prose. Reloads."})
        for name, (key, kind, default, tab, label, help_text, needs, extra) in _MAYA_ENV_OPTIONS.items():
            if needs and not drafter:
                continue
            opt = {"name": name, "label": label, "kind": kind, "default": default,
                   "value": _maya_env_value(env, key, kind, default), "help": help_text, **extra}
            if tab != "memory":
                opt["tab"] = tab
            options.append(opt)
        return options

    def _apply_maya_options(self, cfg: dict, values: dict) -> dict:
        spec = {item["name"]: item for item in self._maya_options(cfg)}
        out = dict(cfg)
        args = list(cfg.get("args") or [])
        sampling = dict(cfg.get("sampling") or {})
        env = dict(cfg.get("env") or {})
        for key, value in values.items():
            if key not in spec:
                raise ValueError(f"Unsupported maya-ik2 option: {key}")
            opt = spec[key]
            if (opt["kind"] == "integer" and type(value) is not int
                    or opt["kind"] == "boolean" and type(value) is not bool
                    or "choices" in opt and value not in opt["choices"]
                    or "min" in opt and (type(value) not in (int, float)
                                         or not opt["min"] <= value <= opt["max"])):
                raise ValueError(f"Invalid value for {opt['label']}")
            if key in _NATIVE_SAMPLING:
                sampling[key] = value
            elif key == "thinking":
                out["reasoning_effort"] = value
            elif key == "max_context":
                args = _set_arg(args, "--max-context", value)
            elif key == "native_prefill_chunk":
                args = _set_arg(args, "--chunk", value or None)
            elif key == "vision":
                base = dict(out.get("vision") or out.get("vision_disabled") or {})
                env.pop("GGML_VK_VISIBLE_DEVICES", None)
                if value == "off":
                    if isinstance(out.get("vision"), dict):
                        out["vision_disabled"] = out.pop("vision")
                    out.pop("vision_device", None)
                else:
                    dev = next(d for d in cfg["vision_devices"] if str(d["id"]) == value)
                    vis = {k: v for k, v in base.items() if k not in ("exe", "gpu", "cuda_device", "max_tokens")}
                    vis.update(exe=dev["exe"], gpu=bool(dev.get("gpu")))
                    if dev.get("gpu"):
                        vis["max_tokens"] = int(dev.get("max_tokens") or 1024)
                    if dev.get("cuda_device") is not None:
                        vis["cuda_device"] = int(dev["cuda_device"])
                    if dev.get("vk_device") is not None:   # Vulkan picks its card by index; the CUDA engine ignores it
                        env["GGML_VK_VISIBLE_DEVICES"] = str(dev["vk_device"])
                    out["vision"] = vis
                    out["vision_device"] = value
                    out.pop("vision_disabled", None)
            elif key == "mtp":
                drafter = _get_arg(args, "--draft") or out.get("maya_disabled_draft")
                if value:
                    if not drafter or not (Path(cfg.get("cwd") or ".") / drafter).is_file():
                        raise ValueError("The configured drafter file is missing")
                    args = _set_arg(args, "--draft", drafter)
                    out.pop("maya_disabled_draft", None)
                elif drafter:
                    out["maya_disabled_draft"] = drafter
                    args = _set_arg(args, "--draft", None)
            else:
                env_key, kind, default = _MAYA_ENV_OPTIONS[key][:3]
                if value == default:
                    env.pop(env_key, None)
                elif kind == "boolean":
                    env[env_key] = "1" if value else "0"
                else:
                    env[env_key] = str(value)
        return {**out, "args": args, "sampling": sampling, "env": env}

    @staticmethod
    def _native_inkling_options(cfg: dict) -> list[dict]:
        if cfg.get("runtime") == "maya-ik2":
            return StrataUIController._maya_options(cfg)
        xq = cfg.get("runtime") == "xolotl-inkling-xq"
        args = cfg.get("args") or []
        sampling = cfg.get("sampling") or {}
        choices = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]
        current_ctx = int(_get_arg(args, "--context" if xq else "--max-context", 262144))
        if current_ctx not in choices:
            choices = sorted([*choices, current_ctx])
        options = [_inkling_effort_option(cfg)]
        options.extend({"name": key, "label": label, "kind": "integer" if type(default) is int else "decimal",
                        "default": default, "value": sampling.get(key, default), "min": lo, "max": hi}
                       for key, (label, default, lo, hi) in _NATIVE_SAMPLING.items())
        options.extend([
            {"name": "max_context", "label": "Context length", "kind": "integer", "choices": choices,
             "choice_labels": [f"{n // 1024}K" if n % 1024 == 0 else str(n) for n in choices],
             "min": min(choices), "max": max(choices), "default": 262144, "value": current_ctx,
             "help": "Changing this reloads the model; large contexts may require more VRAM"},
            {"name": "kv", "label": "KV cache precision", "kind": "choice",
             "choices": ["f16", "q8_0", "k8v4"] if xq else ["auto", "fp16", "fp8", "k8v8", "k8v4"],
             "default": "k8v4", "value": _get_arg(args, "--kv-type" if xq else "--kv", "f16" if xq else "auto"),
             "help": "Changing this reloads the model"},
        ])
        env = cfg.get("env") or {}
        chunk = int(_get_arg(args, "--ubatch" if xq else "--chunk", 0))
        options.append({"name": "native_prefill_chunk", "label": "Prefill chunk", "kind": "integer", "tab": "speed",
                        "min": 0, "max": 4096, "default": 0, "value": chunk,
                        "help": "0 leaves the engine default. Affects prompt reading, not decode. Reloads."})
        if xq and (_get_arg(args, "--dspark") or cfg.get("xq_disabled_dspark")):
            options.extend([
                {"name": "mtp", "label": "DSpark drafting", "kind": "boolean", "tab": "speed",
                 "default": True, "value": bool(_get_arg(args, "--dspark")),
                 "help": "Enable the installed DSpark draft model; changing this reloads"},
                {"name": "dspark_adaptive", "label": "Adaptive DSpark", "kind": "boolean", "tab": "speed",
                 "default": False, "value": str(env.get("XOLOTL_DSPARK_ADAPT", "0")) == "1",
                 "help": "Use plain decode when drafting is estimated to be slower; benchmark before adopting"},
                {"name": "dspark_max", "label": "Maximum draft tokens", "kind": "integer", "tab": "speed",
                 "min": 1, "max": 7, "default": 7, "value": int(env.get("XOLOTL_DSPARK_MAXD", 7)),
                 "help": "Draft depth per step; a lower depth can help at long context. Reloads."},
            ])
        if xq:
            has_dspark = bool(_get_arg(args, "--dspark") or cfg.get("xq_disabled_dspark"))
            for name, (key, kind, default, label, help_text, needs_dspark, extra) in _XQ_ENV_OPTIONS.items():
                if needs_dspark and not has_dspark:
                    continue
                value = _xq_env_value(env, key, kind, default)
                options.append({"name": name, "label": label, "kind": kind, "tab": "speed", "default": default,
                                "value": value, "help": help_text, **extra})
        return options

    def _apply_native_inkling_options(self, cfg: dict, values: dict) -> dict:
        if cfg.get("runtime") == "maya-ik2":
            return self._apply_maya_options(cfg, values)
        xq = cfg.get("runtime") == "xolotl-inkling-xq"
        spec = {item["name"]: item for item in self._native_inkling_options(cfg)}
        out = dict(cfg)
        args = list(cfg.get("args") or [])
        sampling = dict(cfg.get("sampling") or {})
        env = dict(cfg.get("env") or {})
        for key, value in values.items():
            if key not in spec:
                raise ValueError(f"Unsupported native Inkling option: {key}")
            opt = spec[key]
            if (opt["kind"] == "integer" and type(value) is not int
                    or opt["kind"] == "boolean" and type(value) is not bool
                    or "choices" in opt and value not in opt["choices"]
                    or "min" in opt and (type(value) not in (int, float)
                                         or not opt["min"] <= value <= opt["max"])):
                raise ValueError(f"Invalid value for {opt['label']}")
            if key in _NATIVE_SAMPLING:
                sampling[key] = value
            elif key == "thinking":
                out["reasoning_effort"] = value
            elif key == "max_context":
                args = _set_arg(args, "--context" if xq else "--max-context", value)
            elif key == "kv":
                args = _set_arg(args, "--kv-type" if xq else "--kv", value)
            elif key == "native_prefill_chunk":
                args = _set_arg(args, "--ubatch" if xq else "--chunk", value or None)
            elif key == "dspark_adaptive":
                if value:
                    env["XOLOTL_DSPARK_ADAPT"] = "1"
                else:
                    env.pop("XOLOTL_DSPARK_ADAPT", None)
            elif key == "dspark_max":
                if value != 7:
                    env["XOLOTL_DSPARK_MAXD"] = str(value)
                else:
                    env.pop("XOLOTL_DSPARK_MAXD", None)
            elif key in _XQ_ENV_OPTIONS:
                env_key, kind, default = _XQ_ENV_OPTIONS[key][:3]
                if value == default:
                    env.pop(env_key, None)
                elif kind == "boolean":
                    env[env_key] = "1" if value else "0"
                else:
                    env[env_key] = str(value)
            elif key == "mtp":
                drafter = _get_arg(args, "--dspark") or out.get("xq_disabled_dspark")
                if value:
                    if not drafter or not (Path(cfg.get("cwd") or ".") / drafter).is_file():
                        raise ValueError("The configured DSpark file is missing")
                    args = _set_arg(args, "--dspark", drafter)
                    out.pop("xq_disabled_dspark", None)
                elif drafter:
                    out["xq_disabled_dspark"] = drafter
                    args = _set_arg(args, "--dspark", None)
        return {**out, "args": args, "sampling": sampling, "env": env}

    def _build_card_options(self, cfg: dict, entry: dict) -> list[dict]:
        if cfg.get("runtime") in _NATIVE_INKLING:
            return self._native_inkling_options(cfg)
        if cfg.get("runtime") == "inkling-llama":
            return _inkling.options(cfg)
        if cfg.get("runtime") == _qwen4.RUNTIME:
            vals = _qwen4.settings(cfg["args"])
            sampling = cfg.get("sampling") or {}
            args = cfg["args"]
            options = [
                {"name": "max_context", "label": "Context length", "kind": "integer", "tab": "memory",
                 "choices": list(_qwen4.CONTEXTS), "choice_labels": ["32K", "64K", "128K", "256K", "512K", "1M"],
                 "min": min(_qwen4.CONTEXTS), "max": max(_qwen4.CONTEXTS), "value": vals["max_context"],
                 "default": _qwen4.DEFAULT_CONTEXT, "help": "Above 256K requires BasinKV. Reloads."},
                {"name": "kv", "label": "KV cache precision", "kind": "choice", "tab": "memory",
                 "choices": list(_qwen4.KV_FORMATS), "default": "q8_0",
                 "value": _get_arg(args, "--kv") or cfg.get("qwen4_kv", "q8_0"),
                 "help": "Used with BasinKV off. FP16 uses more VRAM; Q4 saves more at lower precision."},
                {"name": "basinkv", "label": "BasinKV (host RAM)", "kind": "boolean", "tab": "memory",
                 "value": vals["basinkv"], "default": False, "help": "Sparse attention cache in host RAM. Reloads."},
                {"name": "embedded_mtp", "label": "Embedded MTP", "kind": "boolean", "tab": "speed",
                 "value": vals["embedded_mtp"], "default": True, "help": "Use the draft layer in the first GGUF shard. Reloads."},
                {"name": "thinking", "label": "Reasoning effort", "kind": "choice", "tab": "generation",
                 "choices": ["off", "low", "high", "xhigh"], "value": cfg.get("reasoning_effort", "low"),
                 "default": "low", "help": "Reasoning level used unless the request supplies one."},
                {"name": "parallel", "label": "Parallel requests", "kind": "integer", "tab": "speed",
                 "min": 1, "max": 8, "default": 1, "value": int(cfg.get("parallel") or 1),
                 "help": "Requests decoded together (--batch). 4 lets a short request answer while another reads a long prompt; "
                         "uses ~0.35 GiB VRAM per slot. Calibration needs 1. Reloads."},
                {"name": "answer_minutes", "label": "Engine silence timeout (minutes)", "kind": "integer", "tab": "generation",
                 "min": 0, "max": 120, "default": 30, "value": int(cfg.get("engine_silence_s", 1800)) // 60,
                 "help": "Stop after this many minutes without progress from the engine (0 disables)."},
            ]
            for name, (label, default, lo, hi, help_text) in _qwen4.SAMPLING.items():
                options.append({"name": name, "label": label, "kind": "integer" if name == "top_k" else "decimal",
                                "tab": "generation", "min": lo, "max": hi, "default": default,
                                "value": sampling.get(name, default), "help": help_text})
            for name, (flag, label, tab, default, lo, hi, help_text) in _qwen4.TUNING.items():
                options.append({"name": name, "label": label, "tab": tab, "kind": "integer", "default": default,
                                "min": lo, "max": hi, "value": int(_get_arg(args, flag, default)), "help": help_text})
            return options
        args = [str(x) for x in (cfg.get("args") or [])]
        sampling = cfg.get("sampling") if isinstance(cfg.get("sampling"), dict) else {}
        env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}

        def _int_arg(flag: str, fallback):
            raw = _get_arg(args, flag)
            if raw is None:
                return fallback
            if str(raw) == "auto":
                return "auto"
            try:
                return int(raw)
            except ValueError:
                return fallback

        def _float_arg(flag: str, fallback: float) -> float:
            raw = _get_arg(args, flag)
            if raw is None:
                return fallback
            try:
                return float(raw)
            except ValueError:
                return fallback

        max_ctx = _int_arg("--max-context", 32768)
        if isinstance(max_ctx, str):
            max_ctx = 32768
        kv_val = str(_get_arg(args, "--kv", "int8") or "int8")
        kv_res = _int_arg("--kv-resident", 0)
        if isinstance(kv_res, str):
            kv_res = 0
        expert_cache = _int_arg("--expert-cache", "auto")
        prefill = _int_arg("--prefill", "auto")
        raw_low_ram = _get_arg(args, "--low-ram")
        if "--resident-experts" in args:
            low_ram = "resident"
        elif "--mmap-experts" in args:
            low_ram = "mmap"
        elif cfg.get("ui_low_ram") == "off":
            low_ram = "off"
        elif raw_low_ram:
            low_ram = str(raw_low_ram)
        else:
            low_ram = "auto"
        vram_res = _int_arg("--vram-reserve-mib", 0)
        if isinstance(vram_res, str):
            vram_res = 0

        gpu_cfg = cfg.get("gpu")
        if cfg.get("gpus_asked") and isinstance(gpu_cfg, list) and gpu_cfg:
            gpus_val = ",".join(str(x) for x in gpu_cfg)
        elif cfg.get("gpus_asked") and isinstance(gpu_cfg, int):
            gpus_val = str(gpu_cfg)
        elif isinstance(cfg.get("gpus_asked"), str) and cfg["gpus_asked"]:
            gpus_val = cfg["gpus_asked"]
        else:
            gpus_val = "auto"

        vision_val = "off"
        if isinstance(cfg.get("vision"), dict):
            vision_val = "gpu" if cfg["vision"].get("gpu") else "cpu"
        elif cfg.get("ui_vision_device") in ("cpu", "gpu", "off"):
            vision_val = cfg["ui_vision_device"]
        elif cfg.get("vision") in ("cpu", "gpu", "off"):
            vision_val = cfg["vision"]
        elif "--vision-cpu" in args:
            vision_val = "cpu"
        elif "--vision" in args or cfg.get("vision") is True:
            vision_val = "gpu"

        mtp_enabled = cfg.get("mtp") is not False and ("--mtp" in args or bool(entry.get("mtp")))
        spec_val = _int_arg("--spec", 4)
        spec_min_p = _float_arg("--spec-min-p", 0.5)

        silence_s = cfg.get("engine_silence_s", 300)
        answer_min = max(0, min(120, round(float(silence_s) / 60.0))) if silence_s is not None else 5

        opts: list[dict] = [
            # --- Generation ---
            {"name": "thinking", "kind": "choice", "label": "Thinking",
             "help": "Default reasoning effort when a request names none",
             "choices": ["none", "low", "medium", "high"],
             "default": "high", "value": str(cfg.get("reasoning_effort") or "high")},
            {"name": "temperature", "kind": "decimal", "label": "Temperature",
             "help": "Default sampling temperature when a request sends none",
             "min": 0.0, "max": 2.0, "default": 1.0,
             "value": float(sampling.get("temperature", 1.0))},
            {"name": "top_p", "kind": "decimal", "label": "Top P",
             "help": "Nucleus sampling threshold when a request sends none",
             "min": 1e-9, "max": 1.0, "default": 0.95,
             "value": float(sampling.get("top_p", 0.95))},
            {"name": "top_k", "kind": "integer", "label": "Top K",
             "help": "Top-K vocabulary cap when a request sends none",
             "min": 1, "max": 64, "default": 20,
             "value": int(sampling.get("top_k", 20))},
            {"name": "min_p", "kind": "decimal", "label": "Min P",
             "help": "Minimum probability floor relative to the top token",
             "min": 0.0, "max": 1.0, "default": 0.0,
             "value": float(sampling.get("min_p", 0.0))},
            {"name": "vision", "kind": "choice", "label": "Pictures",
             "help": "Read pictures with the vision encoder (GPU, CPU, or off)",
             "choices": ["gpu", "cpu", "off"],
             "default": "off", "value": vision_val},
            {"name": "answer_minutes", "kind": "integer", "label": "Longest answer (minutes)",
             "help": "End a stalled generation after this many minutes of silence (0 disables)",
             "min": 0, "max": 120, "default": 5, "value": answer_min},
            {"name": "hot", "kind": "boolean", "label": "Keep loaded (hot)",
             "help": "Keep the model loaded in VRAM instead of idling out",
             "default": False, "value": cfg.get("idle_unload_s") in (0, None)},

            # --- Memory & GPU ---
            {"name": "max_context", "kind": "integer", "label": "Context length",
             "help": "Tokens of context the engine allocates",
             "min": 1, "max": 1048576, "default": 32768, "value": max_ctx,
             "choices": [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576],
             "choice_labels": ["4K", "8K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"]},
            {"name": "kv", "kind": "choice", "label": "KV cache precision",
             "help": "Attention cache format (fp16 preserves precision; int8/q4_0/k8v4 save VRAM)",
             "choices": ["fp16", "int8", "q4_0", "k8v4"],
             "default": "int8", "value": kv_val},
            {"name": "kv_resident", "kind": "integer", "label": "KV streaming",
             "help": "Attention-cache tokens kept in VRAM (Off: all in VRAM); at most context",
             "min": 0, "max": 1048576, "default": 0, "value": kv_res, "at_most": "max_context",
             "choices": [0, 4096, 8192, 16384, 32768, 65536, 131072, 262144],
             "choice_labels": ["Off", "4K", "8K", "16K", "32K", "64K", "128K", "256K"]},
            {"name": "kv_grow", "kind": "boolean", "label": "Grow the KV cache",
             "help": "Grow attention cache on demand instead of reserving full context at start",
             "default": False, "value": "--kv-grow" in args},
            {"name": "expert_cache", "kind": "integer_or_auto", "label": "Expert cache",
             "help": "Expert blobs kept in VRAM, or auto to fill available memory",
             "min": 0, "max": 24576, "default": "auto", "value": expert_cache},
            {"name": "prefill", "kind": "integer_or_auto", "label": "Prompt chunk",
             "help": "Prompt tokens processed per batch, or auto for largest that fits",
             "min": 1, "max": 32768, "default": "auto", "value": prefill},
            {"name": "low_ram", "kind": "choice", "label": "Low-RAM mode",
             "help": "How experts not on GPU are read from disk/RAM",
             "choices": ["auto", "on", "resident", "mmap", "off"],
             "default": "auto", "value": low_ram},
            {"name": "vram_reserve", "kind": "integer", "label": "VRAM kept free",
             "help": "MiB of VRAM left free for other programs",
             "min": 0, "max": 65536, "default": 0, "value": vram_res,
             "choices": [0, 512, 700, 1024, 1536, 2048, 3072, 4096, 6144, 8192],
             "choice_labels": ["Off", "512 MiB", "700 MiB", "1 GiB", "1.5 GiB", "2 GiB", "3 GiB", "4 GiB", "6 GiB", "8 GiB"]},
            {"name": "gpus", "kind": "devices", "label": "GPUs",
             "help": "Graphics cards this model runs on (auto: default)",
             "min": 1, "max": 16, "default": "auto", "value": gpus_val},

            # --- Speed ---
            {"name": "mtp", "kind": "boolean", "label": "MTP draft layer",
             "help": "Guess tokens ahead with the model's draft layer",
             "default": True, "value": mtp_enabled},
            {"name": "spec", "kind": "integer", "label": "Draft window",
             "help": "Tokens proposed per verification step (2-8)",
             "min": 2, "max": 8, "default": 4, "value": int(spec_val) if not isinstance(spec_val, str) else 4},
            {"name": "spec_min_p", "kind": "decimal", "label": "Draft confidence",
             "help": "Minimum draft probability to extend the speculative window (0-1)",
             "min": 0.0, "max": 1.0, "default": 0.5, "value": spec_min_p},
        ]

        # Accuracy-neutral speed switches from strata_control.speed_switches
        for sw in _speed_switches.app_switches():
            default_bool = sw.default == "on"
            opts.append({
                "name": f"switch_{sw.id}",
                "kind": "boolean",
                "label": sw.label,
                "help": sw.effect,
                "default": default_bool,
                "value": _speed_switches.is_on(env, sw),
                "accuracy_tradeoff": False,
            })

        # Accuracy-tradeoff speed controls shown inside the Speed tab disclosure
        for opt_name, (env_key, kind, _dflt_s, lo, hi, label, help_text, acc_default) in _SPEED_ENV_OPTIONS.items():
            raw_env = env.get(env_key)
            if kind == "boolean":
                val: Any = str(raw_env or "") in ("1", "true", "on") if raw_env is not None else acc_default
            else:
                try:
                    val = float(raw_env) if raw_env is not None else acc_default
                except ValueError:
                    val = acc_default
            item: dict[str, Any] = {
                "name": opt_name,
                "kind": kind,
                "label": label,
                "help": help_text,
                "default": acc_default,
                "value": val,
                "accuracy_tradeoff": True,
                "accuracy_default": acc_default,
            }
            if lo is not None:
                item["min"] = lo
                item["max"] = hi
            if opt_name == "speed_yoco_keep":
                item["at_most"] = "max_context"
            opts.append(item)

        return opts

    def _calibration_dirs(self) -> list[Path]:
        if self._cal_dir is not None:
            return [self._cal_dir] if self._cal_dir.is_dir() else []
        candidates = [
            self.configs_dir / "calibration",
            Path.home() / "m-strata-next-output" / "data-production" / "state" / "calibration",
        ]
        return [d for d in candidates if d.is_dir()]

    def _calibration_profiles(self) -> dict[str, str]:
        if self._cal_dir is not None:
            return {}
        cards_dir = Path.home() / "m-strata-next-output" / "data-production" / "state" / "cards"
        if not cards_dir.is_dir():
            return {}
        out: dict[str, str] = {}
        for p in sorted(cards_dir.glob("*.json")):
            try:
                raw = json.loads(p.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw, dict):
                continue
            cname = str(raw.get("name") or "").strip()
            prof = str(raw.get("profile") or "").strip()
            if cname and prof:
                out[cname.lower()] = prof
                out[_slug(cname)] = prof
        return out

    def _load_calibrations(self) -> tuple[dict[str, dict], list[dict]]:
        by_key: dict[str, dict] = {}
        unique: list[dict] = []
        seen_cards: set[str] = set()
        profiles_map = self._calibration_profiles()

        for cdir in self._calibration_dirs():
            histories: dict[str, list[dict]] = {}
            for hp in sorted(cdir.glob("benchmark-*.history.json")):
                try:
                    hlist = json.loads(hp.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    continue
                if not isinstance(hlist, list):
                    continue
                for row in hlist:
                    if not isinstance(row, dict):
                        continue
                    res = row.get("result") if isinstance(row.get("result"), dict) else {}
                    rcard = str(res.get("card") or row.get("card") or "").strip()
                    if not rcard:
                        values_obj = row.get("values") if isinstance(row.get("values"), dict) else {}
                        if len(values_obj) == 1:
                            rcard = next(iter(values_obj.keys()))
                    if not rcard:
                        continue
                    histories.setdefault(rcard.lower(), []).append({
                        "id": str(row.get("id") or ""),
                        "label": str(row.get("label") or "Calibration"),
                        "date": row.get("date"),
                        "before": row.get("before"),
                        "after": row.get("after"),
                        "settings": res.get("args") if isinstance(res.get("args"), list) else row.get("settings"),
                        "reason": row.get("reason"),
                        "applicable": bool(row.get("applicable", False)),
                    })

            for cp in sorted(cdir.glob("*.json"), key=lambda p: (not p.name.startswith("keeference-"), p.name)):
                if cp.name.endswith(".history.json"):
                    continue
                try:
                    raw = json.loads(cp.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    continue
                if not isinstance(raw, dict):
                    continue
                if not any(k in raw for k in ("baseline_tok_s", "best_tok_s", "error", "before", "after")):
                    continue
                card_name = str(raw.get("card") or cp.stem).strip()
                if not card_name:
                    continue
                norm = card_name.lower()
                slug = _slug(card_name)
                if norm in seen_cards:
                    continue
                seen_cards.add(norm)

                profile = (
                    str(raw.get("profile") or "").strip()
                    or profiles_map.get(norm)
                    or profiles_map.get(slug)
                    or _guess_profile_from_text(card_name)
                )
                hist = histories.get(norm) or histories.get(slug) or []
                cal_obj: dict[str, Any] = {
                    "state": "fresh" if not raw.get("error") else "stale",
                    "first_start": False,
                    "running": None,
                    "before": float(raw["baseline_tok_s"]) if isinstance(raw.get("baseline_tok_s"), (int, float)) else (
                        float(raw["before"]) if isinstance(raw.get("before"), (int, float)) else None
                    ),
                    "after": float(raw["best_tok_s"]) if isinstance(raw.get("best_tok_s"), (int, float)) else (
                        float(raw["after"]) if isinstance(raw.get("after"), (int, float)) else None
                    ),
                    "date": raw.get("date"),
                    "args": [str(x) for x in (raw.get("args") or [])],
                    "auto": bool(raw.get("auto_recalibrate", False)),
                    "error": raw.get("error"),
                    "experiment": raw.get("experiment") or ({"history": hist} if hist else None),
                    "report": raw.get("report"),
                    "latest_attempt": raw.get("latest_attempt"),
                }
                rec = {"card": card_name, "profile": profile, "calibration": cal_obj,
                       "identity": raw.get("identity")}
                by_key[norm] = rec
                by_key[slug] = rec
                unique.append(rec)
        return by_key, unique

    def _match_calibration(self, name: str, entry: dict, cfg: dict, by_key: dict[str, dict]) -> dict | None:
        if isinstance(cfg.get("calibration"), dict):
            return cfg["calibration"]
        candidates = [name, entry.get("display_name"), cfg.get("model_name")]
        gguf = entry.get("path")
        if gguf:
            stem = Path(str(gguf)).stem
            candidates.append(stem)
            candidates.append(re.sub(r"-\d+-of-\d+$", "", stem))
        for cand in candidates:
            if not cand:
                continue
            s = str(cand).strip()
            rec = by_key.get(s.lower()) or by_key.get(_slug(s))
            if rec is not None:
                if rec.get("identity"):
                    from serve.live_calibration import identity
                    if rec["identity"] != identity(cfg):
                        return {**rec, "calibration": {**rec["calibration"], "state": "settings_changed"}}
                return rec
        return None

    @staticmethod
    def _cfg_path(cfg: dict, value) -> Path | None:
        """A path from a card's config as the engine reads it: relative ones from the card's cwd."""
        if not value or not isinstance(value, str):
            return None
        p = Path(value).expanduser()
        return p if p.is_absolute() else Path(cfg.get("cwd") or ".") / p

    def _draft_view(self, cfg: dict, args: list[str], gguf_path) -> dict | None:
        """The card's draft layer for the Files tab: where it is, whether the engine uses it now."""
        runtime = cfg.get("runtime")
        if runtime == _qwen4.RUNTIME:
            model = self._cfg_path(cfg, gguf_path)
            in_file = False
            if model is not None:
                try:
                    in_file = bool(_models._gguf(model)["mtp"])
                except (OSError, ValueError, KeyError):
                    pass
            return {"kind": "inside", "path": str(model) if model else None, "in_file": in_file,
                    "enabled": in_file and "--no-draft" not in args}
        if runtime in _INKLING_DRAFTERS:
            flag, off_key, suffixes = _INKLING_DRAFTERS[runtime]
            on = _get_arg(args, flag)
            path = self._cfg_path(cfg, on or cfg.get(off_key))
            return {"kind": "file", "path": str(path) if path else None, "in_file": False,
                    "label": "DSpark drafter", "enabled": bool(on), "exists": bool(path and path.is_file()),
                    "suffixes": list(suffixes)}
        if runtime in ("strata-inkling-native", _inkling.RUNTIME):
            return None                     # no separate drafter file to point these engines at
        mtp_arg = _get_arg(args, "--mtp")
        if _profile_for_cfg(cfg) == "qwen36" or (mtp_arg and mtp_arg == gguf_path):
            return {"kind": "inside", "path": mtp_arg, "in_file": bool(mtp_arg)}
        if mtp_arg and Path(mtp_arg).suffix.lower() == ".gguf":
            return {"kind": "file", "path": str(mtp_arg), "in_file": False}
        return {"kind": "folder", "path": str(mtp_arg) if mtp_arg else None, "in_file": False}

    def _path_bytes(self, path: Path) -> int | None:
        """A file's size, or a folder's (a pack, an MTP runtime): None when it is not there."""
        try:
            st = path.stat()
        except OSError:
            return None
        if not path.is_dir():
            return int(st.st_size)
        key = str(path)
        cache = self._size_cache
        hit = cache.get(key)
        if hit and time.monotonic() - hit[0] < 60:
            return hit[1]
        total, seen, stack = 0, 0, [path]
        while stack and seen < 20000:
            try:
                with os.scandir(stack.pop()) as it:
                    for item in it:
                        seen += 1
                        if item.is_dir(follow_symlinks=False):
                            stack.append(Path(item.path))
                        elif item.is_file(follow_symlinks=False):
                            total += item.stat(follow_symlinks=False).st_size
            except OSError:
                continue
        cache[key] = (time.monotonic(), total)
        return total

    def _card_files(self, cfg: dict, args: list[str], draft: dict | None) -> list[dict]:
        """The files a card runs on and their sizes on disk: the model (every shard), its pack, Vision, the drafter."""
        rows: list[dict] = []
        seen: set[str] = set()

        def add(role: str, label: str, path: Path | None, shards: list[Path] | None = None) -> None:
            if path is None or str(path) in seen:
                return
            seen.add(str(path))
            parts = shards or [path]
            sizes = [self._path_bytes(p) for p in parts]
            have = [s for s in sizes if s is not None]
            rows.append({"role": role, "label": label, "path": str(path),
                         "name": path.name + (f" (+{len(parts) - 1} more parts)" if len(parts) > 1 else ""),
                         "bytes": sum(have) if have else None, "exists": len(have) == len(parts)})

        model = self._cfg_path(cfg, _get_arg(args, "--model") or _get_arg(args, "--native"))
        if model is not None:
            shards = None
            m = _SHARD_RE.match(model.name)
            if m:
                found = sorted(model.parent.glob(f"{m.group('stem')}-?????-of-{m.group('of')}.gguf"))
                shards = found or None
            add("model", "Model", model, shards)
        add("pack", "Prepared pack", self._cfg_path(cfg, _get_arg(args, "--pack")))
        vision = cfg.get("vision") if isinstance(cfg.get("vision"), dict) else cfg.get("vision_disabled")
        projector = (vision.get("mmproj") if isinstance(vision, dict) else None) or _get_arg(args, "--mmproj") \
            or cfg.get("inkling_mmproj")
        add("vision", "Vision", self._cfg_path(cfg, projector))
        if draft and draft.get("kind") != "inside" and draft.get("path"):
            add("draft", draft.get("label") or "MTP draft layer", Path(draft["path"]))
        return rows

    def _card_view(self, entry: dict, *, running_id: str | None, switching_key: str | None,
                   pinned_name: str | None, cal_by_key: dict[str, dict] | None = None,
                   matched_cal_cards: set[str] | None = None) -> dict:
        cfg_path = Path(entry["config"])
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            cfg = {}
        args = [str(x) for x in (cfg.get("args") or [])]
        name = self._entry_card_name(entry)

        if switching_key and str(cfg_path.resolve()) == switching_key:
            state = "starting"
        elif entry.get("current") and self.svc.loaded():
            state = "running"
        else:
            state = "stopped"

        pack_or_model = _get_arg(args, "--pack") or _get_arg(args, "--model") or _get_arg(args, "--native") or cfg.get("tokenizer")
        gguf_path = entry.get("path") or _get_arg(args, "--native") or _get_arg(args, "--model")
        folder_str = str(Path(gguf_path).parent if gguf_path else (pack_or_model or self.configs_dir))
        file_stem = Path(gguf_path).stem if gguf_path and str(gguf_path).lower().endswith(".gguf") else None

        profile = _profile_for_cfg(cfg)
        draft = self._draft_view(cfg, args, gguf_path)

        cal_obj = None
        if cal_by_key is not None:
            matched = self._match_calibration(name, entry, cfg, cal_by_key)
            if isinstance(matched, dict) and "calibration" in matched:
                cal_obj = dict(matched["calibration"])
                if "auto_recalibrate" in cfg:
                    cal_obj["auto"] = bool(cfg["auto_recalibrate"])
                if matched_cal_cards is not None:
                    matched_cal_cards.add(str(matched["card"]).lower())
            elif isinstance(matched, dict):
                cal_obj = matched
        elif isinstance(cfg.get("calibration"), dict):
            cal_obj = cfg["calibration"]

        if cal_obj is None:
            cal_obj = {
                "state": "missing",
                "first_start": False,
                "running": None,
                "before": None,
                "after": None,
                "date": None,
                "args": [],
                "auto": bool(cfg.get("auto_recalibrate", False)),
                "error": None,
                "experiment": None,
                "report": None,
            }
        cal_obj = {**cal_obj, **self._calibration_capability(cfg)}

        with self._lock:
            live_cal = self._cal_states.get(name)
            if live_cal is not None:
                cal_obj = {**cal_obj, **json.loads(json.dumps(live_cal))}
            if self._cal_running == name:
                state = "calibrating"

        return {
            "name": name,
            "display_name": entry.get("display_name") or name,
            "config": str(cfg_path),
            "profile": profile,
            "state": state,
            "pinned": name == pinned_name,
            "page_card": True,
            "folder": folder_str,
            "file": file_stem,
            "draft": draft,
            "files": self._card_files(cfg, args, draft),
            "error": entry.get("problem") or "",
            "calibration": cal_obj,
            "options": self._build_card_options(cfg, entry),
            "reload_pending": self._reload_pending(cfg, entry, state),
        }

    def _vision_config(self, cfg: dict, gpu: bool, projector_path: Path | None = None) -> dict:
        """Resolve a local encoder/projector, never silently accept pictures without one."""
        existing = cfg.get("vision") or cfg.get("vision_disabled")
        if isinstance(existing, dict) and projector_path is None:
            return {**existing, "gpu": gpu}
        args = [str(x) for x in cfg.get("args", [])]
        model = _get_arg(args, "--native") or _get_arg(args, "--model")
        if not model or not Path(model).is_file():
            raise ValueError("Pictures need the model's local GGUF file (--native).")
        if isinstance(existing, dict):
            return {**existing, "mmproj": str(projector_path.resolve()), "model": str(Path(model).resolve()), "gpu": gpu}
        # Only this family has a known shared projector. Do not attach a Qwen
        # projector to an arbitrary text-only model based on its display name.
        arch = str(cfg.get("arch") or "").lower()
        if arch != "qwen4exp":
            raise ValueError("Pictures need an explicit vision section with a matching mmproj for this model family.")
        repos = _REPO_ROOT.parent
        encoders = [Path(str(cfg.get("exe", ""))).parent / "strata-vision"]
        encoders += [repos / repo / "engine" / "strata-vision" for repo in ("Xolotl", "PolyStrata", "Strata")]
        encoder = next((p for p in encoders if p.is_file() and os.access(p, os.X_OK)), None)
        names = ("mmproj-Qwen3.8-Flash-Next-BF16.gguf", "mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf")
        # Automatically bind only a projector next to the chosen model or in
        # KeeFerence's own library, never a sibling application's data folder.
        # Existing explicitly configured external paths are preserved above.
        folders = [Path(model).parent, Path(model).parent.parent, self._downloads_root()]
        projector = projector_path or next((folder / name for folder in folders for name in names if (folder / name).is_file()), None)
        if encoder is None or projector is None:
            raise ValueError("Pictures need strata-vision and the Qwen3.8 mmproj GGUF installed locally; neither is downloaded automatically.")
        return {"exe": str(encoder.resolve()), "mmproj": str(projector.resolve()),
                "model": str(Path(model).resolve()), "gpu": gpu, "threads": 8,
                "max_tokens": 1024 if gpu else 300}

    @staticmethod
    def _apply_qwen4_options(cfg: dict, options: dict) -> dict:
        args = list(cfg["args"])
        vals = _qwen4.settings(args)
        vals.update({k: options[k] for k in vals.keys() & options.keys()})
        context, basin, mtp = vals["max_context"], vals["basinkv"], vals["embedded_mtp"]
        if type(context) is not int or type(basin) is not bool or type(mtp) is not bool:
            raise ValueError("Invalid Qwen4 context, BasinKV or MTP setting")
        _qwen4.arguments("", context=context, basinkv=basin, embedded_mtp=mtp)
        args = _set_arg(args, "--max-context", str(context))
        kv = options.get("kv", _get_arg(args, "--kv") or cfg.get("qwen4_kv", "q8_0"))
        if kv not in _qwen4.KV_FORMATS:
            raise ValueError("Invalid Qwen4 KV precision")
        args = _set_arg(args, "--kv", None if basin else kv)
        args = _toggle_flag(args, "--basinkv", basin)
        args = _toggle_flag(args, "--no-draft", not mtp)
        effort = options.get("thinking", cfg.get("reasoning_effort", "low"))
        if effort not in ("off", "low", "high", "xhigh"):
            raise ValueError("Invalid Qwen4 reasoning effort")
        sampling = dict(cfg.get("sampling") or {})
        for name, (_, _, lo, hi, _) in _qwen4.SAMPLING.items():
            if name in options:
                value = options[name]
                if type(value) not in (int, float) or not lo <= value <= hi or (name == "top_k" and int(value) != value):
                    raise ValueError(f"Invalid Qwen4 {name}")
                sampling[name] = int(value) if name == "top_k" else float(value)
        for name, (flag, _, _, default, lo, hi, _) in _qwen4.TUNING.items():
            if name in options:
                n = options[name]
                if type(n) is not int or not lo <= n <= hi or (name == "vram_reserve" and 0 < n < 256):
                    raise ValueError(f"Invalid Qwen4 {name}")
                args = _set_arg(args, flag, None if n == default else str(n))
        parallel = options.get("parallel", cfg.get("parallel") or 1)
        if type(parallel) is not int or not 1 <= parallel <= 8:
            raise ValueError("Invalid Qwen4 parallel")
        minutes = options.get("answer_minutes", int(cfg.get("engine_silence_s", 1800)) // 60)
        if type(minutes) is not int or not 0 <= minutes <= 120:
            raise ValueError("Invalid Qwen4 engine timeout")
        cfg = {k: v for k, v in cfg.items() if k != "parallel"}
        if parallel > 1:
            cfg["parallel"] = parallel
        return {**cfg, "args": args, "qwen4_kv": kv, "reasoning_effort": effort, "sampling": sampling,
                "engine_silence_s": minutes * 60 if "answer_minutes" in options else cfg.get("engine_silence_s", 1800)}

    def _apply_options_to_cfg(self, cfg: dict, options: dict) -> dict:
        new = json.loads(json.dumps(cfg))
        args = [str(x) for x in (new.get("args") or [])]
        sampling = dict(new.get("sampling") or {}) if isinstance(new.get("sampling"), dict) else {}
        env = dict(new.get("env") or {}) if isinstance(new.get("env"), dict) else {}

        for key, val in options.items():
            if key == "thinking":
                new["reasoning_effort"] = str(val)
            elif key in ("temperature", "top_p", "top_k", "min_p"):
                sampling[key] = int(val) if key == "top_k" else float(val)
            elif key == "vision":
                if isinstance(new.get("vision"), str):
                    new.pop("vision", None)
                new["ui_vision_device"] = str(val)
                if val == "off":
                    if isinstance(new.get("vision"), dict):
                        new["vision_disabled"] = new.pop("vision")
                elif val in ("gpu", "cpu"):
                    new["vision"] = self._vision_config(new, val == "gpu")
                    new.pop("vision_disabled", None)
                else:
                    raise ValueError("Pictures must be gpu, cpu, or off")
                # start_model adds the engine's --vision for a structured section;
                # --vision-cpu is never an inference-engine argument.
                args = _toggle_flag(args, "--vision", False)
                args = _toggle_flag(args, "--vision-cpu", False)
            elif key == "answer_minutes":
                new["engine_silence_s"] = int(val) * 60
            elif key == "hot":
                new["idle_unload_s"] = 0 if val else int(new.get("idle_unload_s") or 600)
            elif key == "max_context":
                args = _set_arg(args, "--max-context", str(int(val)))
            elif key == "kv":
                args = _set_arg(args, "--kv", str(val))
            elif key == "kv_resident":
                n = int(val)
                args = _set_arg(args, "--kv-resident", None if n <= 0 else str(n))
            elif key == "kv_grow":
                args = _toggle_flag(args, "--kv-grow", bool(val))
            elif key == "expert_cache":
                args = _set_arg(args, "--expert-cache", str(val))
            elif key == "prefill":
                args = _set_arg(args, "--prefill", str(val))
            elif key == "low_ram":
                args = _set_arg(args, "--low-ram", None)
                mode = str(val).strip()
                if mode in ("mmap", "on"):
                    new.pop("ui_low_ram", None)
                    args = _toggle_flag(args, "--resident-experts", False)
                    args = _toggle_flag(args, "--mmap-experts", True)
                elif mode == "resident":
                    new.pop("ui_low_ram", None)
                    args = _toggle_flag(args, "--mmap-experts", False)
                    args = _toggle_flag(args, "--resident-experts", True)
                elif mode == "off":
                    new["ui_low_ram"] = "off"
                    args = _toggle_flag(args, "--mmap-experts", False)
                    args = _toggle_flag(args, "--resident-experts", False)
                elif mode == "auto":
                    new.pop("ui_low_ram", None)
            elif key == "vram_reserve":
                n = int(val)
                args = _set_arg(args, "--vram-reserve-mib", None if n <= 0 else str(n))
            elif key == "gpus":
                s = str(val).strip()
                if s == "auto" or not s:
                    new.pop("gpu", None)
                    new["gpus_asked"] = False
                else:
                    parts = [int(p.strip()) for p in s.split(",") if p.strip().isdigit()]
                    new["gpu"] = parts[0] if len(parts) == 1 else parts
                    new["gpus_asked"] = True
            elif key == "mtp":
                enabled = bool(val)
                new["mtp"] = enabled
                if not enabled:
                    cur_mtp = _get_arg(args, "--mtp")
                    if cur_mtp:
                        new["mtp_disabled_path"] = str(cur_mtp)
                    args = _set_arg(args, "--mtp", None)
                elif "--mtp" not in args:
                    restored_mtp = new.get("mtp_disabled_path")
                    model = _get_arg(args, '--native') or _get_arg(args, '--model')
                    local_mtp = Path(model).parent / 'mtp' / 'rt' if model else None
                    chosen = Path(str(restored_mtp)) if restored_mtp and Path(str(restored_mtp)).exists() else local_mtp
                    if chosen is None or not chosen.exists():
                        raise ValueError('No MTP draft layer is configured; download it or select its path first')
                    args = _set_arg(args, "--mtp", str(chosen))
                    new.pop('mtp_disabled_path', None)
            elif key == "spec":
                args = _set_arg(args, "--spec", str(int(val)))
            elif key == "spec_min_p":
                args = _set_arg(args, "--spec-min-p", str(float(val)))
            elif key.startswith("switch_"):
                sw_id = key[len("switch_"):]
                sw = _speed_switches.BY_ID.get(sw_id)
                if sw is not None:
                    env = _speed_switches.set_switch(env, sw, bool(val))
            elif key in _SPEED_ENV_OPTIONS:
                env_key, kind, _dflt_s, _lo, _hi, _lbl, _hlp, acc_default = _SPEED_ENV_OPTIONS[key]
                if val == acc_default or val is None:
                    env.pop(env_key, None)
                elif kind == "boolean":
                    env[env_key] = "1" if val else "0"
                else:
                    env[env_key] = str(val)

        new["args"] = args
        if sampling:
            new["sampling"] = sampling
        else:
            new.pop("sampling", None)
        if env:
            new["env"] = env
        else:
            new.pop("env", None)
        return new

    # ------------------------------------------------------------------ GET handlers
    def handle_get(self, path: str) -> tuple[int, dict]:
        if path == "/v1/strata/models":
            return 200, self.get_models()
        if path == "/v1/strata/downloads":
            return 200, self.get_downloads()
        if path == "/v1/strata/about":
            return 200, self.get_about()
        return 404, {"error": {"message": f"unknown route: {path}"}}

    def get_about(self) -> dict:
        build = None
        build_candidates = [self.configs_dir / "build.json", _REPO_ROOT / "build.json"]
        if self._cal_dir is None:
            build_candidates.append(Path.home() / "m-strata-next-output" / "app" / "engine" / "build.json")
        for cand in build_candidates:
            if cand.is_file():
                try:
                    raw = json.loads(cand.read_text(encoding="utf-8-sig"))
                    if isinstance(raw, dict):
                        build = {
                            "built": raw.get("built"),
                            "commit": raw.get("commit"),
                            "ggml": raw.get("ggml"),
                            "cuda_arch": raw.get("cuda_arch"),
                            "features": list(raw.get("features") or []),
                            "engines": list(raw.get("engines") or []),
                        }
                        break
                except (OSError, ValueError):
                    pass

        cpu_name = None
        threads = os.cpu_count()
        ram_bytes = None
        tel = getattr(self.svc, "telemetry", None)
        if tel is not None and hasattr(tel, "snapshot"):
            try:
                snap = tel.snapshot()
                st = snap.get("static") if isinstance(snap, dict) else None
                now = snap.get("now") if isinstance(snap, dict) else None
                if isinstance(st, dict):
                    cpu_name = st.get("cpu_name") or st.get("cpu")
                    if isinstance(st.get("threads"), int):
                        threads = st["threads"]
                if isinstance(now, dict) and isinstance(now.get("ram_total"), int):
                    ram_bytes = now["ram_total"]
            except Exception:
                pass

        if not cpu_name and Path("/proc/cpuinfo").is_file():
            try:
                for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("model name") and ":" in line:
                        cpu_name = line.split(":", 1)[1].strip()
                        break
            except OSError:
                pass
        cpu_str = f"{cpu_name}, {threads} threads" if cpu_name and threads else (cpu_name or platform.processor() or None)

        if ram_bytes is None and Path("/proc/meminfo").is_file():
            try:
                for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            ram_bytes = int(parts[1]) * 1024
                        break
            except OSError:
                pass

        gpus = self.gpus()
        gpu_text = ", ".join(
            f"{g['name']}, {int(g['mem_bytes']) // (1024 * 1024)} MiB"
            if isinstance(g.get("mem_bytes"), int) and g["mem_bytes"] > 0
            else str(g.get("name") or "")
            for g in gpus
            if g.get("name")
        ) or None

        return {
            "build": build,
            "hardware": {
                "cpu": cpu_str,
                "ram_bytes": ram_bytes,
                "gpu": gpu_text,
                "gpus": gpus,
                "os": _os_fact(),
            },
        }

    def get_models(self) -> dict:
        settings = self._load_settings()
        pinned = settings.get("pinned_model")
        entries = self._discover_entries(force=True)
        h = getattr(self.svc, "hybrid", None)
        switching_key = h.gate.switching if h is not None else None
        loaded = self.svc.loaded()
        current = next((e for e in entries if e.get("current")), None)
        running_id = self._entry_card_name(current) if (current and loaded) else (self.svc.model if loaded else None)

        cal_by_key, cal_unique = self._load_calibrations()
        matched_cal_cards: set[str] = set()
        cards = [
            self._card_view(
                e,
                running_id=running_id,
                switching_key=switching_key,
                pinned_name=pinned,
                cal_by_key=cal_by_key,
                matched_cal_cards=matched_cal_cards,
            )
            for e in entries
        ]
        # Keep currently running card first, matching M-Strata UI expectation
        cards.sort(key=lambda c: (0 if c["state"] == "running" else 1 if c["state"] == "starting" else 2, c["name"]))

        unmatched = [
            {"name": r["card"], "profile": r["profile"], "calibration": r["calibration"]}
            for r in cal_unique
            if r["card"].lower() not in matched_cal_cards
        ]

        overall = "starting" if switching_key else ("running" if loaded and running_id else "stopped")
        return {
            "state": overall,
            "running": running_id if overall == "running" else None,
            "data": cards,
            "calibrated": unmatched,
        }

    def get_downloads(self) -> dict:
        dl_root = self._downloads_root()
        disk = _disk_info(dl_root)
        free_b = disk["free_bytes"]
        entries = self._discover_entries(force=True)
        by_file: dict[str, dict] = {}
        for e in entries:
            p = e.get("path")
            if p:
                by_file[Path(p).name.lower()] = e

        with self._dl_lock:
            active = dict(self._dl_active) if self._dl_active else None
            states_copy = {k: dict(v) for k, v in self._dl_states.items()}
            custom_copy = {k: dict(v) for k, v in self._custom_entries.items()}

        xq_ready = self._xq_runtime(required=False) is not None
        rows: list[dict] = []
        for item in [*self._catalog, *custom_copy.values()]:
            if isinstance(item.get("variants"), list):
                rows.append(self._variant_row(item, dl_root=dl_root, entries=entries, states=states_copy,
                                              active=active, free_b=free_b))
                continue
            cid = str(item.get("id") or "")
            files = item.get("files") or []
            file_count = len(files) if isinstance(files, list) else int(files or 1)
            size_bytes = sum(int(f.get("size") or 0) for f in files) if isinstance(files, list) else int(item.get("size_bytes") or 0)
            size_known = bool(size_bytes > 0 if isinstance(files, list) else item.get("size_known", size_bytes > 0))
            vision_files = item.get("vision_files") or []
            vision_bytes = sum(int(f.get("size") or 0) for f in vision_files) if isinstance(vision_files, list) else int(item.get("vision_bytes") or 0)
            if not vision_bytes and item.get("engine") in ("qwen", _XQ_PROFILE) and isinstance(item.get("mmproj"), dict):
                vision_bytes = int(item["mmproj"].get("size") or 0)
            draft = self._draft_layers.get(item.get('draft_layer')) if item.get('engine') == 'qwen' else None
            mtp_bytes = sum(int(t.get('size') or 0) for t in draft.get('tensors', [])) if isinstance(draft, dict) else 0

            matched_card = None
            first_name = Path(files[0]["path"]).name.lower() if (isinstance(files, list) and files and isinstance(files[0], dict) and files[0].get("path")) else ""
            if first_name and first_name in by_file:
                matched_card = self._entry_card_name(by_file[first_name])

            local_target = dl_root / cid / Path(files[0]["path"]).name if first_name else None
            have = ""
            if matched_card:
                # Downloaded inside KeeFerence downloads_root vs provided locally elsewhere
                card_path = by_file[first_name].get("path") or ""
                try:
                    Path(card_path).resolve().relative_to(dl_root.resolve())
                    have = "downloaded"
                except (OSError, ValueError):
                    have = "local"
            elif local_target and local_target.exists():
                have = "downloaded"

            st = states_copy.get(cid, {})
            state = st.get("state") or ("installed" if have == "downloaded" else "available")
            needed = size_bytes
            fits = True if not size_known or free_b == 0 else (needed <= free_b)

            rows.append({
                "id": cid,
                "name": item.get("name") or cid,
                "source": item.get("source") or "custom",
                "family": item.get("family") or _guess_profile_from_text(str(item.get("name") or cid)),
                "group": item.get("group") or item.get("family") or "",
                "about": item.get("about") or "",
                "repo": item.get("repo") or "",
                "size_bytes": size_bytes,
                "size_known": size_known,
                "files": file_count,
                "state": state,
                "bytes": int(st.get("bytes") or 0),
                "total": int(st.get("total") or size_bytes),
                "error": st.get("error") or "",
                "needed_bytes": needed,
                "fits": fits,
                "runnable": item.get("runnable", True) and (cid != _XQ_ID or xq_ready),
                "note": ("Configure the native Xolotl Inkling executable and tokenizer first."
                         if cid == _XQ_ID and not xq_ready else item.get("note") or ""),
                "folder": str(dl_root / cid) if have == "downloaded" else None,
                "file": Path(first_name).stem if first_name else None,
                "vision_bytes": vision_bytes,
                "vision": bool(st.get("vision", False) or (cid == _XQ_ID and matched_card
                               and by_file[first_name].get("multimodal"))),
                "mtp_bytes": mtp_bytes,
                "mtp": bool(st.get("mtp", False)),
                "download_engine": st.get('engine') or ('internal' if cid == _XQ_ID else 'hfdownloader'),
                "companions_only": bool(st.get('companions_only')),
                "internal_available": bool(isinstance(files, list) and files and
                    re.fullmatch(r'[0-9a-f]{40}', str(item.get('revision') or '')) and
                    all(isinstance(f, dict) and f.get('size') and re.fullmatch(r'[0-9a-f]{64}', str(f.get('sha256') or '')) for f in files)),
                "have": have,
                "have_card": matched_card,
            })

        return {"disk": disk, "active": active, "profiles": PROFILES + ([{"key": _XQ_PROFILE, "display": "Inkling XQ (native Xolotl · 1 GPU)",
                                                   "runnable": True}] if xq_ready else []), "data": rows}

    # ------------------------------------------------------------------ POST router
    def handle_post(self, path: str, req: dict) -> tuple[int, dict]:
        routes = {
            "/v1/strata/models/start": self._post_models_start,
            "/v1/strata/models/stop": self._post_models_stop,
            "/v1/strata/models/pin": self._post_models_pin,
            "/v1/strata/models/calibrate": self._post_models_calibrate,
            "/v1/strata/models/calibrate/cancel": self._post_models_calibrate_cancel,
            "/v1/strata/models/calibrate/auto": self._post_models_calibrate_auto,
            "/v1/strata/models/calibrate/report": self._post_models_calibrate_report,
            "/v1/strata/cards/template": self._post_cards_template,
            "/v1/strata/cards/add": self._post_cards_add,
            "/v1/strata/cards/folder": self._post_cards_folder,
            "/v1/strata/cards/mtp": self._post_cards_mtp,
            "/v1/strata/cards/remove": self._post_cards_remove,
            "/v1/strata/cards/delete/begin": self._post_cards_delete_begin,
            "/v1/strata/cards/delete": self._post_cards_delete,
            "/v1/strata/folders": self._post_folders,
            "/v1/strata/folders/new": self._post_folders_new,
            "/v1/strata/folders/private": self._post_folders_private,
            "/v1/strata/folders/sharing": self._post_folders_sharing,
            "/v1/strata/downloads/link": self._post_downloads_link,
            "/v1/strata/downloads/start": self._post_downloads_start,
            "/v1/strata/downloads/pause": self._post_downloads_pause,
            "/v1/strata/downloads/cancel": self._post_downloads_cancel,
            "/v1/strata/config": self._post_config,
            "/v1/strata/config/settings": self._post_config_settings,
        }
        with self._lock:
            if self._cal_running and path not in (
                "/v1/strata/models/calibrate/cancel", "/v1/strata/models/calibrate/report",
                "/v1/strata/folders", "/v1/strata/config",
            ):
                return 409, {"error": {"message": "Calibration is running; cancel it before changing model settings"}}
        fn = routes.get(path)
        if fn is None:
            return 404, {"error": {"message": f"unknown route: {path}"}}
        try:
            return fn(req)
        except ValueError as e:
            return 400, {"error": {"message": str(e)}}
        except KeyError as e:
            return 404, {"error": {"message": f"not found: {e}"}}
        except OSError as e:
            return 500, {"error": {"message": str(e)}}

    # ------------------------------------------------------------------ Models control
    def _ensure_qwen_pack(self, cfg: dict, base_cfg: dict | None = None) -> dict:
        """Normalize UI flags and build a standalone pack for qwen4exp/swift GGUFs."""
        if cfg.get("runtime") in ("inkling-llama", _qwen4.RUNTIME, *_NATIVE_INKLING):
            return cfg
        out = dict(cfg)
        args = [str(x) for x in (out.get("args") or [])]

        if isinstance(out.get("vision"), str):
            vis_str = out.pop("vision")
            if vis_str in ("cpu", "gpu", "off") and "ui_vision_device" not in out:
                out["ui_vision_device"] = vis_str

        # --low-ram/--vision-cpu are UI choices; start_model derives --vision from the encoder section.
        raw_low_ram = _get_arg(args, "--low-ram")
        args = _set_arg(args, "--low-ram", None)
        if raw_low_ram in ("mmap", "on") and "--resident-experts" not in args:
            args = _toggle_flag(args, "--mmap-experts", True)
        elif raw_low_ram == "resident" and "--mmap-experts" not in args:
            args = _toggle_flag(args, "--resident-experts", True)
        args = _toggle_flag(args, "--vision", False)
        args = _toggle_flag(args, "--vision-cpu", False)

        if out.get("mtp") is False and "--mtp" in args:
            cur_mtp = _get_arg(args, "--mtp")
            if cur_mtp:
                out["mtp_disabled_path"] = str(cur_mtp)
            args = _set_arg(args, "--mtp", None)

        is_qwen_pack = str(out.get("arch") or "").lower() == "qwen4exp" or _profile_for_cfg(out) in ("qwen", "swift")
        if is_qwen_pack:
            gguf_str = _get_arg(args, "--native") or _get_arg(args, "--model")
            if gguf_str and Path(str(gguf_str)).is_file():
                gguf_path = Path(str(gguf_str))
                gf = None
                try:
                    from tools import gguf_reader
                    gf = gguf_reader.GGUFFile(gguf_path)
                except Exception:
                    gf = None
                if gf is not None and len(gf.tensors) > 0:
                    pack_arg = _get_arg(args, "--pack")
                    pack_dir = Path(str(pack_arg)) if pack_arg else (gguf_path.resolve().parent / "pack")
                    if not ((pack_dir / "native_experts.txt").exists() and (pack_dir / "tokenizer" / "vocab.json").exists()):
                        env = dict(os.environ)
                        env["PYTHONPATH"] = str(_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
                        if not env.get("STRATA_GGUF_PY"):
                            for repo_cand in (_ROOT, _REPO_ROOT.parent / "Xolotl", _REPO_ROOT.parent / "Strata", _REPO_ROOT.parent / "PolyStrata"):
                                gp = repo_cand / "third_party" / "llama.cpp" / "gguf-py"
                                if (gp / "gguf").is_dir():
                                    env["STRATA_GGUF_PY"] = str(gp)
                                    break
                        res = subprocess.run(
                            [
                                sys.executable,
                                str(_ROOT / "tools" / "iq_pack.py"),
                                "--gguf", str(gguf_path),
                                "--out", str(pack_dir),
                                "--compat-bf16",
                            ],
                            cwd=str(_ROOT),
                            env=env,
                            capture_output=True,
                            text=True,
                        )
                        if res.returncode != 0:
                            detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
                            raise RuntimeError(f"failed to build pack for {gguf_path.name}: {detail}")

                    base_args = [str(x) for x in ((base_cfg or {}).get("args") or [])]
                    args = _set_arg(args, "--model", None)
                    args = _set_arg(args, "--pack", str(pack_dir))
                    args = _set_arg(args, "--native", str(gguf_path))
                    if "--ple-gguf" not in args and any(getattr(t, "name", t) == "per_layer_token_embd.weight" for t in gf.tensors):
                        args = _set_arg(args, "--ple-gguf", str(gguf_path))
                    if (pack_dir / "tokenizer" / "vocab.json").exists():
                        out["tokenizer"] = str(pack_dir / "tokenizer")

                    if "--expert-profile" not in args:
                        ep = _get_arg(base_args, "--expert-profile")
                        if not ep or not Path(str(ep)).exists():
                            for cand in (_REPO_ROOT.parent / "Strata" / "data" / "expert-profile.bin", _ROOT / "data" / "expert-profile.bin"):
                                if cand.exists():
                                    ep = str(cand)
                                    break
                        if ep and Path(str(ep)).exists():
                            args = _set_arg(args, "--expert-profile", str(ep))

                    if "--expert-cache" not in args:
                        args = _set_arg(args, "--expert-cache", "auto")
                    if "--prefill" not in args:
                        args = _set_arg(args, "--prefill", "auto")
                    if "--mmap-experts" not in args and "--resident-experts" not in args and out.get("ui_low_ram") != "off":
                        args = _toggle_flag(args, "--mmap-experts", True)

                    if out.get("mtp") is not False and "--mtp" not in args:
                        mtp_cands: list[Path] = []
                        if (gguf_path.parent / "mtp" / "rt").is_dir():
                            mtp_cands.append(gguf_path.parent / "mtp" / "rt")
                        mtp_cands.extend(sorted(gguf_path.parent.glob("mtp-*.gguf")))
                        for mc in mtp_cands:
                            if mc.exists():
                                args = _set_arg(args, "--mtp", str(mc))
                                break

                    out["layer_split"] = out.get("layer_split") or (base_cfg or {}).get("layer_split") or "auto"

        out["args"] = args
        return out

    def _reload_pending(self, cfg: dict, entry: dict, state: str) -> bool:
        """The running card's saved settings differ from what its engine was started with (Start reloads it)."""
        loaded = getattr(self.svc, "loaded_cfg", None)
        if state != "running" or not entry.get("current") or not isinstance(loaded, dict):
            return False
        return any(loaded.get(k) != cfg.get(k) for k in _RELOAD_KEYS)

    def _post_models_start(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required")
        entry = self._find_entry(name)
        if entry is None:
            return 404, {"error": {"message": f"no model card named {name!r}"}}

        options_changed = False
        inkling_reload = False
        options = req.get("options")
        cfg_path = Path(entry["config"])
        cfg = _runconfig.load(cfg_path)
        updated = dict(cfg)
        if isinstance(options, dict) and options:
            if cfg.get("runtime") == _inkling.RUNTIME:
                updated = _inkling.apply_options(cfg, options)
                # Sampling defaults are request-time values. Persist them and
                # replace the snapshot without stopping the loaded GPU runtime.
                inkling_reload = _inkling.memory(updated) != _inkling.memory(cfg)
                if not inkling_reload and entry.get("current") and isinstance(self.svc.engine, _inkling.Backend):
                    with self.svc.fifo:
                        if self.svc.model == entry["id"] and isinstance(self.svc.engine, _inkling.Backend):
                            _runconfig.save(cfg_path, updated)
                            self.svc.engine.generation = updated["inkling_generation"]
                            if self.svc.loaded():
                                return 200, {"state": "running", "running": entry["id"]}
            elif cfg.get("runtime") in _NATIVE_INKLING:
                updated = self._apply_native_inkling_options(cfg, options)
                inkling_reload = (updated.get("args") != cfg.get("args") or
                                  (updated.get("env") or {}) != (cfg.get("env") or {}) or
                                  updated.get("vision") != cfg.get("vision"))
                if not inkling_reload and entry.get("current") and self.svc.loaded():
                    with self.svc.fifo:
                        if self.svc.model == entry["id"] and self.svc.loaded():
                            _runconfig.save(cfg_path, updated)
                            self.svc.sampling_defaults = dict(updated["sampling"])
                            self.svc.config_effort = updated.get("reasoning_effort")
                            return 200, {"state": "running", "running": entry["id"]}
            elif cfg.get("runtime") == _qwen4.RUNTIME:
                updated = self._apply_qwen4_options(cfg, options)
                inkling_reload = updated != cfg
            else:
                updated = self._apply_options_to_cfg(updated, options)
        if cfg.get("runtime") == _qwen4.RUNTIME and entry.get("current") and self.svc.loaded():
            # Start on the running card: a card saved after its engine started (other exe, flags, parallel) reloads.
            loaded = getattr(self.svc, "loaded_cfg", None)
            if isinstance(loaded, dict) and any(loaded.get(k) != updated.get(k) for k in _RELOAD_KEYS):
                inkling_reload = True

        base_cfg: dict = {}
        active_cfg = self.active_config_path
        if active_cfg and Path(active_cfg).exists():
            try:
                base_cfg = json.loads(Path(active_cfg).read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                base_cfg = {}
        try:
            updated = self._ensure_qwen_pack(updated, base_cfg)
        except Exception as e:
            return 503, {"error": {"message": str(e)}}

        if inkling_reload and entry.get("current") and getattr(self.svc, "hybrid", None) is not None:
            # The old engine stays available for _switch_to's rollback. Hold
            # the model gate during the reload; no request sees a half switch.
            h = self.svc.hybrid
            def reload_card():
                _runconfig.save(cfg_path, updated)
                try:
                    self.svc._switch_to(entry)
                except Exception:
                    _runconfig.save(cfg_path, cfg)
                    h.refresh()
                    raise

            try:
                with h.gate.use(object(), reload_card, timeout=self.svc.switch_wait_s):
                    pass
            except TimeoutError:
                return 409, {"error": {"message": "A request is running; try again when it finishes."}}
            except Exception as exc:
                return 503, {"error": {"message": str(exc)}}
            return 200, {"state": "running", "running": entry["id"]}

        if updated != cfg:
            _runconfig.save(cfg_path, updated)
            options_changed = True
            if getattr(self.svc, "hybrid", None) is not None:
                self.svc.hybrid.models(force=True)
                entry = self._find_entry(name) or entry

        # Ensure Hybrid knows the card and switches even if switch_on_request is off
        if getattr(self.svc, "hybrid", None) is None:
            from serve import hybrid
            self.svc.hybrid = hybrid.Hybrid(cfg_path, root=cfg_path.resolve().parent)
            self.svc.hybrid.switcher = self.svc._switch_to

        entry_id = self._entry_card_name(entry)
        try:
            # If restarting the currently loaded card with modified options, unload and re-switch so new flags take effect
            if options_changed and entry.get("current") and self.svc.loaded() and getattr(self.svc.hybrid, "switcher", None) is not None:
                r = self.svc.unload()
                if r == "busy":
                    return 409, {"error": {"message": "a request is running; restart when it finishes"}}
                self.svc.hybrid.switcher(entry)
            else:
                self.svc.switch_model(entry_id)
        except Exception as e:
            return 503, {"error": {"message": str(e)}}
        return 200, {"state": "running" if self.svc.loaded() else "starting", "running": entry_id}

    def _post_models_stop(self, _req: dict) -> tuple[int, dict]:
        r = self.svc.unload()
        if r == "busy":
            return 409, {"error": {"message": "a request is running; stop when it finishes"}}
        return 200, {"state": "stopped", "running": None, "status": r}

    def _post_models_pin(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("name must be a non-empty string or null")
            entry = self._find_entry(name)
            if entry is None:
                return 404, {"error": {"message": f"no model card named {name!r}"}}
            name = self._entry_card_name(entry)
        settings = self._load_settings()
        settings["pinned_model"] = name
        self._save_settings(settings)
        return 200, {"pinned": name}

    def _post_models_calibrate_auto(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required")
        entry = self._find_entry(name)
        if entry is None:
            return 404, {"error": {"message": f"no model card named {name!r}"}}
        cfg_path = Path(entry["config"])
        cfg = _runconfig.load(cfg_path)
        on = bool(req.get("on"))
        if on:
            raise ValueError("Automatic recalibration is not implemented; use Calibrate explicitly")
        cfg["auto_recalibrate"] = on
        _runconfig.save(cfg_path, cfg)
        return 200, {"name": self._entry_card_name(entry), "auto": on}

    def _post_models_calibrate_report(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required")
        cal_by_key, _ = self._load_calibrations()
        cal_obj = None
        card_name = name.strip()
        entry = self._find_entry(card_name)
        if entry is not None:
            cfg = _runconfig.load(Path(entry["config"]))
            matched = self._match_calibration(self._entry_card_name(entry), entry, cfg, cal_by_key)
            if isinstance(matched, dict) and "calibration" in matched:
                cal_obj = matched["calibration"]
            elif isinstance(matched, dict):
                cal_obj = matched
            card_name = self._entry_card_name(entry)
        else:
            rec = cal_by_key.get(card_name.lower()) or cal_by_key.get(_slug(card_name))
            if rec is not None:
                cal_obj = rec.get("calibration")
                card_name = rec.get("card") or card_name

        rep = cal_obj.get("report") if isinstance(cal_obj, dict) else None
        if isinstance(rep, dict) and isinstance(rep.get("file"), str):
            fname = Path(rep["file"]).name
            date_str = str(rep.get("date") or cal_obj.get("date") or "")
            inline = rep.get("text") if isinstance(rep.get("text"), str) else rep.get("report")
            if isinstance(inline, str):
                return 200, {"name": card_name, "file": fname, "date": date_str, "report": inline}
            candidates = [self.configs_dir / "calibration-reports" / fname]
            if self._cal_dir is None:
                candidates.append(Path.home() / "m-strata-next-output" / "data-production" / "logs" / "calibration-reports" / fname)
            for cand in candidates:
                if cand.is_file():
                    return 200, {
                        "name": card_name,
                        "file": fname,
                        "date": date_str,
                        "report": cand.read_text(encoding="utf-8", errors="replace"),
                    }
        return 404, {"error": {"message": f"no calibration report for {name!r}"}}

    def _post_models_calibrate(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required")
        entry = self._find_entry(name)
        if entry is None:
            return 404, {"error": {"message": f"no model card named {name!r}"}}
        card_name = self._entry_card_name(entry)
        cfg_path = Path(entry["config"])
        cfg = _runconfig.load(cfg_path)

        from serve import live_calibration
        if req.get("restore") is not None:
            # Imported M-Strata records belong to another engine. The former
            # endpoint reported success without actually restoring anything.
            return 400, {"error": {"message": "Restoring imported calibration records is unsafe; run a fresh KeeFerence calibration instead"}}
        options = req.get("options") or {}
        if not isinstance(options, dict):
            raise ValueError("options must be an object")
        poly = cfg.get("runtime") == _qwen4.RUNTIME
        restarts = poly or cfg.get("runtime") in _INKLING_DRAFTERS
        if restarts:
            # the drafter is what these engines can tune; an agent's coding turn is their usual work
            benchmark = live_calibration.validate_benchmark(req.get("benchmark") or {"workload": "coding"}, long_context=poly)
            preview = self._restart_calibration_options(cfg, options) if options else cfg
            if self._inkling_calibration_plan(preview, benchmark["mode"]) is None:
                raise ValueError("Calibration tunes the DSpark drafter: turn DSpark drafting on (Speed) first")
            if getattr(self.svc, "hybrid", None) is None:
                raise ValueError("Calibrating this engine restarts it, which needs the model switch (hybrid serve)")
        elif cfg.get("arch") != "qwen4exp" or cfg.get("runtime") == _qwen4.RUNTIME:
            raise ValueError("Calibration is available for the Qwen3.8/Swift engine and the Inkling engines with "
                             "their DSpark drafter (maya-ik2, Xolotl Inkling)")
        else:
            benchmark = live_calibration.validate_benchmark(req.get("benchmark"))
            # Reject malformed options before starting a job or changing config.
            self._apply_options_to_cfg(cfg, options)
        with self._lock:
            if self._cal_running:
                return 409, {"error": {"message": "A calibration is already running"}}
            self._cal_running = card_name
            self._cal_cancel = threading.Event()
            self._cal_states[card_name] = {"running": {"stage": "waiting for model", "trial": 0, "trials": 0}, "error": None}
            worker = threading.Thread(target=self._run_inkling_calibration if restarts else self._run_calibration,
                                      args=(card_name, cfg_path, options, benchmark, self._cal_cancel), daemon=True)
            worker.start()
        return 202, {"state": "calibrating", "name": card_name}

    def _restart_calibration_options(self, cfg, options):
        if cfg.get("runtime") == _qwen4.RUNTIME:
            return self._apply_qwen4_options(cfg, options)
        return self._apply_native_inkling_options(cfg, options)

    def _inkling_calibration_plan(self, cfg: dict, mode: str = "quick") -> tuple[dict, list] | None:
        """The drafter settings an Inkling engine reads at its start and calibration tries: ({option: current},
        [(option, values)]), or None when the card does not draft (nothing to tune)."""
        runtime, args = cfg.get("runtime"), cfg.get("args") or []
        quick = mode == "quick"
        if runtime == _qwen4.RUNTIME:
            return {"embedded_mtp": _qwen4.settings(args)["embedded_mtp"]}, [("embedded_mtp", (True, False))]
        if runtime == "maya-ik2" and _get_arg(args, "--draft"):
            axes = [("draft_width", (3, 5, 8) if quick else (2, 3, 4, 5, 6, 7, 8)), ("draft_adaptive", (True, False))]
        elif runtime == "xolotl-inkling-xq" and _get_arg(args, "--dspark"):
            axes = [("dspark_max", (3, 5, 7) if quick else (2, 3, 4, 5, 6, 7)), ("dspark_adaptive", (False, True)),
                    ("dspark_tau", (0.2, 0.35, 0.5) if quick else (0.1, 0.2, 0.35, 0.5, 0.65))]
        else:
            return None
        current = {o["name"]: o["value"] for o in self._native_inkling_options(cfg)}
        if any(name not in current for name, _ in axes):
            return None
        return {name: current[name] for name, _ in axes}, axes

    def _calibration_capability(self, cfg: dict) -> dict:
        """What Calibrate does for this card (the Calibration tab's words), or why it cannot."""
        if cfg.get("runtime") == _qwen4.RUNTIME:
            return {"supported": True, "restarts": True,
                    "long_context": True,
                    "about": "Compare embedded MTP on/off on short prompts, or benchmark current settings with a long prompt (up to 256K). Save a change only after paired runs confirm a gain over 3%.",
                    "confirm": "Restart Qwen4 several times to benchmark embedded MTP? Chat requests wait and cached conversations are dropped."}
        if cfg.get("runtime") in _INKLING_DRAFTERS:
            plan = self._inkling_calibration_plan(cfg)
            if plan is None:
                return {"supported": False, "restarts": True,
                        "about": "Calibration tunes the DSpark drafter: turn DSpark drafting on (Speed) to calibrate."}
            baseline, axes = plan
            starts = 1 + sum(len(set(values) - {baseline[name]}) for name, values in axes) + 4 + 1
            labels = {o["name"]: o["label"] for o in self._native_inkling_options(cfg)}
            tried = "; ".join(f"{labels.get(name, name)}: {', '.join(_value_text(v) for v in values)}"
                              for name, values in axes)
            return {"supported": True, "restarts": True,
                    "about": ("Not calibrated: Calibrate restarts the engine for each drafter setting (" + tried + "), "
                              "times greedy answers to a coding prompt (or the workload you choose), and saves the "
                              "fastest only when paired restarts confirm a gain of over 3%. About " + str(starts) +
                              " starts; chat requests wait meanwhile."),
                    "confirm": ("Calibrating restarts this model about " + str(starts) + " times (each start takes "
                                "seconds). Chat requests wait until it finishes, and parked conversations are "
                                "dropped. Go on?")}
        if cfg.get("arch") == "qwen4exp" and cfg.get("runtime") != _qwen4.RUNTIME:
            return {"supported": True}
        return {"supported": False, "about": "Calibration is not available for this engine yet."}

    def _record_calibration(self, name: str, profile_cfg: dict, latest: dict, result: dict, args: list[str]) -> None:
        """An immutable report plus the card's latest summary (what the Calibration tab shows)."""
        from datetime import datetime, timezone
        from serve import live_calibration
        now = datetime.now(timezone.utc)
        date = now.isoformat().replace("+00:00", "Z")
        ident = now.strftime("%Y%m%dT%H%M%S%f")
        report_name = f"keeference-{_slug(name)}-{ident}.md"
        report_dir = self.configs_dir / "calibration-reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        report = (f"# KeeFerence calibration: {name}\n\nDate: {date}\n\n"
                  f"Baseline: {result['before']:.2f} tok/s\n\nSelected: {result['after']:.2f} tok/s\n\n"
                  + "\n".join(result["notes"]) + "\n\n```json\n" + json.dumps(result, indent=2) + "\n```\n")
        (report_dir / report_name).write_text(report, encoding="utf-8")
        raw = {"card": name, "profile": _profile_for_cfg(profile_cfg), "date": date,
               "baseline_tok_s": result["before"], "best_tok_s": result["after"], "args": args,
               "source": "keeference-live", "identity": live_calibration.identity(latest), "experiment": result,
               "report": {"file": report_name, "date": date}}
        cdir = self._cal_dir or self.configs_dir / "calibration"
        path = cdir / f"keeference-{_slug(name)}.json"
        # A run that changed nothing (no confirmed winner, or a benchmark of the current settings) is the latest
        # attempt; it does not replace a saved calibration that still matches the card (M-Strata 61e524bf).
        try:
            prior = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            prior = None
        if not result.get("applied") and isinstance(prior, dict) and prior.get("identity") == raw["identity"] \
                and not prior.get("error"):
            raw = {**prior, "experiment": result,
                   "latest_attempt": {"date": date, "outcome": result.get("outcome"), "workload": result.get("workload"),
                                      "before": result["before"], "after": result["after"],
                                      "report": {"file": report_name, "date": date}}}
        # Unique names keep previous measurements as real immutable reports;
        # the latest summary, rather than imported records, drives this card.
        _atomic_write_json(path, raw)

    def _run_inkling_calibration(self, name, cfg_path, options, benchmark, cancel):
        """maya-ik2 / Xolotl Inkling: each tried drafter setting is a start of the engine with a trial copy of the
        card's config (`.calibrating-<card>.json`, not a card). The card's own file changes only when a setting
        wins its confirmation; whatever happens, the card is started again as it is saved."""
        from serve import live_calibration
        from serve import model_gate
        timer = threading.Timer(benchmark["budget_seconds"], cancel.set)
        timer.daemon = True
        timer.start()
        trial = cfg_path.with_name(".calibrating-" + cfg_path.name)
        try:
            code, body = self._post_models_start({"name": name, "options": options})
            if code != 200:
                raise RuntimeError(body.get("error", {}).get("message", "Model could not start"))
            cfg = _runconfig.load(cfg_path)
            plan = self._inkling_calibration_plan(cfg, benchmark["mode"])
            if plan is None:
                raise ValueError("Calibration tunes the DSpark drafter: turn DSpark drafting on (Speed) first")
            baseline, axes = plan

            def progress(stage, completed, total):
                with self._lock:
                    self._cal_states[name]["running"] = {"stage": stage, "trial": completed, "trials": total}

            def load(candidate: dict) -> None:
                entry = self._find_entry(name)
                if entry is None:
                    raise RuntimeError("The card was removed during calibration")
                if candidate is not cfg:
                    _atomic_write_json(trial, candidate)
                    entry = {**entry, "config": str(trial)}
                self.svc._switch_to(entry)

            box: dict = {}

            def run_exclusive() -> None:
                # Runs as the gate's switch: no request runs or starts until it returns.
                try:
                    result = live_calibration.run_restarts(self.svc, cfg, baseline, axes, benchmark, cancel, progress,
                                                           load=load, apply=self._restart_calibration_options)
                    if _runconfig.load(cfg_path) != cfg:
                        raise RuntimeError("Model config changed during calibration; results not applied")
                    if result["applied"]:
                        _runconfig.save(cfg_path, result["config"])
                    box["result"] = result
                finally:
                    with contextlib.suppress(OSError):
                        trial.unlink()
                    progress("starting the model as saved", len(box.get("result", {}).get("trials", [])), 0)
                    entry = self._find_entry(name)
                    if entry is not None:
                        self.svc._switch_to(entry)

            try:
                with self.svc.hybrid.gate.use(object(), run_exclusive, cancel):
                    pass
            except model_gate.Cancelled:
                raise live_calibration.CalibrationStopped("Calibration cancelled; previous result retained") from None
            result = dict(box["result"])
            result.pop("config", None)
            self._record_calibration(name, cfg, _runconfig.load(cfg_path), result,
                                     [f"{k}={_value_text(v)}" for k, v in result["settings"].items()])
            with self._lock:
                self._cal_states.pop(name, None)
        except Exception as exc:
            with self._lock:
                self._cal_states[name] = {"running": None, "error": str(exc)}
        finally:
            timer.cancel()
            with contextlib.suppress(OSError):
                trial.unlink()
            with self._lock:
                self._cal_running = None

    def _run_calibration(self, name, cfg_path, options, benchmark, cancel):
        from serve import live_calibration
        timer = threading.Timer(benchmark["budget_seconds"], cancel.set)
        timer.daemon = True
        timer.start()
        try:
            code, body = self._post_models_start({"name": name, "options": options})
            if code != 200:
                raise RuntimeError(body.get("error", {}).get("message", "Model could not start"))
            cfg = _runconfig.load(cfg_path)

            def progress(stage, completed, total):
                with self._lock:
                    self._cal_states[name]["running"] = {"stage": stage, "trial": completed, "trials": total}

            result = live_calibration.run(self.svc, name, cfg, benchmark, cancel, progress)
            if cancel.is_set():
                raise live_calibration.CalibrationStopped("Calibration cancelled; previous result retained")
            latest = _runconfig.load(cfg_path)
            if latest != cfg:
                raise RuntimeError("Model config changed during calibration; results not applied")
            # Tuning is deliberately limited to the two measured runtime knobs.
            if result["applied"]:
                args = list(latest.get("args", []))
                for flag, val in result["settings"].items():
                    args = _set_arg(args, flag, val)
                latest["args"] = args
            self._record_calibration(name, cfg, latest, result, [x for kv in result["settings"].items() for x in kv])
            if result["applied"]:
                _runconfig.save(cfg_path, latest)
            with self._lock:
                self._cal_states.pop(name, None)
        except Exception as exc:
            with self._lock:
                self._cal_states[name] = {"running": None, "error": str(exc)}
        finally:
            timer.cancel()
            with self._lock:
                self._cal_running = None

    def _post_models_calibrate_cancel(self, _req: dict) -> tuple[int, dict]:
        with self._lock:
            active = self._cal_running is not None
            if active:
                self._cal_cancel.set()
        return 200, {"cancelled": active}

    # ------------------------------------------------------------------ Card management
    def _card_template_source(self, entry: dict) -> tuple[str | None, str | None]:
        gguf_path = entry.get("path")
        if gguf_path and Path(gguf_path).exists():
            tpl = _read_gguf_chat_template(Path(gguf_path))
            if tpl:
                return tpl, hashlib.sha256(tpl.encode("utf-8")).hexdigest()
        cfg = _runconfig.load(entry["config"])
        tok_dir = cfg.get("tokenizer")
        if tok_dir:
            jinja = Path(tok_dir) / "chat_template.jinja"
            if jinja.exists():
                tpl = jinja.read_text(encoding="utf-8")
                return tpl, hashlib.sha256(tpl.encode("utf-8")).hexdigest()
        return None, None

    def _post_cards_template(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required")
        entry = self._find_entry(name)
        if entry is None:
            return 404, {"error": {"message": f"no model card named {name!r}"}}

        cfg_path = Path(entry["config"])
        cfg = _runconfig.load(cfg_path)
        # Inkling 2: the server always renders through serve/inkling.py (parity-tested against the official
        # chat_template.jinja); template_mode is never read for this family, so the choice is not offered.
        if cfg.get("runtime") in ("inkling-llama", *_NATIVE_INKLING) or cfg.get("arch") in ("inkling2", "inkling2_loop"):
            if "mode" in req:
                raise ValueError("Inkling 2 uses KeeFerence's built-in template; there is no choice to save")
            return 200, {"mode": "builtin", "fixed": True, "available": False, "sha256": "", "source": "",
                         "risks": [], "needs_review": False,
                         "note": "Built-in Inkling 2 template (serve/inkling.py, checked against the official "
                                 "chat_template.jinja). It writes the reasoning effort and the image tokens; "
                                 "there is nothing to choose here."}
        source, sha = self._card_template_source(entry)
        available = source is not None and sha is not None

        if "mode" in req:
            mode = req.get("mode")
            if mode not in ("frontend", "embedded"):
                raise ValueError("mode must be 'frontend' or 'embedded'")
            if mode == "embedded":
                if not available:
                    raise ValueError("this model has no readable embedded chat template")
                if not req.get("acknowledge"):
                    raise ValueError("acknowledge reviewing the embedded template before saving")
                if req.get("sha256") != sha:
                    raise ValueError("template SHA-256 mismatch; inspect the template again")
                cfg["template_mode"] = "embedded"
                cfg["template_sha256"] = sha
            else:
                cfg["template_mode"] = "frontend"
                cfg.pop("template_sha256", None)
            _runconfig.save(cfg_path, cfg)

        mode = str(cfg.get("template_mode") or "frontend")
        needs_review = bool(mode == "embedded" and sha and cfg.get("template_sha256") != sha)
        return 200, {
            "mode": mode,
            "available": available,
            "sha256": sha or "",
            "source": source or "",
            "risks": _scan_template_risks(source) if source else [],
            "needs_review": needs_review,
        }

    def _post_cards_add(self, req: dict) -> tuple[int, dict]:
        folder_raw = req.get("folder")
        file_raw = req.get("file")
        if not isinstance(folder_raw, str) or not folder_raw.strip():
            raise ValueError("folder is required")
        prob = _folders_mod.problem(folder_raw)
        if prob:
            raise ValueError(prob)
        folder = Path(folder_raw).expanduser().resolve()
        if not folder.is_dir():
            raise ValueError(f"folder does not exist: {folder}")

        target_file: Path | None = None
        if isinstance(file_raw, str) and file_raw.strip():
            cand = folder / file_raw
            if not cand.exists() and not cand.name.lower().endswith(".gguf"):
                cand = folder / f"{file_raw}.gguf"
            if not cand.exists():
                raise ValueError(f"model file not found: {cand}")
            target_file = cand
        else:
            ggufs = sorted(folder.glob("*.gguf"))
            if ggufs:
                target_file = ggufs[0]

        card_id = _slug(req.get("name") or (target_file.stem if target_file else folder.name))
        dest_cfg = self.configs_dir / f"keefer-{card_id}.json"
        if dest_cfg.exists():
            card_id = f"{card_id}-{int(time.time()) % 10000}"
            dest_cfg = self.configs_dir / f"keefer-{card_id}.json"

        # Reuse template executable / lib_dirs / tokenizer heuristics from current config if available
        base_cfg: dict = {}
        active_cfg = self.active_config_path
        if active_cfg and Path(active_cfg).exists():
            try:
                base_cfg = json.loads(Path(active_cfg).read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                base_cfg = {}

        profile = str(req.get("profile") or _guess_profile_from_text(target_file.name if target_file else folder.name))
        gguf_arch: str | None = None
        if target_file is not None and target_file.suffix.lower() == ".gguf":
            try:
                from tools import gguf_reader
                raw_arch = gguf_reader.GGUFFile(target_file).metadata.get("general.architecture")
                if isinstance(raw_arch, str) and raw_arch.strip():
                    gguf_arch = raw_arch.strip()
            except Exception:
                gguf_arch = None
        if gguf_arch in ("inkling2", "inkling2_loop"):
            raise ValueError("Inkling 2 Mini runs on its own engines: use Downloads > Inkling 2 Mini, pick the engine "
                             "and quantization there; files already in that folder are reused, not downloaded again.")
        args: list[str] = []
        if target_file is not None:
            args.extend(["--model", str(target_file)])
        else:
            args.extend(["--pack", str(folder)])
        args.extend(["--max-context", "32768", "--kv", "int8", "--spec", "4", "--spec-min-p", "0.5"])

        mtp_dir = folder / "mtp" / "rt"
        mtp_ggufs = sorted(folder.glob("mtp-*.gguf"))
        draft_info: dict | None = {"kind": "folder", "path": None, "in_file": False}
        if mtp_dir.is_dir():
            args.extend(["--mtp", str(mtp_dir)])
            draft_info = {"kind": "folder", "path": str(mtp_dir), "in_file": False}
        elif mtp_ggufs:
            args.extend(["--mtp", str(mtp_ggufs[0])])
            draft_info = {"kind": "file", "path": str(mtp_ggufs[0]), "in_file": False}

        tok_path = str(folder / "tokenizer") if (folder / "tokenizer").is_dir() else str(base_cfg.get("tokenizer") or folder)
        cfg = {
            "exe": base_cfg.get("exe") or "component:strata-engine",
            "args": args,
            "cwd": str(_ROOT),
            "tokenizer": tok_path,
            "model_name": card_id,
            "display_name": req.get("name") or (target_file.stem if target_file else folder.name),
            "arch": gguf_arch or _arch_for_profile(profile),
            "port": int(base_cfg.get("port") or 9945),
            "host": base_cfg.get("host") or "0.0.0.0",
            "fit_max_tokens": True,
            "switch_on_request": True,
        }
        if base_cfg.get("lib_dirs"):
            cfg["lib_dirs"] = base_cfg["lib_dirs"]
        try:
            cfg = self._ensure_qwen_pack(cfg, base_cfg)
        except Exception as e:
            return 503, {"error": {"message": str(e)}}
        _atomic_write_json(dest_cfg, cfg)
        if getattr(self.svc, "hybrid", None) is not None:
            self.svc.hybrid.models(force=True)
        return 200, {"name": card_id, "draft": draft_info, "config": str(dest_cfg)}

    def _post_cards_folder(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        folder_raw = req.get("folder")
        if not isinstance(name, str) or not isinstance(folder_raw, str):
            raise ValueError("name and folder are required")
        prob = _folders_mod.problem(folder_raw)
        if prob:
            raise ValueError(prob)
        folder = Path(folder_raw).expanduser().resolve()
        if not folder.is_dir():
            raise ValueError(f"folder does not exist: {folder}")

        entry = self._find_entry(name)
        if entry is None:
            return 404, {"error": {"message": f"no model card named {name!r}"}}

        cfg_path = Path(entry["config"])
        cfg = _runconfig.load(cfg_path)
        args = [str(x) for x in (cfg.get("args") or [])]

        gguf = None
        if entry.get("path"):
            cand = folder / Path(entry["path"]).name
            if cand.exists():
                gguf = cand
        if gguf is None:
            ggufs = sorted(folder.glob("*.gguf"))
            gguf = ggufs[0] if ggufs else None

        if _get_arg(args, "--pack") is not None:
            if (folder / "native_experts.txt").exists() or (folder / "index.txt").exists():
                args = _set_arg(args, "--pack", str(folder))
            elif (folder / "pack" / "native_experts.txt").exists() or gguf is not None:
                args = _set_arg(args, "--pack", str(folder / "pack"))
            else:
                args = _set_arg(args, "--pack", str(folder))
        if gguf is not None:
            if _get_arg(args, "--native") is not None:
                args = _set_arg(args, "--native", str(gguf))
            elif _get_arg(args, "--model") is not None or _get_arg(args, "--pack") is None:
                args = _set_arg(args, "--model", str(gguf))
        if (folder / "tokenizer" / "vocab.json").exists():
            cfg["tokenizer"] = str(folder / "tokenizer")
        elif (folder / "vocab.json").exists():
            cfg["tokenizer"] = str(folder)

        cfg["args"] = args
        try:
            cfg = self._ensure_qwen_pack(cfg)
        except Exception as e:
            return 503, {"error": {"message": str(e)}}
        _runconfig.save(cfg_path, cfg)
        if getattr(self.svc, "hybrid", None) is not None:
            self.svc.hybrid.models(force=True)
        return 200, {"name": self._entry_card_name(entry), "folder": str(folder)}

    def _post_cards_mtp(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        folder_raw = req.get("folder")
        file_raw = req.get("file")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required")
        entry = self._find_entry(name)
        if entry is None:
            return 404, {"error": {"message": f"no model card named {name!r}"}}

        cfg_path = Path(entry["config"])
        cfg = _runconfig.load(cfg_path)
        args = [str(x) for x in (cfg.get("args") or [])]
        if cfg.get("runtime") in _INKLING_DRAFTERS:
            return self._point_inkling_drafter(entry, cfg_path, cfg, args, req)
        if cfg.get("runtime") in ("strata-inkling-native", _inkling.RUNTIME):
            raise ValueError("This engine has no separate drafter file to point at")
        if req.get("clear"):
            args = _set_arg(args, "--mtp", None)
            cfg["mtp"] = False
            draft = {"kind": "folder", "path": None, "in_file": False}
        else:
            if not isinstance(folder_raw, str) or not folder_raw.strip():
                raise ValueError("folder is required")
            prob = _folders_mod.problem(folder_raw)
            if prob:
                raise ValueError(prob)
            base = Path(folder_raw).expanduser().resolve()
            if not base.exists():
                raise ValueError(f"path does not exist: {base}")
            target = (base / str(file_raw)).resolve() if isinstance(file_raw, str) and file_raw.strip() else base
            if (target / "mtp" / "rt").is_dir():
                target = target / "mtp" / "rt"
            if not target.exists():
                raise ValueError(f"MTP draft path does not exist: {target}")
            args = _set_arg(args, "--mtp", str(target))
            cfg["mtp"] = True
            kind = "file" if target.is_file() else "folder"
            draft = {"kind": kind, "path": str(target), "in_file": False}

        cfg["args"] = args
        _runconfig.save(cfg_path, cfg)
        if getattr(self.svc, "hybrid", None) is not None:
            self.svc.hybrid.models(force=True)
        return 200, {"name": self._entry_card_name(entry), "draft": draft}

    def _point_inkling_drafter(self, entry: dict, cfg_path: Path, cfg: dict, args: list[str],
                               req: dict) -> tuple[int, dict]:
        """maya-ik2 (`--draft mtp.safetensors`) and XQ (`--dspark <dflash>.gguf`): the DSpark drafter's file.
        Pointing at a file turns drafting on (from the next start); clear forgets the file."""
        flag, off_key, suffixes = _INKLING_DRAFTERS[cfg["runtime"]]
        if req.get("clear"):
            args = _set_arg(args, flag, None)
            cfg.pop(off_key, None)
        else:
            folder_raw, file_raw = req.get("folder"), req.get("file")
            if not isinstance(folder_raw, str) or not folder_raw.strip():
                raise ValueError("folder is required")
            prob = _folders_mod.problem(folder_raw)
            if prob:
                raise ValueError(prob)
            base = Path(folder_raw).expanduser().resolve()
            target = (base / str(file_raw)).resolve() if isinstance(file_raw, str) and file_raw.strip() else base
            if not target.is_file() or target.suffix.lower() not in suffixes:
                raise ValueError("Pick the drafter file itself (" + ", ".join("*" + s for s in suffixes) + ")")
            if cfg["runtime"] == "xolotl-inkling-xq":
                try:
                    from tools import gguf_reader
                    arch = gguf_reader.GGUFFile(target).metadata.get("general.architecture")
                except Exception:
                    arch = None
                if arch != "dflash":
                    raise ValueError("Not a DSpark drafter GGUF (general.architecture must be dflash)")
            args = _set_arg(args, flag, str(target))
            cfg.pop(off_key, None)
        cfg["args"] = args
        _runconfig.save(cfg_path, cfg)
        if getattr(self.svc, "hybrid", None) is not None:
            self.svc.hybrid.models(force=True)
        return 200, {"name": self._entry_card_name(entry), "draft": self._draft_view(cfg, args, None)}

    def _post_cards_remove(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required")
        entry = self._find_entry(name)
        if entry is None:
            return 404, {"error": {"message": f"no model card named {name!r}"}}
        card_id = self._entry_card_name(entry)
        stopping = False
        if entry.get("current") and self.svc.loaded():
            r = self.svc.unload()
            stopping = r == "busy"
            if stopping:
                return 409, {"error": {"message": "cannot remove while a request is running"}}

        cfg_path = Path(entry["config"])
        removed_path = cfg_path.with_name(cfg_path.name + ".removed")
        cfg_path.replace(removed_path)
        if getattr(self.svc, "hybrid", None) is not None:
            self.svc.hybrid.models(force=True)
        return 200, {"removed": True, "stopping": stopping, "name": card_id}

    def _post_cards_delete_begin(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required")
        entry = self._find_entry(name)
        if entry is None:
            return 404, {"error": {"message": f"no model card named {name!r}"}}
        card_id = self._entry_card_name(entry)
        code = secrets.token_hex(3).upper()
        with self._lock:
            self._delete_codes[card_id] = (code, time.time() + 300.0)
        return 200, {"code": code, "name": card_id}

    def _post_cards_delete(self, req: dict) -> tuple[int, dict]:
        name = req.get("name")
        code = str(req.get("code") or "").strip().upper()
        if not req.get("permanent"):
            raise ValueError("permanent confirmation is required")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required")
        entry = self._find_entry(name)
        if entry is None:
            return 404, {"error": {"message": f"no model card named {name!r}"}}
        card_id = self._entry_card_name(entry)

        with self._lock:
            expected = self._delete_codes.get(card_id)
            if not expected or expected[1] < time.time() or expected[0] != code:
                return 403, {"error": {"message": "invalid or expired confirmation code"}}
            self._delete_codes.pop(card_id, None)

        if entry.get("current") and self.svc.loaded():
            return 409, {"error": {"message": "stop the running model before deleting it"}}

        # Safety guard: only delete model files that live strictly inside downloads_root
        files_removed = 0
        bytes_removed = 0
        dl_root = self._downloads_root().resolve()
        model_path = Path(entry["path"]).resolve() if entry.get("path") else None
        pack_path = Path(entry["pack"]).resolve() if entry.get("pack") else None
        target_dir = model_path.parent if model_path is not None and model_path.exists() else (
            pack_path if pack_path is not None and pack_path.exists() else None
        )
        if target_dir is not None:
            try:
                target_dir.relative_to(dl_root)
                is_under_dl = target_dir != dl_root
            except ValueError:
                is_under_dl = False
            if is_under_dl and "Xolotl" not in target_dir.parts:
                for p in list(target_dir.rglob("*")):
                    if p.is_file():
                        bytes_removed += p.stat().st_size
                        files_removed += 1
                shutil.rmtree(target_dir)

        Path(entry["config"]).unlink(missing_ok=True)
        if getattr(self.svc, "hybrid", None) is not None:
            self.svc.hybrid.models(force=True)
        return 200, {"files": files_removed, "bytes": bytes_removed, "download_removed": files_removed > 0}

    # ------------------------------------------------------------------ Folders
    def _post_folders(self, req: dict) -> tuple[int, dict]:
        raw_path = req.get("path")
        dl_root = self._downloads_root()
        if not raw_path:
            candidates = [
                ("KeeFerence downloads", dl_root),
                ("Home", Path.home()),
                ("Configs", self.configs_dir),
                ("Root /", Path("/")),
            ]
            seen: set[str] = set()
            volumes: list[dict] = []
            for label, cand in candidates:
                resolved = str(cand.resolve()) if cand.exists() else str(cand)
                if resolved in seen:
                    continue
                seen.add(resolved)
                info = _disk_info(cand)
                volumes.append({
                    "path": str(cand),
                    "label": label,
                    "free_bytes": info["free_bytes"],
                    "total_bytes": info["total_bytes"],
                })
            return 200, {"volumes": volumes}

        if not isinstance(raw_path, str):
            raise ValueError("path must be a string")
        prob = _folders_mod.problem(raw_path)
        if prob:
            raise ValueError(prob)
        target = Path(raw_path).expanduser().resolve()
        if not target.is_dir():
            raise ValueError(f"not a folder: {target}")

        entries: list[dict] = []
        items = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        truncated = len(items) > 300
        for p in items[:300]:
            if p.name.startswith("."):
                continue
            if p.is_dir():
                entries.append({"name": p.name, "folder": True})
            elif p.is_file() and (p.suffix.lower() in (".gguf", ".safetensors") or p.name in ("manifest.json", "vocab.json")):
                try:
                    sz = p.stat().st_size
                except OSError:
                    sz = 0
                entries.append({"name": p.name, "folder": False, "bytes": sz})

        info = _disk_info(target)
        return 200, {
            "path": str(target),
            "parent": str(target.parent) if target.parent != target else None,
            "free_bytes": info["free_bytes"],
            "total_bytes": info["total_bytes"],
            "entries": entries,
            "truncated": truncated,
        }

    def _post_folders_new(self, req: dict) -> tuple[int, dict]:
        parent_raw = req.get("parent")
        name_raw = str(req.get("name") or "").strip()
        if not isinstance(parent_raw, str) or not parent_raw.strip():
            raise ValueError("parent is required")
        if not _SAFE_FOLDER_NAME_RE.match(name_raw) or name_raw in (".", ".."):
            raise ValueError("invalid folder name")
        prob = _folders_mod.problem(parent_raw)
        if prob:
            raise ValueError(prob)
        parent = Path(parent_raw).expanduser().resolve()
        if not parent.is_dir():
            raise ValueError(f"parent folder does not exist: {parent}")
        target = parent / name_raw
        target.mkdir(parents=False, exist_ok=True)
        return 200, {"path": str(target)}

    def _post_folders_private(self, req: dict) -> tuple[int, dict]:
        raw = req.get("path")
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("path is required")
        prob = _folders_mod.problem(raw)
        if prob:
            raise ValueError(prob)
        target = Path(raw).expanduser().resolve()
        if not target.is_dir():
            raise ValueError(f"folder does not exist: {target}")
        os.chmod(target, 0o700)
        return 200, {"path": str(target)}

    def _post_folders_sharing(self, req: dict) -> tuple[int, dict]:
        settings = self._load_settings()
        if "shared" in req or "network" in req:
            if "shared" in req:
                settings["folders_shared"] = bool(req["shared"])
            if "network" in req:
                settings["folders_network"] = bool(req["network"])
            self._save_settings(settings)
        return 200, {
            "shared": bool(settings["folders_shared"]),
            "network": bool(settings["folders_network"]),
            "running": bool(settings["folders_shared"]),
            "network_running": bool(settings["folders_network"]),
            "editable": True,
        }

    # ------------------------------------------------------------------ Downloads (hfdownloader)
    def _xq_runtime(self, *, required: bool = True) -> dict | None:
        # Machine-local settings, never a user-supplied executable in the download request.
        try:
            data = json.loads((self.configs_dir / "inkling-xq-runtime.json").read_text(encoding="utf-8"))
            exe, tok = Path(data["exe"]), Path(data["tokenizer"])
            gpu = data.get("gpu", 0)
            if (not exe.is_absolute() or not exe.is_file() or not os.access(exe, os.X_OK)
                    or not tok.is_absolute() or not all((tok / f).is_file() for f in
                        ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json"))
                    or type(gpu) is not int or gpu < 0):
                raise ValueError("invalid native runtime settings")
            return {"exe": str(exe), "tokenizer": str(tok), "gpu": gpu}
        except (OSError, ValueError, TypeError, KeyError):
            if required:
                raise ValueError("Configure the native Xolotl Inkling executable and tokenizer before creating an XQ card.") from None
            return None

    def _xq_link(self, req: dict) -> dict:
        item = next(c for c in self._catalog if c.get("id") == _XQ_ID)
        repo, rev, paths = _custom_download_source({**req, "profile": None})
        if (repo.lower() != item["repo"].lower() or rev not in ("main", item["revision"])
                or paths != [item["files"][0]["path"]] or req.get("extra_urls")):
            raise ValueError("The native XQ profile requires the supported IndrasMirror Inkling-2-Mini-XQ-Uncensored GGUF.")
        self._xq_runtime()
        return item

    def _install_xq_card(self, model: Path, projector: Path | None, existing_cfg: str | None) -> None:
        path = Path(existing_cfg) if existing_cfg else self.configs_dir / f"keefer-{_XQ_ID}.json"
        runtime = self._xq_runtime()
        already_exists = path.exists()
        if already_exists:
            cfg = _runconfig.load(path)
            if (cfg.get("runtime") != "xolotl-inkling-xq"
                    or _get_arg(cfg.get("args") or [], "--native") != str(model)):
                raise ValueError("The existing XQ card points at a different runtime or model file.")
        else:
            if existing_cfg:
                raise ValueError("The original XQ card was removed during the download.")
            cfg = {**runtime, "runtime": "xolotl-inkling-xq", "arch": "inkling2_loop",
                   "model_name": _XQ_ID, "display_name": "Inkling 2 Mini XQ (Xolotl)",
                   "cwd": str(model.parent), "args": ["--native", str(model), "--context", "262144",
                                                    "--kv-type", "k8v4"],
                   "image_pad": "<|unused_200054|>", "vision_start": "<|content_image|>",
                   "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 64}}
        if projector is not None:
            cfg["args"] = _set_arg(cfg["args"], "--mmproj", str(projector))
            cfg["vision"] = {"in_engine": True, "max_tokens": 1024}
        if already_exists:
            _runconfig.save(path, cfg)
        else:
            _atomic_write_json(path, cfg)
        if getattr(self.svc, "hybrid", None) is not None:
            self.svc.hybrid.models(force=True)

    # ------------------------------------------------------------------ Inkling: engine x quantization variants
    def _maya_runtime(self, entries: list[dict] | None = None, *, required: bool = True) -> dict | None:
        """Machine-local maya-ik2 settings: configs/maya-ik2-runtime.json, else an installed maya-ik2 card (the
        engine build, tokenizer, GPU, engine tuning and Pictures devices of this PC). Never taken from a request."""
        sources: list[dict] = []
        try:
            data = json.loads((self.configs_dir / "maya-ik2-runtime.json").read_text(encoding="utf-8"))
            if isinstance(data, dict):
                sources.append(data)
        except (OSError, ValueError):
            pass
        for e in entries if entries is not None else self._discover_entries(force=False):
            if e.get("runtime") == "maya-ik2":
                try:
                    sources.append(_runconfig.load(Path(e["config"])))
                except (OSError, ValueError):
                    continue
        for data in sources:
            try:
                exe, tok, gpu = Path(data["exe"]), Path(data["tokenizer"]), data.get("gpu", 0)
            except (KeyError, TypeError):
                continue
            if (exe.is_absolute() and exe.is_file() and os.access(exe, os.X_OK) and tok.is_absolute()
                    and (tok / "vocab.json").is_file() and type(gpu) is int and gpu >= 0):
                env = {k: str(v) for k, v in (data.get("env") or {}).items()
                       if isinstance(k, str) and k.startswith("IK2_")}
                devices = [d for d in (data.get("vision_devices") or [])
                           if isinstance(d, dict) and d.get("id") and d.get("exe")]
                return {"exe": str(exe), "tokenizer": str(tok), "gpu": gpu, "env": env,
                        "vision_devices": devices, "vision_device": data.get("vision_device"),
                        "sampling": dict(data.get("sampling") or {}),
                        "reasoning_effort": data.get("reasoning_effort") or "minimal"}
        if required:
            raise ValueError("maya-ik2 is not set up on this PC: build it (deploy/build-maya-ik2.sh), then write "
                             "configs/maya-ik2-runtime.json with its exe, tokenizer and gpu.")
        return None

    _LLAMA_LAB = Path.home() / "KeeFerence-data" / "lab" / "inkling2-b12651"     # deploy/inkling2-dual-gpu.sh prepare

    def _llama_runtime(self, entries: list[dict] | None = None, *, required: bool = True) -> dict | None:
        """Machine-local llama.cpp settings for the two-GPU Inkling card: configs/inkling-llama-runtime.json, an
        installed inkling-llama card, or the build deploy/inkling2-dual-gpu.sh prepare left. Two NVIDIA GPUs."""
        sources: list[dict] = []
        try:
            data = json.loads((self.configs_dir / "inkling-llama-runtime.json").read_text(encoding="utf-8"))
            if isinstance(data, dict):
                sources.append(data)
        except (OSError, ValueError):
            pass
        for e in entries if entries is not None else self._discover_entries(force=False):
            if e.get("runtime") == _inkling.RUNTIME:
                try:
                    sources.append(_runconfig.load(Path(e["config"])))
                except (OSError, ValueError):
                    continue
        try:
            sources.append({"exe": (self._LLAMA_LAB / "server-path").read_text(encoding="utf-8").strip(),
                            "lib_dirs": [p for p in (self._LLAMA_LAB / "lib-path").read_text(encoding="utf-8")
                                         .strip().split(os.pathsep) if p]})
        except OSError:
            pass
        found = None
        for data in sources:
            exe, libs = Path(str(data.get("exe") or "")), data.get("lib_dirs") or []
            devices = data.get("inkling_cuda_devices") or data.get("cuda_devices") or ["0", "1"]
            if (exe.is_absolute() and exe.is_file() and os.access(exe, os.X_OK) and isinstance(libs, list)
                    and all(isinstance(p, str) for p in libs) and isinstance(devices, list) and len(devices) == 2):
                found = {"exe": str(exe), "lib_dirs": libs, "inkling_cuda_devices": [str(d) for d in devices]}
                break
        gpus = len(self.gpus())
        if found is not None and gpus >= 2:
            return found
        if required:
            raise ValueError("llama.cpp is not set up on this PC: run deploy/inkling2-dual-gpu.sh prepare (or write "
                             "configs/inkling-llama-runtime.json with exe and lib_dirs)" if found is None else
                             f"llama.cpp splits Inkling across two NVIDIA GPUs; this PC shows {gpus}.")
        return None

    def _variant_runtime(self, engine: str, entries: list[dict] | None = None, *, required: bool = False) -> dict | None:
        if engine == _qwen4.RUNTIME:
            try:
                return _qwen4.load_runtime(self.configs_dir / "qwen4-poly-runtime.json")
            except (OSError, ValueError) as exc:
                if required:
                    raise ValueError("Set up configs/qwen4-poly-runtime.json with the strata-poly executable and libraries") from exc
                return None
        if engine == "maya-ik2":
            return self._maya_runtime(entries, required=required)
        if engine == "xolotl-inkling-xq":
            return self._xq_runtime(required=required)
        if engine == _inkling.RUNTIME:
            return self._llama_runtime(entries, required=required)
        if required:
            raise ValueError(f"Unknown Inkling engine: {engine}")
        return None

    @staticmethod
    def _xolotl_context(model_bytes: int, gpu_bytes: int | None) -> int:
        """The longest context a Xolotl Inkling card fits on its GPU with k8v4 KV and Vision in the engine.
        Measured on an RTX 3090: the weights in VRAM are the file less ~0.46 GiB kept in RAM; the state is
        ~0.46 GiB plus ~12.8 MiB per 1K tokens (2.10 GiB at 128K, 3.74 GiB at 256K); compute buffers and the
        projector ~1 GiB. 0.8 GiB is left free."""
        gib = 1 << 30
        free = (gpu_bytes if gpu_bytes else 24 * gib) - (model_bytes - 0.46 * gib) - 0.46 * gib - 1.0 * gib - 0.8 * gib
        for ctx in (262144, 131072, 65536, 32768):
            if ctx / 1024 * 12.8 * (1 << 20) <= free:
                return ctx
        return 16384

    def _variant_dest(self, dl_root: Path, v: dict) -> Path:
        """A variant's download folder; engines reading the same files (Xolotl, llama.cpp) share one."""
        return dl_root / str(v.get("folder") or v["id"])

    def _find_variant(self, vid) -> tuple[dict, dict] | None:
        for item in self._catalog:
            for v in item.get("variants") or []:
                if isinstance(v, dict) and v.get("id") == vid:
                    return item, v
        return None

    @staticmethod
    def _local_name(spec: dict) -> str:
        return Path(str(spec.get("as") or spec["path"])).name

    def _variant_row(self, item: dict, *, dl_root: Path, entries: list[dict], states: dict, active: dict | None,
                     free_b: int) -> dict:
        """One Downloads card for a model several engines run: each variant is an engine and a quantization it
        reads, downloaded into its own folder and given its own model card."""
        runtimes = {e["id"]: self._variant_runtime(e["id"], entries) for e in item.get("engines") or []}
        fixes = {_qwen4.RUNTIME: "Set up configs/qwen4-poly-runtime.json to create a Qwen4 card.",
                 "maya-ik2": "maya-ik2 is not set up on this PC (deploy/build-maya-ik2.sh, then one maya-ik2 card or "
                             "configs/maya-ik2-runtime.json); the files can still be downloaded.",
                 "xolotl-inkling-xq": "The Xolotl Inkling engine is not set up on this PC "
                                      "(configs/inkling-xq-runtime.json); the files can still be downloaded.",
                 _inkling.RUNTIME: ("llama.cpp is not set up on this PC (deploy/inkling2-dual-gpu.sh prepare)"
                                    if len(self.gpus()) >= 2 else
                                    f"llama.cpp needs two NVIDIA GPUs; this PC shows {len(self.gpus())}")
                                   + "; the files can still be downloaded."}
        views: list[dict] = []
        for v in item["variants"]:
            vid, engine = str(v["id"]), str(v["engine"])
            local = self._local_name(v["files"][0])
            size = sum(int(f["size"]) for f in v["files"])
            card = next((e for e in entries if e.get("runtime") == engine and e.get("path")
                         and Path(e["path"]).name.lower() == local.lower()), None)
            have = ""
            if card is not None:
                try:
                    Path(card["path"]).resolve().relative_to(dl_root.resolve())
                    have = "downloaded"
                except (OSError, ValueError):
                    have = "local"
            folder = self._variant_dest(dl_root, v)
            files_here = all((folder / self._local_name(f)).is_file() for f in v["files"])
            st = states.get(vid, {})
            state = st.get("state") or ("installed" if have == "downloaded" or files_here else "available")
            ready = runtimes.get(engine) is not None
            views.append({
                "id": vid, "engine": engine, "quant": v.get("quant") or vid, "verified": bool(v.get("verified")),
                "note": " ".join(x for x in (v.get("note") or "", "" if ready else fixes.get(engine, "")) if x),
                "size_bytes": size, "size_known": True, "files": len(v["files"]),
                "state": state, "bytes": int(st.get("bytes") or 0), "total": int(st.get("total") or size),
                "error": st.get("error") or "", "needed_bytes": size, "fits": not free_b or size <= free_b,
                "runnable": ready, "make_card": ready, "have": have,
                "have_card": self._entry_card_name(card) if card else None,
                "folder": str(folder) if files_here else None, "file": Path(local).stem,
                "vision_bytes": int((v.get("mmproj") or {}).get("size") or 0),
                "vision": bool(st["vision"]) if "vision" in st else (bool(card.get("multimodal")) if card else True),
                "mtp_bytes": int((v.get("drafter") or {}).get("size") or 0),
                "mtp": bool(st["mtp"]) if "mtp" in st else True, "mtp_label": "DSpark drafter",
                "download_engine": "internal", "internal_available": True, "internal_only": True,
                "companions_only": False,
            })
        busy = ("queued", "downloading", "verifying", "preparing", "paused", "failed")
        chosen = (next((x for x in views if active and x["id"] == active.get("id")), None)
                  or next((x for x in views if x["state"] in busy), None)
                  or next((x for x in views if x["have_card"]), None)
                  or next((x for x in views if x["runnable"] and x["verified"]), None)
                  or views[0])
        engines = [{"id": e["id"], "label": e.get("label") or e["id"], "available": runtimes.get(e["id"]) is not None,
                    "note": "" if runtimes.get(e["id"]) is not None else fixes.get(e["id"], "")}
                   for e in item.get("engines") or []]
        return {**chosen, "id": str(item["id"]), "variant": chosen["id"], "name": item.get("name") or item["id"],
                "source": item.get("source") or "", "family": item.get("family") or "",
                "group": item.get("group") or item.get("family") or "", "about": item.get("about") or "",
                "repo": item.get("repo") or "", "engines": engines, "variants": views}

    def _start_variant(self, req: dict, dl_root: Path, item: dict, v: dict) -> tuple[int, dict]:
        vid, engine = str(v["id"]), str(v["engine"])
        create_card = req.get("create_card", True) is not False
        if create_card:
            # says what this PC lacks; untick "Make a model card" to download the files only
            self._variant_runtime(engine, required=True)
        files = [dict(f) for f in v["files"]]
        if req.get("vision") and isinstance(v.get("mmproj"), dict):
            files.append(dict(v["mmproj"]))
        if req.get("mtp") and isinstance(v.get("drafter"), dict):
            files.append(dict(v["drafter"]))
        for f in files:      # every file is pinned: commit, size and SHA-256 (the built-in downloader checks them)
            f.setdefault("repo", item["repo"])
            f.setdefault("revision", item["revision"])
            if (not re.fullmatch(r"[0-9a-f]{40}", str(f["revision"])) or not int(f.get("size") or 0)
                    or not re.fullmatch(r"[0-9a-f]{64}", str(f.get("sha256") or ""))):
                raise ValueError("This variant is not pinned (commit, size, SHA-256); it cannot be downloaded")
        dest = self._variant_dest(dl_root, v).resolve()
        if not dest.is_relative_to(dl_root.resolve()) or dest == dl_root.resolve():
            raise ValueError("The download folder must stay inside the selected downloads folder.")
        needed = sum(int(f["size"]) for f in files if not (dest / self._local_name(f)).is_file())
        free = _disk_info(dl_root)["free_bytes"]
        if free and needed > free:
            raise ValueError(f"Not enough space: {needed / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free.")
        name = f"{item.get('name') or item['id']} {v.get('quant') or ''}".strip()
        total = sum(int(f["size"]) for f in files)
        with self._dl_lock:
            if self._dl_active is not None:
                return 409, {"error": {"message": "another download is already in progress"}}
            self._dl_states[vid] = {"state": "downloading", "bytes": 0, "total": total, "engine": "internal",
                                    "vision": bool(req.get("vision")), "mtp": bool(req.get("mtp")), "dest": str(dest)}
            self._dl_active = {"id": vid, "name": name, "state": "downloading", "bytes": 0, "total": total}
        threading.Thread(target=self._run_variant_worker, args=(vid, name, v, dest, files, create_card),
                         daemon=True).start()
        return 200, {"id": vid, "state": "downloading"}

    def _run_variant_worker(self, dl_id: str, name: str, v: dict, dest: Path, files: list[dict],
                            create_card: bool) -> None:
        spec = {"repo": files[0]["repo"], "revision": files[0]["revision"], "files": files}
        cmd = [sys.executable, str(_ROOT / "tools/keeference_fetch.py"), "--spec", json.dumps(spec), "--dest", str(dest)]
        total = sum(int(f["size"]) for f in files)
        try:
            dest.mkdir(parents=True, exist_ok=True)
            with self._dl_lock:
                if self._dl_states.get(dl_id, {}).get("state") in ("paused", "cancelled"):
                    return
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                self._dl_proc = proc
            started, tail = time.monotonic(), []
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                try:
                    ev = json.loads(line)
                except ValueError:
                    tail = (tail + [line])[-5:] if line else tail
                    continue
                if not isinstance(ev, dict):
                    continue
                done = int(ev.get("downloaded") or 0)
                rate = done / max(0.1, time.monotonic() - started)
                with self._dl_lock:
                    if self._dl_states.get(dl_id, {}).get("state") == "downloading":
                        self._dl_states[dl_id].update(bytes=done, total=total)
                        self._dl_active = {"id": dl_id, "name": name, "state": "downloading", "bytes": done,
                                           "total": total, "rate_bps": rate, "file": Path(str(ev.get("path") or "")).name,
                                           "eta_s": int((total - done) / rate) if rate > 0 and total > done else None}
            proc.stdout.close()
            rc = proc.wait()
            with self._dl_lock:
                self._dl_proc = None
                if self._dl_states.get(dl_id, {}).get("state") in ("paused", "cancelled"):
                    self._dl_active = None
                    return
                if rc:
                    raise ValueError(f"download exited with status {rc}: " + " | ".join(tail)[-600:])
                self._dl_states[dl_id]["state"] = "preparing"
            if create_card:
                local = {self._local_name(f) for f in files}

                def fetched(spec) -> Path | None:
                    return dest / self._local_name(spec) if isinstance(spec, dict) and self._local_name(spec) in local else None

                self._install_variant_card(v, dest / self._local_name(v["files"][0]),
                                           projector=fetched(v.get("mmproj")), drafter=fetched(v.get("drafter")))
            with self._dl_lock:
                self._dl_active = None
                self._dl_states[dl_id].update(state="ready" if create_card else "installed", bytes=total, total=total)
        except Exception as e:
            with self._dl_lock:
                self._dl_proc = None
                self._dl_active = None
                self._dl_states[dl_id] = {"state": "failed", "error": str(e)}

    def _install_variant_card(self, v: dict, model: Path, *, projector: Path | None, drafter: Path | None) -> str:
        if v["engine"] != _qwen4.RUNTIME:
            return self._install_inkling_card(v, model, projector=projector, drafter=drafter)
        card_id = str(v["id"])
        path = self.configs_dir / f"keefer-{card_id}.json"
        if not path.exists():
            rt = self._variant_runtime(_qwen4.RUNTIME, required=True)
            _atomic_write_json(path, _qwen4.make_card(rt, model, card_id, v["quant"]))
        else:
            old = _runconfig.load(path)
            old_model = _get_arg(old.get("args") or [], "--model")
            if old.get("runtime") != _qwen4.RUNTIME or not old_model or Path(old_model).resolve() != model.resolve():
                raise ValueError(f"A different card named {card_id} already exists; remove it first.")
        if getattr(self.svc, "hybrid", None) is not None:
            self.svc.hybrid.models(force=True)
        return card_id

    def _install_inkling_card(self, v: dict, model: Path, *, projector: Path | None, drafter: Path | None) -> str:
        """An existing Inkling card keeps its settings; only companion files are added."""
        engine, card_id = str(v["engine"]), str(v["id"])
        if not model.is_file():
            raise ValueError(f"The model file is missing: {model}")
        path = self.configs_dir / f"keefer-{card_id}.json"
        quant = v.get("quant") or card_id
        if engine == "maya-ik2":
            rt = self._maya_runtime(required=True)
            args = ["--model", str(model), "--max-context", "262144", "--chunk", "2048"]
            if drafter is not None:
                args += ["--draft", str(drafter)]
            cfg = {"exe": rt["exe"], "cwd": str(model.parent), "tokenizer": rt["tokenizer"], "gpu": rt["gpu"],
                   "runtime": "maya-ik2", "arch": v.get("arch") or "inkling2", "model_name": card_id,
                   "display_name": f"Inkling 2 Mini {quant} (maya-ik2)", "args": args,
                   "env": dict(rt["env"]) or {"IK2_KV": "fp8"},
                   "sampling": rt["sampling"] or {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0},
                   "reasoning_effort": rt["reasoning_effort"], "reasoning_loop_recovery": "wrap",
                   "image_pad": "<|unused_200054|>", "vision_start": "<|content_image|>"}
            if projector is not None:
                cfg["vision_disabled"] = {"mmproj": str(projector), "model": str(model)}
                if rt["vision_devices"]:
                    cfg["vision_devices"] = rt["vision_devices"]
                    ids = [str(d["id"]) for d in rt["vision_devices"]]
                    pick = rt["vision_device"] if rt["vision_device"] in ids else ids[0]
                    cfg = self._apply_maya_options(cfg, {"vision": pick})
        elif engine == _inkling.RUNTIME:
            rt = self._llama_runtime(required=True)
            cfg = {"exe": rt["exe"], "lib_dirs": rt["lib_dirs"], "inkling_cuda_devices": rt["inkling_cuda_devices"],
                   "runtime": _inkling.RUNTIME, "arch": _inkling.ARCH, "model_name": card_id,
                   "display_name": f"Inkling 2 Mini {quant} (llama.cpp)", "cwd": str(model.parent),
                   "args": ["--model", str(model)], "inkling_context": 262144, "inkling_kv": "auto",
                   "inkling_generation": {"thinking": "minimal"}}
            if projector is not None:
                cfg["inkling_mmproj"] = str(projector)
        else:
            rt = self._xq_runtime(required=True)
            gpu = next((g for g in self.gpus() if g.get("index") == rt.get("gpu", 0)), None)
            ctx = self._xolotl_context(model.stat().st_size, int(gpu["mem_bytes"]) if gpu else None)
            args = ["--native", str(model), "--context", str(ctx), "--kv-type", "k8v4"]
            cfg = {**rt, "runtime": "xolotl-inkling-xq", "arch": v.get("arch") or "inkling2_loop",
                   "model_name": card_id, "display_name": f"Inkling 2 Mini {quant} (Xolotl)", "cwd": str(model.parent),
                   "args": args, "image_pad": "<|unused_200054|>", "vision_start": "<|content_image|>",
                   "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 64}, "reasoning_effort": "minimal",
                   "reasoning_loop_recovery": "wrap"}
            if projector is not None:
                cfg["args"] = _set_arg(cfg["args"], "--mmproj", str(projector))
                cfg["vision"] = {"in_engine": True, "max_tokens": 1024}
        if path.exists():
            old = _runconfig.load(path)
            old_model = _get_arg(old.get("args") or [], "--model") or _get_arg(old.get("args") or [], "--native")
            if old.get("runtime") != engine or not old_model or Path(old_model).resolve() != model.resolve():
                raise ValueError(f"A different card named {card_id} already exists; remove it first.")
            if projector is not None and not (old.get("vision") or old.get("vision_disabled")):
                for key in ("vision", "vision_disabled", "vision_devices", "vision_device"):
                    if key in cfg:
                        old[key] = cfg[key]
                if engine == "xolotl-inkling-xq":
                    old["args"] = _set_arg(list(old.get("args") or []), "--mmproj", str(projector))
            if projector is not None and engine == _inkling.RUNTIME and not old.get("inkling_mmproj"):
                old["inkling_mmproj"] = str(projector)
                if "GGML_VK_VISIBLE_DEVICES" in cfg.get("env", {}):
                    old.setdefault("env", {})["GGML_VK_VISIBLE_DEVICES"] = cfg["env"]["GGML_VK_VISIBLE_DEVICES"]
            if drafter is not None and engine == "maya-ik2" and not (_get_arg(old.get("args") or [], "--draft")
                                                                      or old.get("maya_disabled_draft")):
                old["args"] = _set_arg(list(old.get("args") or []), "--draft", str(drafter))
            _runconfig.save(path, old)
        else:
            _atomic_write_json(path, cfg)
        if getattr(self.svc, "hybrid", None) is not None:
            self.svc.hybrid.models(force=True)
        return card_id

    def _post_downloads_link(self, req: dict) -> tuple[int, dict]:
        if req.get("profile") == _XQ_PROFILE:
            item = self._xq_link(req)
            folder = Path(req["folder"]).expanduser() if req.get("folder") else self._downloads_root()
            model = item["files"][0]
            size = model["size"]
            free = _disk_info(folder)["free_bytes"]
            return 200, {"confirm": {"name": item["name"], "repo": item["repo"],
                                    "revision": item["revision"], "commit": item["revision"],
                                    "files": [{"path": model["path"], "size": size}],
                                    "size_bytes": size, "needed_bytes": size,
                                    "fits": not free or size <= free, "family": _XQ_PROFILE,
                                    "vision_bytes": item["mmproj"]["size"], "runnable": True}}
        repo, rev, paths = _custom_download_source(req)
        subfile = paths[0] if paths else None
        folder = Path(req["folder"]).expanduser() if req.get("folder") else self._downloads_root()

        cmd = [self._hf_bin, "download", repo, "-b", rev, "--dry-run", "--plan-format", "json"]
        if paths:
            cmd.extend(["--exact", "-F", ",".join(paths)])

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise ValueError((proc.stderr or proc.stdout or f"hfdownloader exited {proc.returncode}").strip())
        try:
            plan = json.loads(proc.stdout)
        except ValueError as e:
            raise ValueError(f"unexpected hfdownloader dry-run output: {e}") from None

        items = plan.get("items") or []
        if paths:
            exact = {it.get("path"): it for it in items}
            missing = [path for path in paths if path not in exact]
            if missing:
                raise ValueError("Files not found at this Hugging Face revision: " + ", ".join(missing))
            items = [exact[path] for path in paths]
        elif not items:
            raise ValueError("no downloadable files found in repository")

        files_out = [{"path": str(it.get("path")), "size": int(it.get("size") or 0)} for it in items]
        total_bytes = sum(f["size"] for f in files_out)
        disk = _disk_info(folder)
        fits = True if disk["free_bytes"] == 0 else (total_bytes <= disk["free_bytes"])
        profile = str(req.get("profile") or "custom")
        name = Path(subfile).stem if subfile else repo.split("/")[-1]
        return 200, {
            "confirm": {
                "name": name,
                "repo": repo,
                "revision": rev,
                "commit": str(plan.get("commit") or rev),
                "files": files_out,
                "size_bytes": total_bytes,
                "needed_bytes": total_bytes,
                "fits": fits,
                "family": profile,
                "runnable": bool(req.get("profile")),
            }
        }

    @staticmethod
    def _model_ggufs(dest_dir: Path) -> list[Path]:
        return sorted(p for p in dest_dir.rglob('*.gguf')
                      if not p.name.lower().startswith(('mmproj', 'mtp-'))
                      and 'mtp' not in (part.lower() for part in p.relative_to(dest_dir).parts[:-1]))

    def _prepare_mtp(self, dl_id: str, name: str, folder: Path, spec: dict) -> bool:
        """Fetch pinned tensor ranges and build the native Qwen3.8 MTP runtime.

        An ownership marker prevents overwriting another application's MTP files.
        The vendored Xolotl fetcher validates HTTP 206/Content-Range and hashes;
        interrupted fetches remain resumable. No unpinned revision is accepted.
        """
        from tools import mtp_fetch
        if spec.get('repo') != 'Qwen/Qwen3.8-Flash-Next' or spec.get('revision') != mtp_fetch.PINNED_REVISION:
            raise ValueError('Unsupported or unpinned MTP draft layer')
        out = folder / 'mtp'
        marker = out / '.keeference-mtp-owned'
        if out.exists() and not marker.is_file() and any(out.iterdir()):
            raise ValueError(f'MTP folder already contains files not owned by KeeFerence: {out}')
        out.mkdir(parents=True, exist_ok=True)
        marker.touch(exist_ok=True)
        rt, gguf = out / 'rt', out / 'mtp-q2_0.gguf'
        total = sum(int(t.get('size') or 0) for t in spec.get('tensors', []))
        env = dict(os.environ)
        env['PYTHONPATH'] = str(_ROOT) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        env['STRATA_MTP_REVISION'] = mtp_fetch.PINNED_REVISION
        env.pop('STRATA_ALLOW_UNPINNED', None)
        env.pop('STRATA_SOURCE', None)
        env['PYTHONUNBUFFERED'] = '1'
        commands = [
            ('mtp', [sys.executable, str(_ROOT / 'tools/mtp_fetch.py'), 'fetch', '--out', str(out)]),
            ('verifying', [sys.executable, str(_ROOT / 'tools/mtp_fetch.py'), 'verify', '--out', str(out)]),
            ('preparing', [sys.executable, str(_ROOT / 'tools/mtp_pack.py'), '--src', str(out), '--experts', 'q2_0', '--out', str(gguf)]),
            ('preparing', [sys.executable, str(_ROOT / 'tools/mtp_rt.py'), '--gguf', str(gguf), '--out', str(rt)]),
        ]
        for phase, cmd in commands:
            with self._dl_lock:
                if self._dl_states.get(dl_id, {}).get('state') in ('paused', 'cancelled'):
                    self._dl_active = None
                    return False
                state = 'downloading' if phase == 'mtp' else phase
                self._dl_states[dl_id].update(state=state, bytes=0, total=total)
                self._dl_active = {'id': dl_id, 'name': name, 'state': state, 'phase': phase,
                                   'file': 'MTP draft layer', 'bytes': 0, 'total': total}
                proc = subprocess.Popen(cmd, cwd=str(_ROOT), env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, bufsize=1)
                self._dl_proc = proc
            tail = []
            with proc.stdout:
                for line in proc.stdout:
                    tail.append(line.strip())
                    tail = tail[-8:]
                    match = re.search(r'MTP draft layer:\s*([\d.]+)\s*/\s*([\d.]+)\s*GB', line)
                    if phase == 'mtp' and match:
                        done = int(float(match.group(1)) * 1e9)
                        with self._dl_lock:
                            if self._dl_active and self._dl_active.get('id') == dl_id:
                                self._dl_active['bytes'] = done
                                self._dl_states[dl_id]['bytes'] = done
            code = proc.wait()
            with self._dl_lock:
                self._dl_proc = None
                if self._dl_states.get(dl_id, {}).get('state') in ('paused', 'cancelled'):
                    self._dl_active = None
                    return False
            if code:
                raise ValueError(f'MTP {phase} failed (exit {code}): ' + ' | '.join(tail)[-600:])
        for required in ('experts.bin', 'dense.bin', 'dense.txt'):
            if not (rt / required).is_file():
                raise ValueError(f'MTP runtime preparation did not produce {required}')
        shutil.copyfile(_ROOT / 'data/draft_vocab.bin', rt / 'draft_vocab.bin')
        (out / '.keeference-mtp-ready').write_text(mtp_fetch.PINNED_REVISION + '\n', encoding='utf-8')
        return True

    def _run_download_worker(self, dl_id: str, name: str, repo: str, rev: str,
                             file_filters: list[str], dest_dir: Path, profile: str,
                             total_expected: int, create_card: bool, vision_spec: dict | None = None,
                             mtp_spec: dict | None = None, transfer_spec: dict | None = None,
                             existing_cfg: str | None = None, exact_files: bool = False) -> None:
        settings = self._load_settings()
        conns = max(1, min(32, int(settings.get("pull_connections") or 8)))
        cmd = [
            self._hf_bin, "--json", "download", repo,
            "-b", rev, "--local-dir", str(dest_dir),
            "-c", str(conns), "--no-manifest",
        ]
        if file_filters:
            if exact_files:
                cmd.append("--exact")
            cmd.extend(["-F", ",".join(file_filters)])
        if transfer_spec is not None:
            cmd = [sys.executable, str(_ROOT / 'tools/keeference_fetch.py'),
                   '--spec', json.dumps(transfer_spec), '--dest', str(dest_dir)]
        if existing_cfg:
            # Add companions to an already installed card without re-fetching
            # or rewriting its potentially large model file.
            cmd = [sys.executable, '-c', 'print("{}")']

        started = time.monotonic()
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            with self._dl_lock:
                self._dl_proc = proc
            done_bytes = 0
            total_bytes = total_expected
            cur_file = file_filters[0] if file_filters else ""

            assert proc.stdout is not None
            error_tail = []
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    error_tail = (error_tail + [line])[-5:]
                    continue
                if isinstance(ev, dict):
                    b = ev.get("downloaded") or ev.get("downloadedBytes") or ev.get("bytes")
                    t = ev.get("totalBytes") or ev.get("total")
                    f = ev.get("path") or ev.get("file") or ev.get("localPath")
                    if f:
                        cur_file = Path(str(f)).name
                    if isinstance(t, (int, float)) and t > 0:
                        total_bytes = int(t)
                    if isinstance(b, (int, float)) and b >= 0:
                        done_bytes = int(b)
                    elapsed = max(0.1, time.monotonic() - started)
                    rate = done_bytes / elapsed if done_bytes > 0 else 0.0
                    eta = int((total_bytes - done_bytes) / rate) if rate > 0 and total_bytes > done_bytes else None
                    with self._dl_lock:
                        if self._dl_states.get(dl_id, {}).get("state") == "downloading":
                            self._dl_states[dl_id].update({"bytes": done_bytes, "total": total_bytes})
                            self._dl_active = {
                                "id": dl_id, "name": name, "state": "downloading",
                                "bytes": done_bytes, "total": total_bytes,
                                "rate_bps": rate, "eta_s": eta, "file": cur_file,
                            }

            proc.stdout.close()
            rc = proc.wait()
            with self._dl_lock:
                self._dl_proc = None
                cur_state = self._dl_states.get(dl_id, {}).get("state")
                if cur_state in ("paused", "cancelled"):
                    self._dl_active = None
                    return
                if rc != 0:
                    self._dl_active = None
                    self._dl_states[dl_id] = {"state": "failed", "bytes": done_bytes, "total": total_bytes,
                                              "error": f"download exited with status {rc}: {' | '.join(error_tail)[-600:]}"}
                    return

            vision_path = None
            if vision_spec:
                # A projector may be in a *different* repository/revision than
                # the model (Gyro is one example); never use the model's repo.
                filename = Path(str(vision_spec['path'])).name
                aux_cmd = [self._hf_bin, '--json', 'download', str(vision_spec['repo']),
                           '-b', str(vision_spec['revision']), '--local-dir', str(dest_dir),
                           '-c', str(conns), '--no-manifest', '-F', filename]
                if transfer_spec is not None:
                    aux_spec = {'repo': vision_spec['repo'], 'revision': vision_spec['revision'],
                                'files': [vision_spec]}
                    aux_cmd = [sys.executable, str(_ROOT / 'tools/keeference_fetch.py'),
                               '--spec', json.dumps(aux_spec), '--dest', str(dest_dir)]
                with self._dl_lock:
                    if self._dl_states.get(dl_id, {}).get('state') in ('paused', 'cancelled'):
                        self._dl_active = None
                        return
                    proc = subprocess.Popen(aux_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    self._dl_proc = proc
                    self._dl_states[dl_id].update(bytes=0, total=int(vision_spec.get('size') or 0))
                    self._dl_active = {'id': dl_id, 'name': name, 'state': 'downloading', 'phase': 'vision',
                                       'file': filename, 'bytes': 0, 'total': int(vision_spec.get('size') or 0)}
                with proc.stdout:
                    for line in proc.stdout:
                        try:
                            ev = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(ev, dict):
                            with self._dl_lock:
                                if self._dl_active and self._dl_active.get('id') == dl_id:
                                    done = int(ev.get('downloaded') or ev.get('downloadedBytes') or 0)
                                    total = int(ev.get('totalBytes') or vision_spec.get('size') or 0)
                                    self._dl_active.update(bytes=done, total=total)
                                    self._dl_states[dl_id].update(bytes=done, total=total)
                rc = proc.wait()
                with self._dl_lock:
                    self._dl_proc = None
                    if self._dl_states.get(dl_id, {}).get('state') in ('paused', 'cancelled'):
                        self._dl_active = None
                        return
                if rc:
                    raise ValueError(f'Vision download failed (hfdownloader exit {rc}); model files were retained')
                with self._dl_lock:
                    self._dl_states[dl_id]['state'] = 'verifying'
                candidates = sorted(p for p in dest_dir.rglob(filename) if p.is_file())
                expected_size = int(vision_spec.get('size') or 0)
                expected_hash = str(vision_spec.get('sha256') or '')
                for candidate in candidates:
                    if expected_size and candidate.stat().st_size != expected_size:
                        continue
                    if expected_hash:
                        h = hashlib.sha256()
                        with candidate.open('rb') as f:
                            for block in iter(lambda: f.read(1024 * 1024), b''):
                                h.update(block)
                        if h.hexdigest().lower() != expected_hash.lower():
                            continue
                    vision_path = candidate
                    break
                if vision_path is None:
                    raise ValueError('Vision file is missing or failed its size/SHA-256 check; model files were retained')

            if existing_cfg:
                existing_args = _runconfig.load(Path(existing_cfg)).get('args') or []
                existing_path = _get_arg(existing_args, '--native') or _get_arg(existing_args, '--model')
                ggufs = [Path(existing_path)] if existing_path and Path(existing_path).is_file() else []
            else:
                ggufs = self._model_ggufs(dest_dir)
            if mtp_spec:
                if not ggufs:
                    raise ValueError('Model GGUF is missing; cannot prepare its MTP')
                if not self._prepare_mtp(dl_id, name, ggufs[0].parent, mtp_spec):
                    return  # pause/cancel; keep the resumable files

            # Create runnable card when requested
            with self._dl_lock:
                self._dl_states[dl_id]['state'] = 'preparing'
            if create_card and profile == _XQ_PROFILE:
                model = dest_dir / file_filters[0]
                if not model.is_file():
                    raise ValueError("The verified XQ GGUF is missing.")
                self._install_xq_card(model, vision_path, existing_cfg)
                with self._dl_lock:
                    self._dl_active = None
                    self._dl_states[dl_id].update(state='ready', bytes=total_bytes, total=total_bytes)
            elif create_card:
                if not ggufs:
                    raise ValueError("Download finished but contains no model GGUF; no runnable card was created")
                card_folder, card_file = ggufs[0].parent, ggufs[0].name
                if existing_cfg:
                    result = {'config': existing_cfg}
                else:
                    code, result = self._post_cards_add({"folder": str(card_folder), "file": card_file,
                                                         "name": dl_id, "profile": profile})
                    if code >= 400:
                        raise ValueError(result.get("error", {}).get("message", "model card preparation failed"))
                if vision_path or (mtp_spec and existing_cfg):
                    cfg_path = Path(result['config'])
                    cfg = _runconfig.load(cfg_path)
                    if vision_path:
                        previous = cfg.get('vision') or cfg.get('vision_disabled') or {}
                        gpu = bool(previous.get('gpu')) if isinstance(previous, dict) else False
                        cfg['vision'] = self._vision_config(cfg, gpu, projector_path=vision_path)
                        cfg['ui_vision_device'] = 'gpu' if gpu else 'cpu'
                        cfg.pop('vision_disabled', None)
                    if mtp_spec and existing_cfg:
                        cfg['args'] = _set_arg(list(cfg.get('args') or []), '--mtp', str(card_folder / 'mtp' / 'rt'))
                        cfg['mtp'] = True
                        cfg.pop('mtp_disabled_path', None)
                    _runconfig.save(cfg_path, cfg)
                    if getattr(self.svc, 'hybrid', None) is not None:
                        self.svc.hybrid.models(force=True)
                with self._dl_lock:
                    self._dl_active = None
                    self._dl_states[dl_id].update(state='ready', bytes=total_bytes, total=total_bytes)
            else:
                with self._dl_lock:
                    self._dl_active = None
                    self._dl_states[dl_id].update(state='installed', bytes=total_bytes, total=total_bytes)
        except Exception as e:
            with self._dl_lock:
                self._dl_proc = None
                self._dl_active = None
                self._dl_states[dl_id] = {"state": "failed", "error": str(e)}

    def _post_downloads_start(self, req: dict) -> tuple[int, dict]:
        with self._dl_lock:
            if self._dl_active is not None:
                return 409, {"error": {"message": "another download is already in progress"}}

        dl_root = Path(req["folder"]).expanduser() if req.get("folder") else self._downloads_root()
        variant = self._find_variant(req.get("id")) if req.get("id") else None
        if variant is not None:
            return self._start_variant(req, dl_root, *variant)
        vision_spec = None
        mtp_spec = None
        transfer_spec = None
        existing_cfg = None
        engine = req.get('engine') or 'hfdownloader'
        if engine not in ('hfdownloader', 'internal'):
            raise ValueError('download engine must be hfdownloader or internal')
        cid = req.get("id")
        if not cid and req.get("url") and req.get("profile") == _XQ_PROFILE:
            cid = self._xq_link(req)["id"]
        if cid:
            entry = next((c for c in self._catalog if c.get("id") == cid), None)
            if entry is None:
                return 404, {"error": {"message": f"unknown catalog download {cid!r}"}}
            repo = str(entry["repo"])
            rev = str(entry.get("revision") or "main")
            if cid == _XQ_ID:
                self._xq_runtime()
                engine = "internal"
            if engine == 'internal':
                pinned_files = entry.get('files') or []
                if not re.fullmatch(r'[0-9a-f]{40}', rev) or not pinned_files or not all(
                    isinstance(f, dict) and f.get('size') and re.fullmatch(r'[0-9a-f]{64}', str(f.get('sha256') or ''))
                    for f in pinned_files
                ):
                    raise ValueError('Built-in downloader requires pinned catalog file sizes and SHA-256 hashes')
                transfer_spec = {'repo': repo, 'revision': rev, 'files': pinned_files}
            exact_files = bool(entry.get("exact_files"))
            files = [f["path"] if exact_files else Path(f["path"]).name
                     for f in (entry.get("files") or []) if isinstance(f, dict) and f.get("path")]
            if req.get("vision"):
                if entry.get('engine') not in ('qwen', _XQ_PROFILE):
                    raise ValueError('Automatic Vision setup is not supported for this model family')
                vision_spec = entry.get('mmproj')
                if not isinstance(vision_spec, dict) or not all(vision_spec.get(k) for k in ('path', 'repo', 'revision')):
                    raise ValueError('No verified Vision companion is available for this catalog model')
            if req.get('mtp'):
                draft_id = entry.get('draft_layer')
                mtp_spec = self._draft_layers.get(draft_id)
                if entry.get('engine') != 'qwen' or draft_id != 'qwen3.8-flash-next-mtp' or not isinstance(mtp_spec, dict):
                    raise ValueError('No supported MTP companion is available for this catalog model')
            name = str(entry.get("name") or cid)
            profile = str(entry.get("family") or "qwen")
            total_expected = sum(int(f.get("size") or 0) for f in (entry.get("files") or []) if isinstance(f, dict))
            create_card = bool(entry.get("runnable", True))
            if req.get('companions_only'):
                if not (vision_spec or mtp_spec):
                    raise ValueError('Select at least one companion')
                wanted = Path(str((entry.get('files') or [{}])[0].get('path') or '')).name.lower()
                matches = [e for e in self._discover_entries(force=True)
                           if e.get('path') and Path(e['path']).name.lower() == wanted
                           and (cid != _XQ_ID or e.get('runtime') == 'xolotl-inkling-xq')]
                if len(matches) != 1:
                    raise ValueError('A unique installed model card is required before adding companions')
                model_path = Path(matches[0]['path']).resolve()
                dest = (dl_root / cid).resolve()
                if not model_path.is_relative_to(dest) or not model_path.is_file():
                    raise ValueError('Companions can only be added to a model in this KeeFerence download folder')
                existing_cfg = str(matches[0]['config'])
                total_expected = 0
        elif req.get("url"):
            if engine == 'internal':
                raise ValueError('Built-in downloader currently supports pinned catalog entries only; use hfdownloader for custom links')
            repo, rev, files = _custom_download_source(req)
            exact_files = True
            subfile = files[0] if files else None
            cid = _slug(Path(subfile).stem if subfile else repo.split("/")[-1])
            name = Path(subfile).stem if subfile else repo.split("/")[-1]
            profile = str(req.get("profile") or _guess_profile_from_text(name))
            total_expected = 0
            create_card = bool(req.get("profile"))
            with self._dl_lock:
                self._custom_entries[cid] = {
                    "id": cid, "name": name, "source": "custom", "family": "custom",
                    "repo": repo, "revision": rev, "files": [{"path": f} for f in files] or 1,
                    "runnable": create_card,
                }
        else:
            raise ValueError("id or url is required")

        dest_dir = dl_root / cid
        if cid == _XQ_ID:
            dest_dir = dest_dir.resolve()
            if not dest_dir.is_relative_to(dl_root.resolve()) or dest_dir == dl_root.resolve():
                raise ValueError("XQ download directory must stay inside the selected downloads folder.")
            pending = ([] if existing_cfg else list(transfer_spec["files"])) + ([vision_spec] if vision_spec else [])
            needed = sum(f["size"] for f in pending if not (dest_dir / f["path"]).is_file())
            free = _disk_info(dl_root)["free_bytes"]
            if free and needed > free:
                raise ValueError("Not enough space for the requested XQ download.")
        with self._dl_lock:
            if self._dl_active is not None:
                return 409, {"error": {"message": "another download is already in progress"}}
            self._dl_states[cid] = {"state": "downloading", "bytes": 0, "total": total_expected,
                                    "vision": bool(req.get("vision")), "mtp": bool(req.get("mtp")), 'engine': engine,
                                    'companions_only': bool(existing_cfg)}
            self._dl_active = {"id": cid, "name": name, "state": "downloading", "bytes": 0, "total": total_expected}

        t = threading.Thread(
            target=self._run_download_worker,
            args=(cid, name, repo, rev, files, dest_dir, profile, total_expected, create_card, vision_spec, mtp_spec, transfer_spec, existing_cfg),
            kwargs={"exact_files": exact_files},
            daemon=True,
        )
        t.start()
        return 200, {"id": cid, "state": "downloading"}

    def _stop_active_download(self, target_state: str, req: dict) -> tuple[int, dict]:
        cid = str(req.get("id") or "")
        with self._dl_lock:
            proc = self._dl_proc
            active_id = (self._dl_active or {}).get("id") or cid
            if cid and active_id and cid != active_id:
                return 409, {'error': {'message': 'A different download is active'}}
            cur = dict(self._dl_states.get(active_id) or {})
            if cur.get('state') in ('verifying', 'preparing'):
                return 409, {'error': {'message': 'Wait for the current verification or preparation step to finish'}}
            cur["state"] = target_state
            self._dl_states[active_id] = cur
            self._dl_active = None
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if target_state == "cancelled" and cur.get("dest"):
            # a variant's folder can hold another engine's verified files: only this transfer's parts go
            for part in Path(cur["dest"]).glob("*.keeference.part"):
                with contextlib.suppress(OSError):
                    part.unlink()
        elif target_state == "cancelled" and active_id and not cur.get('companions_only'):
            partial = self._downloads_root() / active_id
            if partial.is_dir() and partial != self._downloads_root():
                shutil.rmtree(partial, ignore_errors=True)
        return 200, {"id": active_id, "state": target_state}

    def _post_downloads_pause(self, req: dict) -> tuple[int, dict]:
        return self._stop_active_download("paused", req)

    def _post_downloads_cancel(self, req: dict) -> tuple[int, dict]:
        return self._stop_active_download("cancelled", req)

    # ------------------------------------------------------------------ Config / Settings
    def _post_config(self, _req: dict) -> tuple[int, dict]:
        s = self._load_settings()
        host = getattr(self.svc, "host", None) or "0.0.0.0"
        port = getattr(self.svc, "port", None) or 9945
        active_cfg = self.active_config_path
        if active_cfg and Path(active_cfg).exists():
            try:
                cfg = json.loads(Path(active_cfg).read_text(encoding="utf-8-sig"))
                host = cfg.get("host", host)
                port = cfg.get("port", port)
            except (OSError, ValueError):
                pass

        settings_list = [
            {"key": "listener.host", "type": "string", "value": host, "default": "127.0.0.1",
             "help": "Bind address in the active run config"},
            {"key": "listener.port", "type": "integer", "value": int(port), "default": 9945,
             "min": 1, "max": 65535, "help": "HTTP port in the active run config"},
            {"key": "pull.connections", "type": "integer", "value": int(s["pull_connections"]), "default": 8,
             "min": 1, "max": 32, "help": "Per-file concurrent HTTP range connections used by hfdownloader"},
            {"key": "models.downloads_root", "type": "string", "value": s["downloads_root"],
             "default": str(_default_downloads_root()), "help": "Default folder where downloaded models are stored"},
            {"key": "models.default_root", "type": "string", "value": s["default_root"],
             "default": str(_default_downloads_root()), "help": "Initial folder opened by Add a local model"},
            {"key": "logging.engine_output", "type": "boolean", "value": bool(s["debugging"]), "default": False,
             "help": "Record detailed engine output in troubleshooting logs"},
        ]
        return 200, {
            "editable": True,
            "debugging": bool(s["debugging"]),
            "boot": {
                "says": "Managed by systemd (keeference.service) / deploy/run-keeference.sh",
                "change": "systemctl --user status keeference",
            },
            "settings": settings_list,
        }

    def _post_config_settings(self, req: dict) -> tuple[int, dict]:
        values = req.get("values")
        if not isinstance(values, dict):
            raise ValueError("values object is required")
        s = self._load_settings()

        if "pull.connections" in values:
            v = values["pull.connections"]
            n = 8 if v is None else int(v)
            if n < 1 or n > 32:
                raise ValueError("pull.connections must be between 1 and 32")
            s["pull_connections"] = n
        if "models.downloads_root" in values:
            v = values["models.downloads_root"]
            if v is not None:
                prob = _folders_mod.problem(str(v))
                if prob:
                    raise ValueError(prob)
            s["downloads_root"] = str(_default_downloads_root()) if v is None else str(v)
        if "models.default_root" in values:
            v = values["models.default_root"]
            if v is not None:
                prob = _folders_mod.problem(str(v))
                if prob:
                    raise ValueError(prob)
            s["default_root"] = str(_default_downloads_root()) if v is None else str(v)
        if "logging.engine_output" in values:
            s["debugging"] = bool(values["logging.engine_output"]) if values["logging.engine_output"] is not None else False
        self._save_settings(s)

        # Propagate listener host/port changes to active run config if present
        active_cfg = self.active_config_path
        if active_cfg and Path(active_cfg).exists() and any(
            k in values for k in ("listener.host", "listener.port")
        ):
            cfg = _runconfig.load(active_cfg)
            if "listener.host" in values and values["listener.host"] is not None:
                cfg["host"] = str(values["listener.host"])
            if "listener.port" in values and values["listener.port"] is not None:
                p = int(values["listener.port"])
                if p < 1 or p > 65535:
                    raise ValueError("listener.port must be between 1 and 65535")
                cfg["port"] = p
            _runconfig.save(active_cfg, cfg)

        return self._post_config({})
