"""serve/models.py - #38: the models this installation can run, as the serving layer needs them.

The mechanism was never in this fork, which is why `switch_on_request` in a run config was a dead key: nothing
read the list of installed models, so a request could not name another model and the page could not show one.
This module is the list. It is ported from PolyStrata (MIT) `serve/models.py`, with the parts that were
PolyStrata's own directory scan replaced by the registry this fork already has -
`strata_control.models.list_installed()` - so the serving layer, the setup screens and the Terminal agree on
what is installed and on what is wrong with a model. Where the control registry is not reachable (a plain
source checkout, a test), the same configs are found by scanning the install folder.

Reads only: nothing here starts or stops an engine, downloads or repairs anything. The switch lives in
`serve/model_gate.py`; who calls it is serve's business.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# a routed expert's tensors: they stay in the file and are held in VRAM as far as it has room
EXPERT = re.compile(r"\.ffn_(gate|up|down|gate_up)_exps\.weight$")
_seen: dict = {}                                           # (path, size, mtime) -> what a file says of itself


def _arg(args: list, flag: str):
    """The value after `flag` in an engine's argument list, or None."""
    return args[args.index(flag) + 1] if flag in args[:-1] else None


def _gguf(path: Path) -> dict:
    """What a GGUF says of itself: read once per file as it is now."""
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key in _seen:
        return _seen[key]
    from gguf_reader import GGUFFile
    g = GGUFFile(path)
    m = g.metadata
    arch = str(m.get("general.architecture") or "")
    dense = experts = 0
    for t in g.tensors:
        n = t.expected_bytes() or 0
        if EXPERT.search(t.name):
            experts += n
        else:
            dense += n
    parts = int(m.get("split.count") or 1)                 # a split file's other parts hold most of the experts
    out = {
        "arch": arch or "unknown",
        "display_name": m.get("general.name") or m.get("general.basename"),
        "size_label": m.get("general.size_label"),
        "context_trained": m.get(arch + ".context_length"),
        "layers": m.get(arch + ".block_count"),
        "experts": m.get(arch + ".expert_count"),
        "experts_used": m.get(arch + ".expert_used_count"),
        "mtp": bool(m.get(arch + ".nextn_predict_layers")),
        "dense_bytes": dense, "expert_bytes": experts, "parts": parts,
        "types": g.by_type(),
    }
    _seen[key] = out
    return out


def _families() -> dict:
    """The families this build's engine runs: serve's own table, or {} when serve cannot be imported."""
    try:
        from serve import server                                   # noqa: F401 - circular on purpose, at call time
    except Exception:
        return {}
    return dict(getattr(server, "FAMILY_MODEL_NAMES", {}) or {})


FAMILY_PARAMS = {
    "qwen4exp": ("200B", "10B"),
    "qwen35moe": ("35B", "3B"),
}


def _params(label, arch: str | None = None) -> tuple[str | None, str | None]:
    """("35B", "3B") from a size label like "35B-A3B", or family / MoE expert label ("512x56B") fallback."""
    s = str(label or "")
    m = re.match(r"^(\d+(?:\.\d+)?[BMK])(?:-A(\d+(?:\.\d+)?[BMK]))?$", s, re.I)
    if m:
        return (m.group(1), m.group(2))
    if arch and arch in FAMILY_PARAMS:
        return FAMILY_PARAMS[arch]
    m_moe = re.match(r"^\d+x(\d+(?:\.\d+)?[BMK])$", s, re.I)
    if m_moe:
        return (m_moe.group(1), None)
    return (None, None)


def _pack_and_shard_bytes(pack_dir: Path | None, gguf_path: Path | None, g: dict) -> tuple[int, int]:
    """(dense_bytes, total_bytes) from single GGUF, pack manifest (dense.bin + conversions.json), or split shards."""
    dense = int(g.get("dense_bytes") or 0)
    total = (dense + int(g.get("expert_bytes") or 0)) if g.get("parts") == 1 else 0
    if pack_dir is not None:
        dense_bin = pack_dir / "dense.bin"
        if dense_bin.is_file():
            try:
                dense = dense_bin.stat().st_size
            except OSError:
                pass
        conv = pack_dir / "conversions.json"
        if conv.is_file():
            try:
                cdata = json.loads(conv.read_text(encoding="utf-8-sig"))
                shards = cdata.get("source_shards") if isinstance(cdata, dict) else None
                if isinstance(shards, list) and shards:
                    s_total = sum(int(s.get("size") or 0) for s in shards if isinstance(s, dict))
                    if s_total > 0:
                        total = s_total
            except (OSError, ValueError, TypeError):
                pass
    if total == 0 and gguf_path is not None and int(g.get("parts") or 1) > 1:
        m = re.match(r"^(.+)-\d{5}-of-(\d{5})\.gguf$", gguf_path.name)
        if m:
            prefix, count = m.group(1), int(m.group(2))
            part_files = [gguf_path.parent / f"{prefix}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
            if all(p.is_file() for p in part_files):
                try:
                    total = sum(p.stat().st_size for p in part_files)
                except OSError:
                    total = 0
    return dense, total


def _quant(name: str, types: dict) -> str | None:
    """The quantization a file's name states (UD-Q3_K_M, 3.0bit, ...), or else its most common tensor type."""
    m = re.search(r"((?:UD-)?I?Q\d[A-Z0-9_]*|\d(?:\.\d)?bit[\w-]*|APEX[\w-]*|BF16|F16)", name, re.I)
    if m:
        return m.group(1)
    quantized = [t for t in types if t not in ("F32", "F16", "BF16")]
    return quantized[0] if quantized else None


def _aliases(value) -> list[str]:
    """The config's other names for the model (#297: a list, or one comma-separated string); [] for anything else."""
    if isinstance(value, str):
        value = value.split(",")
    return [x.strip() for x in value if isinstance(x, str) and x.strip()] if isinstance(value, list) else []


def describe(config: Path, *, problem: str | None = None, needs_prep: bool | None = None) -> dict | None:
    """The registry's entry for one run config, or None when the file is not a run config.

    `problem` / `needs_prep` come from the control registry when it answered for this config: a model that is
    configured but whose file or component is absent is a `needs-prep`, not a broken one - the queue is what
    can do something about it.
    """
    try:
        cfg = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict) or not cfg.get("exe") or not isinstance(cfg.get("args"), list):
        return None
    args = [str(a) for a in cfg["args"]]
    cwd = Path(cfg.get("cwd") or Path(config).resolve().parent)
    # Xolotl names its weights `--native` (a pack: `--pack` + `--ple-gguf`); PolyStrata's `--model` still works
    model = _arg(args, "--model") or _arg(args, "--native") or _arg(args, "--ple-gguf")
    pack = _arg(args, "--pack")
    pack_path = (Path(pack) if Path(pack).is_absolute() else cwd / pack) if pack else None
    path = None
    if model:
        path = Path(model) if Path(model).is_absolute() else cwd / model
    exe = Path(cfg["exe"]) if Path(cfg["exe"]).is_absolute() else cwd / cfg["exe"]
    from serve import inkling_compat as inkling
    native_inkling = cfg.get("runtime") == inkling.RUNTIME
    ctx = cfg.get("inkling_context", inkling.CONTEXT) if native_inkling else (
        _arg(args, "--max-context") or _arg(args, "--context") or _arg(args, "--ctx"))
    stem = Path(config).stem
    default_id = stem[7:] if stem.startswith(("strata-", "keefer-")) else stem
    e = {
        "id": str(cfg.get("model_name") or default_id),
        "config": str(config),
        "display_name": None, "backend": cfg.get("arch") or None, "arch": None,
        "runtime": cfg.get("runtime"),
        "path": str(path) if path else None, "pack": str(pack_path) if pack_path else None,
        "quantization": None, "params_total": None, "params_active": None,
        "context": int(ctx) if ctx and str(ctx).isdigit() else None,
        "multimodal": bool(cfg.get("vision") or (native_inkling and cfg.get("inkling_mmproj")
                                               and (cwd / cfg["inkling_mmproj"]).is_file())),
        "aliases": _aliases(cfg.get("aliases")),
        "mtp": bool(_arg(args, "--draft-model") or _arg(args, "--mtp")) and "--no-draft" not in args and "--no-mtp" not in args,
        "ram_gb": None, "vram_gb": None,
        "status": "available", "problem": None, "needs_prep": False,
    }
    tok = Path(cfg.get("tokenizer") or "")
    if not exe.exists():
        e["status"], e["problem"], e["needs_prep"] = "unavailable", f"the engine is missing ({exe})", True
    elif native_inkling and (cfg.get("arch") != inkling.ARCH or not path or path.suffix != ".gguf" or not path.is_file()):
        e["status"], e["problem"], e["needs_prep"] = "unavailable", "Inkling requires an installed inkling2_loop GGUF", True
    elif native_inkling and cfg.get("inkling_mmproj") and not (cwd / cfg["inkling_mmproj"]).is_file():
        e["status"], e["problem"], e["needs_prep"] = "unavailable", "Inkling projector is missing", True
    elif not native_inkling and not (tok / "vocab.json").exists():
        e["status"], e["problem"], e["needs_prep"] = "unavailable", f"the tokenizer is missing ({tok})", True
    if path is not None and path.suffix == ".gguf":
        if not path.exists():
            e["status"], e["problem"], e["needs_prep"] = "unavailable", f"the model file is missing ({path})", True
        else:
            try:
                g = _gguf(path)
            except (OSError, ValueError, KeyError) as err:
                e["status"], e["problem"] = "unavailable", f"the model file cannot be read ({err})"
            else:
                e["arch"] = g["arch"]
                e["backend"] = e["backend"] or g["arch"]
                e["display_name"] = g["display_name"]
                e["params_total"], e["params_active"] = _params(g["size_label"], e["arch"])
                e["quantization"] = _quant(path.name, g["types"])
                e["mtp"] = (e["mtp"] or g["mtp"]) and "--no-draft" not in args and "--no-mtp" not in args
                dense_b, total_b = _pack_and_shard_bytes(pack_path, path, g)
                if total_b > 0 and dense_b > 0:
                    # the file is read in place: all of it is file cache at most; VRAM holds the dense whole
                    e["ram_gb"] = round(total_b / 1e9, 1)
                    e["vram_gb"] = {"least": round(dense_b / 1e9 + 1.0, 1),
                                    "all": round(total_b / 1e9 + 1.0, 1)}
                known = _families()
                declared = cfg.get("arch") or cfg.get("backend")
                if native_inkling and g["arch"] != inkling.ARCH:
                    e["status"], e["problem"] = "unavailable", "Inkling requires a Mainline_Support inkling2_loop GGUF"
                elif not native_inkling and known and g["arch"] not in known and declared not in known:
                    e["status"] = "unavailable"
                    e["problem"] = f"no engine in this build runs a '{g['arch']}' model"
                elif declared and known and g["arch"] != declared:
                    e["status"] = "unavailable"
                    e["problem"] = f"the config says '{declared}', the file is '{g['arch']}'"
    if path is not None and path.is_file() and e["status"] == "available":
        shard = re.match(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", path.name, re.I)
        if shard:
            prefix, _, total = shard.groups()
            count = int(total)
            if 1 <= count <= 10000:
                missing = next((path.parent / f"{prefix}-{i:05d}-of-{count:05d}.gguf"
                                for i in range(1, count + 1)
                                if not (path.parent / f"{prefix}-{i:05d}-of-{count:05d}.gguf").is_file()), None)
                if missing:
                    e["status"], e["problem"], e["needs_prep"] = "unavailable", f"model shard is missing ({missing})", True
    if path is None and pack is None and e["status"] == "available":
        e["status"], e["problem"] = "unavailable", "the config names no model (--native, --ple-gguf or --pack)"
    vision = cfg.get("vision")
    if e["status"] == "available" and isinstance(vision, dict) and vision.get("in_engine") is True:
        projector = _arg(args, "--mmproj")
        if not projector or not (cwd / projector).is_file():
            e["status"], e["problem"], e["needs_prep"] = "unavailable", "in-engine Vision projector is missing", True
    elif e["status"] == "available" and isinstance(vision, dict):
        for field in ("exe", "mmproj", "model"):
            value = vision.get(field)
            if not isinstance(value, str) or not value:
                e["status"], e["problem"], e["needs_prep"] = "unavailable", f"vision {field} is not configured", True
                break
            if field == "exe" and value.startswith("component:"):
                continue  # resolved by the engine component loader at start
            file = Path(value) if Path(value).is_absolute() else cwd / value
            if not file.is_file():
                e["status"], e["problem"], e["needs_prep"] = "unavailable", f"vision {field} is missing ({file}); turn Pictures off or restore it", True
                break
    if problem:                                             # what the control registry found, if it looked
        e["status"], e["problem"] = "unavailable", problem
        if needs_prep is not None:
            e["needs_prep"] = bool(needs_prep)
    # the name setup gave it, else the file's own (which can be a converter's leftover), else the id
    e["display_name"] = cfg.get("display_name") or e["display_name"] or e["id"]
    return e


def _from_control() -> list[dict] | None:
    """The installed models as `strata_control.models` reports them, or None when it is not reachable."""
    try:
        from strata_control import models as control
    except Exception:
        return None
    try:
        data = control.list_installed()
    except Exception:
        return None
    out = []
    for m in data.get("models") or []:
        config = m.get("source_config")
        if not config:
            continue
        e = describe(Path(config))
        if e is None:
            continue
        if m.get("component_status") not in (None, "present"):
            missing = ", ".join(str(x.get("code") or x.get("name")) for x in (m.get("missing") or [])[:3])
            codes = ", ".join(str(c) for c in (m.get("issue_codes") or [])[:3])
            e["status"] = "unavailable"
            e["problem"] = missing or codes or "a component of this model is missing"
            e["needs_prep"] = True
        e["install_dir"] = m.get("install_dir")
        e["source_sha256"] = m.get("source_sha256")
        out.append(e)
    return out


def discover(root: Path | str | None = None) -> list[dict]:
    """Every model of the installation, by name. Two configs of one name: the newer file is the model."""
    if root is None:
        control = _from_control()
        if control is not None:
            return sorted(control, key=lambda e: e["id"])
        root = ROOT
    root = Path(root)
    places = [root, root / "configs"] if (root / "configs").is_dir() else [root]
    out: dict[str, dict] = {}
    configs = sorted(
        {
            p
            for place in places
            for pat in ("strata-*.json", "keefer-*.json")
            for p in place.glob(pat)
            if not p.name.endswith(".shared-settings.json")
        },
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for p in configs:
        e = describe(p)
        if e is None or e["id"] in out:
            continue
        out[e["id"]] = e
    return sorted(out.values(), key=lambda e: e["id"])


def find(models: list[dict], name: str) -> dict | None:
    """A model by its name, by a config file's name, or by the one name that contains what was typed."""
    name = name.strip()
    low = name.lower()
    for e in models:
        if low in (e["id"].lower(), Path(e["config"]).name.lower(), Path(e["config"]).stem.lower()):
            return e
    close = [e for e in models if low and low in e["id"].lower()]
    return close[0] if len(close) == 1 else None


def resolve(models: list[dict], name) -> dict | None:
    """#38: the model a request's `model` names: its name, one of its aliases or its config file's name, exactly
    (case aside). Never a part of a name, as find() takes: a client must not start a switch by a name that only
    looks like one of them."""
    if not isinstance(name, str) or not name.strip():
        return None
    low = name.strip().lower()
    for e in models:
        config = Path(e["config"])
        if low in (e["id"].lower(), config.name.lower(), config.stem.lower(), *(a.lower() for a in e.get("aliases", ()))):
            return e
    return None


def line(e: dict, current: str | None = None) -> str:
    """One line of a listing."""
    size = "-".join(x for x in (e["params_total"], "A" + e["params_active"] if e["params_active"] else None) if x)
    vram = e["vram_gb"]
    need = f"VRAM {vram['least']:g}-{vram['all']:g} GB, file {e['ram_gb']:g} GB" if vram else ""
    mark = "*" if e["id"] == current else " "
    what = ", ".join(x for x in (size, e["quantization"], e["backend"], f"context {e['context']}" if e["context"] else "",
                                 "images" if e["multimodal"] else "", "MTP" if e["mtp"] else "", need) if x)
    tail = "" if e["status"] != "unavailable" else f"  [{e['problem']}]"
    return f"{mark} {e['id']:28s} {what}{tail}"


def main() -> int:
    for e in discover():
        print(line(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
