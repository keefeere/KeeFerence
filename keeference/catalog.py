"""Model inventory and the loader contract.

Inventory is built from what each family actually reports (`/v1/models` style endpoint) plus the ids listed in the
registry, so a client sees one flat list and the engine behind it. Loading a model file is deliberately NOT
implemented here: an external control panel may already own the queue, HF cache and integrity checks, and two
downloaders writing the same pack is a real hazard. `loader` is the seam where that integration lands.
"""
from __future__ import annotations

from typing import Iterable


class Catalog:
    def __init__(self, families: dict):
        self.families = families
        self._live: dict[str, list[str]] = {}

    def refresh(self, family: str, ids: Iterable[str]) -> None:
        self._live[family] = sorted(set(ids))

    def ids(self, family: str) -> list[str]:
        """Declared ids merged with what the backend last reported, in stable order."""
        spec = self.families.get(family, {})
        declared = [str(x) for x in (spec.get("models") or [])]
        if spec.get("model_name"):
            declared.append(str(spec["model_name"]))
        merged = list(dict.fromkeys(declared + self._live.get(family, [])))
        return sorted(set(merged))

    def all_ids(self) -> dict[str, list[str]]:
        return {key: self.ids(key) for key in self.families}

    def source(self, family: str) -> str:
        """Where the ids came from - reported by the backend, declared, or both. Keeps guesses out of the UI."""
        declared = bool(self.families.get(family, {}).get("models") or self.families.get(family, {}).get("model_name"))
        reported = bool(self._live.get(family))
        if declared and reported:
            return "declared+backend"
        if reported:
            return "backend"
        if declared:
            return "declared"
        return "unknown"


class LoaderUnavailable(RuntimeError):
    pass


class PanelLoader:
    """Placeholder for the authorized download path: delegate to the control panel's model queue.

    Not implemented yet. It must reuse the panel (model_jobs / model_prepare / hf cache) rather than start a second
    downloader, because packs under PolyStrata/Xolotl data directories are shared and write-hazardous.
    """

    def __init__(self, base_url: str | None = None):
        self.base_url = base_url

    def enqueue(self, *args, **kwargs):  # pragma: no cover - intentionally unimplemented
        raise LoaderUnavailable(
            "downloading is owned by an external model queue; wire this to its API before enabling"
        )
