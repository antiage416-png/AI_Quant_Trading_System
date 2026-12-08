"""config/rag.json 읽기."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import qts.config as qts_config


@dataclass(frozen=True)
class RagConfig:
    raw: dict
    data_dir: Path
    base_dir: Path = qts_config.BASE_DIR

    @property
    def embedder(self) -> str:
        return self.raw["embedder"]

    @property
    def chunk(self) -> dict:
        return self.raw["chunk"]

    @property
    def search(self) -> dict:
        return self.raw["search"]

    @property
    def corpus_dir(self) -> Path:
        return self.base_dir / self.raw["corpus_dir"]

    def min_score(self, embedder: str | None = None) -> float:
        return float(self.raw["embedders"][embedder or self.embedder]["min_score"])


def load_rag_config(path: Path | None = None) -> RagConfig:
    raw = json.loads((path or qts_config.CONFIG_DIR / "rag.json").read_text(encoding="utf-8"))
    return RagConfig(raw, qts_config.Settings.from_env().data_dir)
