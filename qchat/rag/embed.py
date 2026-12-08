"""임베딩 (PRD §5.2, 결정 C4). 해시 임베딩은 쓰지 않는다 — 테스트용 가짜는 tests/ 안에만 둔다."""

from __future__ import annotations

import functools
import os
from typing import Protocol

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


class Embedder(Protocol):
    name: str
    model: str
    dim: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def check_vectors(v: np.ndarray, model: str) -> None:
    """가중치 파일이 깨지면 어떤 문장이든 같은 벡터가 나온다. 조용히 색인되지 않게 막는다."""
    if not np.isfinite(v).all() or float(np.dot(v[0], v[1])) > 0.99:
        raise RuntimeError(f"임베딩 모델 {model} 이 문장을 구분하지 못합니다. 모델 캐시를 지우고 다시 내려받으세요.")


class SentenceTransformerEmbedder:
    """첫 사용 때만 모델을 내려받고, 그 뒤로는 로컬 캐시만 쓴다."""

    def __init__(self, name: str, spec: dict, max_seq_length: int = 512):
        self.name, self.model, self.dim = name, spec["model"], spec["dim"]
        self._qp, self._pp, self._max = spec["query_prefix"], spec["passage_prefix"], max_seq_length
        self._query_threads = spec.get("query_threads")
        self._st = None

    def _load(self):
        if self._st is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._st = SentenceTransformer(self.model, device="cpu", local_files_only=True)
            except OSError:
                self._st = SentenceTransformer(self.model, device="cpu")
            self._st.max_seq_length = self._max
            check_vectors(self._encode(["주식 배당금 지급일", "김치찌개 끓이는 법"]), self.model)
        return self._st

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self._load().encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([self._pp + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        import torch

        before = torch.get_num_threads()  # 짧은 입력은 스레드가 많을수록 느리다(동기화 비용)
        if self._query_threads:
            torch.set_num_threads(self._query_threads)
        try:
            return self._encode([self._qp + text])[0]
        finally:
            torch.set_num_threads(before)


@functools.lru_cache(maxsize=2)
def _tokenizer(model: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(model)


def token_counter(model: str):
    tok = _tokenizer(model)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def get_embedder(cfg, name: str | None = None) -> SentenceTransformerEmbedder:
    name = name or cfg.embedder
    if name not in cfg.raw["embedders"]:
        raise ValueError(f"알 수 없는 임베딩: {name!r} ({' / '.join(cfg.raw['embedders'])})")
    return SentenceTransformerEmbedder(name, cfg.raw["embedders"][name])
