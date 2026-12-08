"""챗봇 설정 — config/qchat.json + .env(키·제공자·모델 덮어쓰기)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import qts.config as qts_config

FINANCE_MODES = ("fixed", "agent", "auto")


@dataclass(frozen=True)
class Budget:
    """컨텍스트 토큰 예산 (PRD §3.5)."""

    history_turns: int = 8
    history_tokens: int = 2000
    tool_result_tokens: int = 3000
    max_chunks: int = 6
    chunk_tokens: int = 600
    question_tokens: int = 2000
    total_tokens: int = 12000


@dataclass(frozen=True)
class ChatConfig:
    provider: str = "anthropic"
    anthropic: dict = field(default_factory=dict)
    openai_compat: dict = field(default_factory=dict)
    options: dict = field(default_factory=lambda: {"max_tokens": 1000, "temperature": 0.2})
    max_iterations: int = 6
    preview_chars: int = 400
    budget: Budget = field(default_factory=Budget)
    pricing: dict = field(default_factory=dict)
    data_dir: Path = qts_config.BASE_DIR / "data"
    user_id: str = "local"
    finance_mode: str = "fixed"  # fixed | agent | auto

    @property
    def chat_db_path(self) -> Path:
        return self.data_dir / "chat.db"


def load_config(path: Path | None = None) -> ChatConfig:
    settings = qts_config.Settings.from_env()  # .env 도 여기서 읽는다
    raw = json.loads((path or qts_config.CONFIG_DIR / "qchat.json").read_text(encoding="utf-8"))
    anthropic, compat = dict(raw["anthropic"]), dict(raw["openai_compat"])
    for env, section, key in (
        ("QCHAT_ANTHROPIC_MODEL", anthropic, "model"),
        ("QCHAT_OPENAI_MODEL", compat, "model"),
        ("QCHAT_OPENAI_BASE_URL", compat, "base_url"),
    ):
        if os.getenv(env):
            section[key] = os.environ[env].strip()
    mode = json.loads((qts_config.CONFIG_DIR / "chat.json").read_text(encoding="utf-8"))["finance"]["mode"]
    if mode not in FINANCE_MODES:
        raise ValueError(f"config/chat.json finance.mode 는 {' | '.join(FINANCE_MODES)} 중 하나여야 합니다: {mode!r}")
    return ChatConfig(
        provider=(os.getenv("QCHAT_PROVIDER") or raw["provider"]).strip(),
        anthropic=anthropic,
        openai_compat=compat,
        options=raw["options"],
        max_iterations=raw["agent"]["max_iterations"],
        preview_chars=raw["agent"]["preview_chars"],
        budget=Budget(**raw["budget"]),
        pricing=raw["pricing_usd_per_mtok"],
        data_dir=settings.data_dir,
        user_id=settings.user_id,
        finance_mode=mode,
    )
