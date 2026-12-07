"""로그·예외·trace 에서 키·계좌번호를 가린다 (CLAUDE.md 안전 규칙)."""

from __future__ import annotations

import os
import re
from typing import Any

from qts.broker.base import scrub

_SECRET_ENV = re.compile(r"(KEY|SECRET|TOKEN|ACCOUNT)", re.I)
_API_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")
_BEARER = re.compile(r"(bearer\s+)\S+", re.I)
_ACCOUNT = re.compile(r"(?<!\d)\d{8}-\d{2}(?!\d)")


def mask(text: str) -> str:
    secrets = [v for k, v in os.environ.items() if _SECRET_ENV.search(k) and len(v) >= 8]
    out = scrub(str(text), *secrets)
    out = _API_KEY.sub("sk-***", out)
    out = _BEARER.sub(r"\1***", out)
    return _ACCOUNT.sub("********-**", out)


def mask_obj(value: Any) -> Any:
    """dict·list 안의 문자열까지 가린다."""
    if isinstance(value, str):
        return mask(value)
    if isinstance(value, dict):
        return {k: mask_obj(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [mask_obj(v) for v in value]
    return value
