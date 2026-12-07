"""`.env` 읽기 — .env.example 을 그대로 복사해도 줄 끝 주석이 값에 섞이지 않는다."""

from __future__ import annotations

import os

from conftest import REAL_LOAD_DOTENV

from qts.config import BASE_DIR, Settings


def test_example_file_gives_clean_settings(monkeypatch):
    monkeypatch.setattr(os, "environ", {})
    REAL_LOAD_DOTENV(BASE_DIR / ".env.example")
    s = Settings.from_env()
    assert (s.mode, s.broker, s.market_data_source, s.user_id) == ("paper", "auto", "yahoo", "local")
    assert s.kis_account_no == "" and not s.kis_configured() and s.kis_paper is True and s.kis_real_enabled is False
    assert (s.signal_mode, s.strategy_id) == ("spec", "ma-cross-basic") and s.clamped().per_trade_budget == 10_000_000


def test_comments_and_quotes(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", {"KEEP": "old"})
    f = tmp_path / ".env"
    f.write_text("A=1  # 주석\nB='x # y' # 주석\nC=ab#cd\nD=   # 비어 있음\nE=a=b==\nKEEP=new\n", encoding="utf-8")
    REAL_LOAD_DOTENV(f)
    assert os.environ == {"KEEP": "old", "A": "1", "B": "x # y", "C": "ab#cd", "D": "", "E": "a=b=="}
