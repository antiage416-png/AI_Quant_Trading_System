"""CLI — `cycle --mode paper --broker mock` 가 SQLite 에 사이클·주문을 남기고, `status` 가 SQLite 를 읽는다."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from qts.broker import BrokerError, MockBroker, build_broker
from qts.cli import main
from qts.config import Settings
from qts.store import Store


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MARKET_DATA_SOURCE", "mock")  # 네트워크 없이
    monkeypatch.setenv("QUANT_INITIAL_CAPITAL", "10000000")
    for key in ("KIS_APP_KEY", "KIS_APP_SECRET", "KIS_ACCOUNT_NO"):
        monkeypatch.setenv(key, "")
    return tmp_path


def test_cycle_default_spec_mode_without_spec_does_not_buy(data_dir, capsys):
    """M2: signal_mode 기본 spec — approved 스펙이 없으면 기본 규칙으로 '대신' 사지 않는다(PRD F-S3)."""
    assert main(["cycle", "--mode", "paper", "--broker", "mock", "--json"]) == 0
    store = Store(data_dir / "qts.db", "local", 10_000_000)
    assert store.conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0
    assert "approved" in store.last_cycle()["note"]
    store.close()


def test_cycle_paper_mock_writes_sqlite(data_dir, capsys, monkeypatch):
    monkeypatch.setenv("QUANT_CUSTOM_TREND_FILTER", "false")  # M0 기본 지표 점수 판단과 같게
    assert main(["cycle", "--mode", "paper", "--broker", "mock", "--signal-mode", "custom"]) == 0
    store = Store(data_dir / "qts.db", "local", 10_000_000)
    cycles = store.conn.execute("SELECT cycle_id FROM cycles").fetchall()
    assert len(cycles) == 1
    orders = store.conn.execute("SELECT cycle_id, status FROM orders").fetchall()
    assert orders and {o["cycle_id"] for o in orders} == {cycles[0]["cycle_id"]}
    assert len(store.snapshots()) == 1
    store.close()

    capsys.readouterr()
    assert main(["status"]) == 0
    out = capsys.readouterr().out
    assert "qts.db" in out and "[보유" in out and "현금" in out


def test_orders_command(data_dir, capsys, monkeypatch):
    monkeypatch.setenv("QUANT_CUSTOM_TREND_FILTER", "false")
    main(["cycle", "--mode", "paper", "--broker", "mock", "--signal-mode", "custom"])
    capsys.readouterr()
    assert main(["orders", "--limit", "5"]) == 0
    assert "filled" in capsys.readouterr().out


def test_migrate_state_command(data_dir, capsys):
    src = data_dir / "state.json"
    shutil.copy(Path(__file__).parent / "fixtures" / "local_py_state.json", src)
    assert main(["migrate-state", str(src)]) == 0
    assert "이전 완료" in capsys.readouterr().out
    assert main(["migrate-state", str(src)]) == 1  # 두 번째는 --force 없이 거부


def test_live_with_mock_broker_never_builds_kis():
    s = Settings(mode="live", broker="mock", kis_app_key="k", kis_app_secret="s", kis_account_no="1234567801")
    assert isinstance(build_broker(s), MockBroker)
    assert build_broker(Settings(mode="paper")) is None


def test_real_account_is_blocked():
    s = Settings(mode="live", kis_paper=False, kis_app_key="k", kis_app_secret="s", kis_account_no="1234567801")
    with pytest.raises(BrokerError, match="차단"):
        build_broker(s)


def test_config_masks_secrets(data_dir, monkeypatch, capsys):
    monkeypatch.setenv("KIS_ACCOUNT_NO", "1234567801")
    monkeypatch.setenv("KIS_APP_KEY", "secret-key")
    assert main(["config"]) == 0
    out = capsys.readouterr().out
    assert "1234567801" not in out and "secret-key" not in out
