"""공통 픽스처 — 테스트는 네트워크 없이 돈다(CLAUDE.md). 외부 연결을 시도하면 즉시 실패시킨다."""

from __future__ import annotations

import socket
import urllib.request

import pytest

import qts.config
import qts.engine.cycle
from qts.rebalance.sleeve import RebalanceConfig

# 사용자의 .env(실제 키·예산)가 테스트에 섞이지 않게 한다. 모듈 수준에서 Settings.from_env() 를 부르는 테스트가 있어 여기서 막는다.
REAL_LOAD_DOTENV = qts.config._load_dotenv
qts.config._load_dotenv = lambda path: None


# 사용자의 config/rebalance.json(코어 원금)도 테스트에 섞이지 않게 한다. 코어가 필요한 테스트는 cycle.core 를 직접 넣는다.
qts.engine.cycle.load_rebalance_config = RebalanceConfig


class NetworkBlocked(RuntimeError):
    pass


REAL_TR_CALLS: list[str] = []  # 실전 TR ID(TTTC…)·실전 서버로 나가려던 호출. 하나라도 남으면 세션 실패(M6 완료 기준)
_URLOPEN = urllib.request.urlopen


def _guarded_urlopen(req, *args, **kwargs):
    url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    headers = req.header_items() if isinstance(req, urllib.request.Request) else []
    tr = next((v for k, v in headers if k.lower() == "tr_id"), "")
    if tr.startswith("TTTC") or "openapi.koreainvestment.com" in url:
        REAL_TR_CALLS.append(tr or "실전 서버")
        raise NetworkBlocked("테스트에서 KIS 실전 호출 시도")
    return _URLOPEN(req, *args, **kwargs)


def pytest_sessionfinish(session, exitstatus):
    if REAL_TR_CALLS:
        print(f"\n실전 TR 호출 시도: {REAL_TR_CALLS}")
        session.exitstatus = 1


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _guarded_urlopen)
    if request.node.get_closest_marker("live"):  # pytest -m live: LLM API 만. KIS 실전 차단(위)은 그대로 둔다
        return

    def guard(*args, **kwargs):
        raise NetworkBlocked("테스트에서 네트워크 연결 시도 — 모의 객체나 tests/fixtures 를 쓰세요")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    monkeypatch.setattr(socket, "getaddrinfo", guard)
    monkeypatch.setattr(socket.socket, "sendto", guard)
