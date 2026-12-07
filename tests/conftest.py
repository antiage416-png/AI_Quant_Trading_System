"""공통 픽스처 — 테스트는 네트워크 없이 돈다(CLAUDE.md). 외부 연결을 시도하면 즉시 실패시킨다."""

from __future__ import annotations

import socket

import pytest

import qts.config

# 사용자의 .env(실제 키·예산)가 테스트에 섞이지 않게 한다. 모듈 수준에서 Settings.from_env() 를 부르는 테스트가 있어 여기서 막는다.
REAL_LOAD_DOTENV = qts.config._load_dotenv
qts.config._load_dotenv = lambda path: None


class NetworkBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    def guard(*args, **kwargs):
        raise NetworkBlocked("테스트에서 네트워크 연결 시도 — 모의 객체나 tests/fixtures 를 쓰세요")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    monkeypatch.setattr(socket, "getaddrinfo", guard)
