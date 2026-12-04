"""공통 픽스처 — 테스트는 네트워크 없이 돈다(CLAUDE.md). 외부 연결을 시도하면 즉시 실패시킨다."""

from __future__ import annotations

import socket

import pytest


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
