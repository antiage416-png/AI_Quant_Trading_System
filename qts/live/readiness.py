"""실전 진입 조건 `qts live readiness` (PRD §7 M6).

KIS 모의투자(run-day mode=kis_paper)로 주문 단계까지 정상으로 끝난 날만 센다. mock 리허설·paper 장부는 세지 않는다.
가장 최근 min_days 일을 '판정 구간'으로 보고, 그 첫날부터 지금까지 사고(불일치·LOST)가 없어야 한다.
사고가 나면 그 뒤로 무사고 min_days 일을 새로 채우면 된다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..broker import orders as O
from .limits import load_live_config


@dataclass
class Condition:
    name: str
    ok: bool
    detail: str


def _events(store, kind: str) -> list[dict]:
    rows = store.conn.execute(
        "SELECT detail FROM events WHERE user_id = ? AND kind = ? ORDER BY id", (store.user_id, kind)
    )
    return [json.loads(r["detail"]) for r in rows]


def evaluate(store, *, config_path: Path | None = None) -> list[Condition]:
    need = int(load_live_config(config_path)["readiness"]["min_days"])
    runs = [e for e in _events(store, "run_day") if e.get("mode") == "kis_paper" and e.get("status") != "skipped"]
    days = sorted({e["date"] for e in runs if e.get("status") == "ok" and e.get("cycle_id")})
    window = days[-need:]
    first = window[0] if window else None
    out = [Condition("모의 운영 일수", len(days) >= need, f"{len(days)}일 / {need}일")]

    recent = [e for e in runs if first and e["date"] >= first]
    bad = sorted({e["date"] for e in recent if (e.get("reconcile") or {}).get("mismatch_count") != 0})
    detail = f"{first} 이후 불일치·미확인 {len(bad)}일" + (f": {', '.join(bad[:3])}" if bad else "")
    out.append(Condition("장부=잔고 불일치 0", bool(window) and not bad, detail if window else "운영 기록 없음"))

    lost = [o for o in O.OrderBook(store, "paper").list((O.LOST,)) if first and o.day >= first]
    lost_days = {e["date"] for e in recent if e.get("lost")}
    n = max(len(lost), len(lost_days))
    detail = f"{first} 이후 {n}건" if window else "운영 기록 없음"
    out.append(Condition("LOST 0", bool(window) and n == 0, detail))

    halts = [e for e in _events(store, "halt") if e.get("source") == "cli" and e.get("environment") == "paper"]
    resumed = bool(_events(store, "resume"))
    out.append(
        Condition(
            "비상정지 테스트",
            bool(halts) and resumed,
            f"모의투자 qts kill {len(halts)}회, resume {'있음' if resumed else '없음'}",
        )
    )

    drifts = [
        e
        for e in _events(store, "drift")
        if e.get("environment") == "paper"
        and int(e.get("compared") or 0) > 0
        and window
        and e["from"] <= window[0]
        and e["to"] >= window[-1]
        and Path(e.get("path") or "").is_file()
    ]
    hint = f"qts drift --env paper --from {window[0]} --to {window[-1]}" if window else "운영 기록 없음"
    out.append(Condition("괴리 리포트", bool(drifts), drifts[-1]["path"] if drifts else f"없음 — {hint}"))
    return out


def passed(conds: list[Condition]) -> bool:
    return bool(conds) and all(c.ok for c in conds)


def to_markdown(conds: list[Condition]) -> str:
    lines = ["| 조건 | 판정 | 내용 |", "|---|---|---|"]
    lines += [f"| {c.name} | {'통과' if c.ok else '미통과'} | {c.detail} |" for c in conds]
    return "\n".join([*lines, "", f"판정: {'통과' if passed(conds) else '미통과'}"]) + "\n"
