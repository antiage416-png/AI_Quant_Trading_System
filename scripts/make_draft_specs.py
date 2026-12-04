"""strategies/legacy/*.json(구 local-py 3개) + formula 템플릿 4종 → strategies/drafts/*.json (새 스펙 형식).

    .venv/bin/python scripts/make_draft_specs.py          # 덮어쓴다(결정적: 같은 입력이면 같은 파일)

변환 규칙
- universe: 구 스펙 [] = 제한 없음 → 전체 유니버스(qts/data/universe.py) 명시. 템플릿도 전체.
- ma_cross / momentum 규칙 → 같은 뜻의 DSL. 구 규칙은 종가 기준이므로 그대로 옮겨진다
  (tests/test_strategy_spec.py 가 구 경로 상태 신호와 대조).
- score-threshold(규칙 없음, 지표 점수 ±2) → 점수 식 자체를 DSL 로 풀어 씀. 구 볼린저는 모표준편차(ddof=0)라
  std(표본) × √(19/20) 로 맞췄다. 남는 차이: 구 지표의 소수 2자리 반올림, 워밍업(20봉 전후) 처리.
- 구 경로는 같은 날 후보를 지표 점수 순으로 골랐으므로, 세 스펙 모두 indicator = 같은 점수 식(순위용).
- 합격 기준은 PRD F-S2 예시 기본값(MDD 20%, 거래 30회, CAGR 0%, B&H 초과).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qts.data.universe import QUANT_STOCKS  # noqa: E402
from qts.features.formula import TEMPLATES  # noqa: E402
from qts.strategy.spec import StrategySpec, save_draft  # noqa: E402

UNIVERSE = [s["symbol"] for s in QUANT_STOCKS]

# generate_signal 점수(대략 −8~+8)를 DSL 로: RSI ±2, MA 교차 ±3 / 배열 ±1, 볼린저 이탈 ±1
SCORE_EXPR = (
    "where(rsi(close, 14) < 30, 2, where(rsi(close, 14) > 70, -2, 0))"
    " + where(crossover(sma(close, 5), sma(close, 20)), 3,"
    " where(crossunder(sma(close, 5), sma(close, 20)), -3,"
    " where(sma(close, 5) > sma(close, 20), 1, where(sma(close, 20) > 0, -1, 0))))"
    " + where(close < sma(close, 20) - 2 * std(close, 20) * sqrt(19 / 20), 1,"
    " where(close > sma(close, 20) + 2 * std(close, 20) * sqrt(19 / 20), -1, 0))"
)


def legacy_specs() -> list[dict]:
    src = {p.stem: json.loads(p.read_text("utf-8")) for p in sorted((ROOT / "strategies" / "legacy").glob("*.json"))}
    out = []
    ma = src["ma-cross-basic"]
    p = ma["entry"]["params"]
    out.append(
        {
            "id": "ma-cross-basic",
            "name": "이동평균 교차(5/20)",
            "description": ma["description"],
            "source": "local-py strategies/ma-cross-basic.json v1 (ma_cross short_above_long / short_below_long)",
            "entry": "sma(close, short) > sma(close, long)",
            "exit": "sma(close, short) < sma(close, long)",
            "params": {"short": p["short_window"], "long": p["long_window"]},
            "max_symbols": ma["position_sizing"]["max_symbols"],
        }
    )
    mo = src["momentum-breakout"]
    out.append(
        {
            "id": "momentum-breakout",
            "name": "20일 신고가 돌파",
            "description": mo["description"],
            "source": "local-py strategies/momentum-breakout.json v1 (momentum breakout_high / breakdown_low)",
            "entry": "close > highest(shift(close, 1), w)",
            "exit": "close < lowest(shift(close, 1), w)",
            "params": {"w": mo["entry"]["params"]["breakout_window"]},
            "max_symbols": mo["position_sizing"]["max_symbols"],
        }
    )
    sc = src["score-threshold"]
    th = round(sc["signal_weights"]["buy_threshold"] * 8)  # 정규화 0.25 × 8 = 원점수 2
    out.append(
        {
            "id": "score-threshold",
            "name": "지표 점수 임계값",
            "description": sc["description"],
            "source": "local-py strategies/score-threshold.json v1 (signal_weights ±0.25 → 원점수 ±2, 근사 변환)",
            "entry": f"{SCORE_EXPR} >= {th}",
            "exit": f"{SCORE_EXPR} <= -{th}",
            "params": {},
            "max_symbols": sc["position_sizing"]["max_symbols"],
        }
    )
    for item in out:
        item["indicator"] = SCORE_EXPR
    return out


def template_specs() -> list[dict]:
    return [
        {
            "id": t["id"],
            "name": t["name"],
            "description": t["description"],
            "source": f"lumina-invest formula.py TEMPLATES '{t['name']}'",
            "entry": t["entry"],
            "exit": t["exit"],
            "indicator": t["indicator"],
            "params": t["params"],
            "max_symbols": 5,
        }
        for t in TEMPLATES
    ]


def main() -> int:
    for item in [*legacy_specs(), *template_specs()]:
        max_symbols = item.pop("max_symbols")
        spec = StrategySpec.model_validate(
            {
                **item,
                "universe": UNIVERSE,
                "position_sizing": {"max_symbols": max_symbols},
                "stops": {"take_profit_pct": None, "stop_loss_pct": None},
                "acceptance": {"max_mdd_pct": 20, "min_trades": 30, "min_cagr_pct": 0, "must_beat_baseline": True},
            }
        )
        path = save_draft(spec)
        print(f"{path.relative_to(ROOT)}  checksum={spec.compute_checksum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
