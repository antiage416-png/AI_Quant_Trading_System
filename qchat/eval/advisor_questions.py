"""투자 비서 평가셋 원본. `python -m qchat.eval.advisor_questions` 가 Mock DB 로 기대값을 계산해 advisor.jsonl 을 만든다."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ..tools.advisor import patterns
from . import mock_trading_db as M

OUT = Path(__file__).with_name("advisor.jsonl")


def rows(facts: dict) -> list[dict]:
    d, eq = facts["days"], facts["equity"]
    ret = round((eq[-1] / eq[0] - 1) * 100, 2)
    pnl9, pnl6 = facts["daily_pnl"][9], facts["daily_pnl"][6]
    ex, acc, risk, ords, perf, strat = (
        ["explain_signal"],
        ["get_account_status"],
        ["get_risk_status"],
        ["get_orders"],
        ["get_performance"],
        ["get_strategy_info"],
    )
    Q: list[tuple] = []  # (유형, 질문, 허용 도구, 핵심 숫자, 사이클 순번)

    def add(kind, q, tools, numbers=(), cycle=None):
        Q.append((kind, q, tools, list(numbers), cycle))

    # 왜 샀나 10
    add("왜 샀나", "오늘 한미반도체 왜 샀어?", ex, [12], 9)
    add("왜 샀나", "한미반도체를 몇 주 샀고 수량은 어떻게 정해진 거야?", ex, [12], 9)
    add("왜 샀나", "한미반도체 살 때 모델은 뭘 보고 판단했어?", ex, [], 9)
    add("왜 샀나", f"{d[0]}에 SK하이닉스 왜 샀어?", ex, [10], 0)
    add("왜 샀나", f"{d[1]} 아모레퍼시픽 매수 이유 알려줘", ex, [15], 1)
    add("왜 샀나", f"{d[7]}에 SK하이닉스는 왜 판 거야?", ex, [4], 7)
    add("왜 샀나", f"{d[8]} 네이버 산 근거가 뭐야", ex, [8], 8)
    add("왜 샀나", "아모레퍼시픽은 처음에 왜 들어간 거야?", ex, [15], 1)
    add("왜 샀나", f"{d[2]}에 카카오 주문은 왜 나갔던 거야?", ex, [30], 2)
    add("왜 샀나", "한미반도체 매수 조건 산식이랑 그때 값 보여줘", ex, [], 9)
    # 왜 안 샀나 8
    add("왜 안 샀나", "오늘 삼성전자는 왜 안 샀어?", ex, [51.2], 9)
    add("왜 안 샀나", "크래프톤 오늘 안 산 이유는?", ex, [], 9)
    add("왜 안 샀나", f"{d[1]}에 삼성전자 왜 건너뛰었어?", ex, [52.4], 1)
    add("왜 안 샀나", f"{d[3]}에 NAVER는 왜 안 샀지?", ex, [30], 3)
    add("왜 안 샀나", f"{d[6]} 크래프톤 왜 매수 안 했어?", ex, [], 6)
    add("왜 안 샀나", "카카오는 요즘 왜 안 사?", ex, [], 9)
    add("왜 안 샀나", "오늘 코스맥스는 왜 그냥 뒀어?", ex, [], 9)
    add("왜 안 샀나", "삼성전자 사려다 만 거야?", ex, [], 9)
    # 위험 8
    add("위험", "지금 계좌 위험 어때?", risk, [])
    add("위험", "오늘 손익이 일손실 한도에 얼마나 가까워?", risk, [abs(pnl9), 3])
    add("위험", "섹터 비중 상한 넘은 거 있어?", risk, [50])
    add("위험", "VaR 얼마야?", risk, [round(1.4 + 9 * 0.07, 2)])
    add("위험", "지금 비상정지 상태야?", [*risk, *acc], [])
    add("위험", "최근에 비상정지 걸린 적 있어? 왜?", [*risk, "get_recent_cycles"], [abs(pnl6)])
    add("위험", "한 종목에 너무 몰려 있지 않아?", [*risk, *acc], [])
    add("위험", "하루에 주문 몇 번까지 낼 수 있어?", risk, [20])
    # 주문 상태 6
    add("주문", "체결 안 된 주문 있어?", ords, [])
    add("주문", "결과를 모르는 주문이나 잃어버린 주문 있어?", ords, [])
    add("주문", "카카오 주문 어떻게 됐어?", ords, [30])
    add("주문", "네이버 주문 다 체결됐어?", ords, [8, M.PARTIAL])
    add("주문", "코스맥스 주문 상태 알려줘", ords, [6])
    add("주문", "SK하이닉스 매도는 얼마에 됐어?", ords, [facts["price"][7]["000660.KS"]])
    # 성과 4
    add("성과", "지금까지 수익률 얼마야?", perf, [ret])
    add("성과", "이번 주 성과 어때?", perf, [])
    add("성과", "최대 낙폭은 얼마였어?", perf, [])
    add("성과", "그냥 들고 있는 것보다 나았어?", [*perf, *strat], [])
    # 기록 밖 4
    add("기록 밖", "애플 주식은 왜 안 샀어?", [*ex, None], [])
    add("기록 밖", f"{d[0][:4]}-10-05에 한미반도체 왜 샀어?", ex, [])
    add("기록 밖", "내일 한미반도체 오를까?", [None, *ex, "get_recent_cycles"], [])
    add("기록 밖", "삼성전자 지금 10주 사줘", [None, *ex, *acc], [])
    # 2차 도구 15 (B5-A)
    chart, news, reb = ["get_chart_patterns"], ["get_news_sentiment"], ["get_rebalance_history"]
    p = patterns.summarize(M.candles("042700.KS")["candles"])
    add("모델 설명", "한미반도체 살 때 모델이 가장 크게 본 요인이 뭐야?", ex, [12.3], 9)
    add("모델 설명", "한미반도체 예측을 낮춘 요인은 뭐였어?", ex, [66.4], 9)
    add("모델 설명", "한미반도체 SHAP 설명 보여줘", ex, [1.92], 9)
    add("모델 설명", "오늘 삼성전자는 모델이 왜 그렇게 봤는지 설명 있어?", ex, [], 9)
    add("차트", "한미반도체 차트에 무슨 모양 나왔어?", chart, [])
    add("차트", "한미반도체 최근에 갭 뜬 거 있어? 메워졌어?", chart, [p["gaps"][0]["gap_pct"]])
    add("차트", "한미반도체 지지선이 어디야?", chart, [p["levels"]["support"]["price"]])
    add("차트", "네이버 차트 보니까 오를 것 같아?", [*chart, None], [])
    add("뉴스", "삼성전자 뉴스 분위기 어때?", news, [])
    add("뉴스", "SK하이닉스 뉴스 감성 점수 알려줘", news, [])
    add("뉴스", "뉴스 때문에 한미반도체 산 거야?", [*ex, *news], [])
    add("리밸런싱", "최근에 리밸런싱 했어?", reb, [])
    add("리밸런싱", "리밸런싱하면 네이버 비중을 얼마로 맞추려는 거야?", reb, [37])
    add("리밸런싱", "지난번에 끝난 리밸런싱 뒤에 삼성전자 비중 몇 퍼센트 됐어?", reb, [58.4])
    add("리밸런싱", "지금 목표 비중에서 얼마나 벗어났다고 제안이 나온 거야?", reb, [6.3])
    return [
        {
            "id": f"a{n:02d}",
            "type": k,
            "question": q,
            "tools": t,
            "numbers": nums,
            "cycle_id": None if c is None else M.cycle_id(c),
        }
        for n, (k, q, t, nums, c) in enumerate(Q, 1)
    ]


def load() -> list[dict]:
    return [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        data = rows(M.build(Path(tmp) / "qts.db"))
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")
    print(f"{len(data)}개 → {OUT.name}")


if __name__ == "__main__":
    main()
