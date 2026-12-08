"""투자 비서 도구 등록. 여기 있는 것이 전부이고 모두 조회만 한다."""

from __future__ import annotations

import functools

from ...engine.tools import Tool, ToolRegistry
from ..docs import search_docs_tool
from . import tools as T
from .data import MAX_N, TradingData

ADVISOR = frozenset({"advisor"})
_SYMBOL = {"type": "string", "minLength": 1, "maxLength": 30, "description": "종목 이름이나 코드. 예: 삼성전자, 005930"}
_DATE = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
_N = {"type": "integer", "minimum": 1, "maximum": MAX_N}
_STATUS = ["open", "problem", "ACCEPTED", "PARTIALLY_FILLED", "FILLED", "REJECTED", "CANCELLED", "UNKNOWN", "LOST"]

SPECS = [
    (
        "get_account_status",
        "내 계좌 현황: 총자산, 현금, 보유 종목과 손익률, 비상정지 여부. '지금 뭐 들고 있어?', '잔고 얼마야?'에 쓴다.",
        {},
        [],
    ),
    (
        "get_risk_status",
        "위험 현황: 당일 손익과 일손실 한도, 종목·섹터 비중과 상한, VaR, HHI, 비상정지, 최근 생략 사유. '위험 어때?'에 쓴다.",
        {},
        [],
    ),
    (
        "get_recent_cycles",
        "최근 매매 사이클 목록: 사이클마다 매수·매도 판단과 생략 사유. 특정 종목의 이유는 explain_signal 이 더 자세하다.",
        {"n": _N | {"description": "사이클 수(기본 5)"}, "symbol": _SYMBOL},
        [],
    ),
    (
        "explain_signal",
        "한 종목을 왜 샀는지·팔았는지·안 샀는지 설명하는 기록: 산식과 변수값, ML 점수, 수량 근거, 생략 사유, cycle_id. "
        "'왜' 질문에는 반드시 쓴다. date 를 빼면 가장 최근 판단이다. 과거에 산 이유를 물으면 last_trade 의 날짜로 다시 부른다.",
        {"symbol": _SYMBOL, "date": _DATE | {"description": "판단한 날(YYYY-MM-DD, 한국 시각)"}},
        ["symbol"],
    ),
    (
        "get_orders",
        "주문 목록과 상태. status: open=아직 끝나지 않은 주문, problem=거부·미확인·분실. '체결 안 된 주문 있어?'에 쓴다.",
        {
            "status": {"type": "string", "enum": _STATUS},
            "since": _DATE | {"description": "이 날짜부터(최근 90일 안, 기본 30일 전)"},
            "symbol": _SYMBOL,
            "n": _N | {"description": "보여 줄 주문 수(기본 10)"},
        },
        [],
    ),
    (
        "get_performance",
        "기간별 성과: 수익률, 최대 낙폭, 체결 수, 슬리피지. 1w=최근 7일, 1m=30일, ytd=올해, all=전체.",
        {"period": {"type": "string", "enum": ["1w", "1m", "ytd", "all"], "description": "기본 1m"}},
        [],
    ),
    (
        "get_strategy_info",
        "전략 정보: 매수·청산 산식, 합격 기준, 백테스트 결과, ML 모델 채택 여부와 검증 지표.",
        {
            "spec_id": {
                "type": "string",
                "pattern": r"^[a-z0-9][a-z0-9_-]*(@v?\d+)?$",
                "description": "빼면 지금 쓰는 전략",
            }
        },
        [],
    ),
    (
        "get_chart_patterns",
        "한 종목의 일봉 차트 모양: 최근 캔들 모양, 갭, 지지·저항, 이동평균 교차. 시스템의 매매 이유가 아니다(그건 explain_signal).",
        {"symbol": _SYMBOL},
        ["symbol"],
    ),
    (
        "get_news_sentiment",
        "한 종목의 뉴스 감성 점수 기록: 점수, 기사 수, 수집 시각. 기록이 없을 수 있다.",
        {"symbol": _SYMBOL},
        ["symbol"],
    ),
    (
        "get_rebalance_history",
        "리밸런싱 코어의 이력: 상태, 전·목표·후 비중, 주문 수. '최근에 리밸런싱 했어?'에 쓴다.",
        {"n": _N | {"description": "보여 줄 횟수(기본 3)"}},
        [],
    ),
]
TOOL_NAMES = [s[0] for s in SPECS] + ["search_docs"]


def build_registry(td: TradingData, get_searcher) -> ToolRegistry:
    reg = ToolRegistry()
    for name, text, props, required in SPECS:
        schema = {"type": "object", "properties": props, "required": required}
        reg.register(Tool(name, text, schema, functools.partial(getattr(T, name), td), ADVISOR))
    reg.register(search_docs_tool(get_searcher, ADVISOR))
    return reg
