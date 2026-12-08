# 사이클 로그 스키마 v2 (PRD §4.9)

> **v2(M5)에서 더한 것**: `candidates[].ml` 의 `shap_top`·`shap_base`·`shap_method`, `sizing` 의 `atr_rule`(실제 값)·`atr`·`binding`, 생략 코드 `budget`·`atr_rule`·`atr_unavailable`·`ml_weight`. v1 키의 이름·의미는 그대로라서 v1 을 읽던 쪽은 고칠 것이 없고, 저장된 v1 로그도 새 스키마를 통과한다.

챗봇 투자 비서가 읽는 데이터 원천이다. 기계 검증용 정의는 [cycle_log.schema.json](cycle_log.schema.json)(JSON Schema 2020-12)이고, 테스트 `tests/test_cycle_log_schema.py` 가 모든 사이클 경로(paper·live·dry-run·비상정지·잔고 오류·데이터 미확정·장외)의 로그를 이 파일로 검증한다.

- 저장 위치: SQLite `cycles` 테이블 `payload` 칼럼(JSON). 한 사이클 = 한 행. `cycle_id` 는 UNIQUE.
- 조회: 챗봇은 SQL 을 직접 쓰지 말고 `qts/store/queries.py` 함수를 쓴다. 읽기 전용 연결은 `queries.open_readonly(db_path)`.
- 호환 규칙: 아래 **v1 키**는 v1 동안 이름·의미를 바꾸지 않는다. 키를 없애거나 의미를 바꾸면 `schema_version` 을 올리고 이 문서와 스키마를 같이 고친다. 새 키를 더하는 것은 v1 안에서 허용된다.
- v1 키가 아닌 키(`time`·`trades`·`signals`·`settings`·`account`·`confirm`·`plan_notes`·`session`)는 M0 호환·디버그용이다. 챗봇은 의존하지 않는다. 단 `account` 는 `queries.account_status` 가 읽는다.

## v1 키

| 키 | 타입 | 뜻 |
|---|---|---|
| `schema_version` | 정수 2(M4 로그는 1) | 스키마 버전 |
| `cycle_id` | 문자열 | `YYYY-MM-DDTHH:MM:SS+09:00#n` (KST 시작 시각 + 같은 초 순번) |
| `mode` | `paper` / `mock` / `kis_paper` / `kis_live` | 운영 모드(F-C1). `mock` = live 경로 + 모의 브로커(키 없는 리허설) |
| `spec_id` | 문자열 또는 null | 사용한 approved 스펙 `id@version`. custom·legacy 모드는 null |
| `data` | 객체 | `source`(yahoo·kis·mock), `asof`(신호 기준일 = 이 날 종가까지 사용. paper 는 null), `symbols`(지표를 계산한 종목 수), `failed`[{`symbol`,`error`}] |
| `candidates` | 배열 | 판단한 종목마다 한 항목(아래) |
| `risk` | 객체 | `skipped`[{`symbol`,`side`,`reason`(코드),`detail`(문구)}], `daily_pnl_pct`(당일 시작 자산 대비 %, 판단 전이면 null), `halt`(이번 사이클에 정지 상태였거나 정지했는지) |
| `orders` | 배열 | 이번 사이클에 만든 주문의 `client_order_id`(live 만. paper 는 빈 배열) |
| `duration_ms` | 정수 | 사이클 소요 시간 |
| `errors` | 문자열 배열 | 사이클을 막거나 일부를 건너뛰게 한 오류(잔고 검증 실패·체결 확인 오류·데이터 미확정 등) |

### `candidates[]`

| 키 | 뜻 |
|---|---|
| `symbol`, `name`, `price` | 종목, 신호 가격(기준일 종가) |
| `rule` | `entry`·`exit`(spec 모드 산식 값, 그 외 null), `state`(상태 신호 0/1), `score`(규칙 점수), `action`(화면 문구), `expr_values`(근거 데이터 출처·봉 수 등. spec 모드는 `entry_expr`·`exit_expr` 산식, `params`, `variables` 산식에 나온 변수의 그 시점 값을 더한다 — 챗봇 explain_signal 이 읽는다) |
| `ml` | 스펙이 ML 을 켰을 때 `{score(0~1 단면 백분위), rank, of, pred, model_id, trained_until, shap_top, shap_base, shap_method}`, 아니면 null. `shap_top` = 기여가 큰 순서로 최대 5개 `[피처, 기여값, 한글 라벨, 값, 해석 문장]`(예: `["ret_20", -0.0011, "20일 수익률", 0.123, "20일 수익률 +12.30%(1개월 상승 추세) → 예측을 낮춤"]`). 기여값은 `pred` 와 같은 단위이고 **모든** 피처 기여의 합 + `shap_base` = `pred`. `shap_method` = `treeshap`(LightGBM) / `linear`(Ridge 계수 × 표준화 값). v1 로그에는 없을 수 있다 |
| `decision` | `BUY` / `SELL` / `HOLD` / `NONE` / `ERROR` — 규칙(+ML)의 판단. 위험 게이트에서 생략돼도 판단은 그대로 두고 `qty`=0, 사유는 `reasons` 끝에 `생략(코드): 문구` |
| `qty` | 실제로 낸 수량(주문을 안 냈으면 0) |
| `sizing` | 수량을 정한 한도별 수량: `budget_qty`(1회 예산), `atr_rule`(ATR 룰, null = 안 씀), `weight_cap`(종목 비중), `cash_cap`(현금) — 이 넷의 최소값이 F-R1 수량이고 `binding` 이 어느 것인지 알려 준다. `atr`(원), `ml_weight_qty`, `sector_cap`, `sell_available`(매도가능 − 미확정 매도), `final` |
| `order` | 낸 주문 `{client_order_id, status, limit_price}` 또는 null. live 상태는 주문 상태 기계 값, paper 는 `filled`/`skipped`, dry-run 은 `dry_run` |
| `reasons` | 판단·위험관리 사유 문구 |

### `risk.skipped[].reason` 코드

| 코드 | 뜻 |
|---|---|
| `daily_order_limit` | 일 주문 수 한도 |
| `position_cap` | 종목 비중 상한(미체결 매수 포함) |
| `sector_cap` | 섹터 비중 상한(기본 50%, 미체결 매수 포함) |
| `cash` | 주문가능 현금 부족(미체결 매수 대금 차감) |
| `sell_unavailable` | 매도 가능 수량 없음(봇 소유 범위·미확정 매도 예약 차감) |
| `budget` | 1회 예산으로 1주도 살 수 없음(주가 > 예산) |
| `atr_rule` | ATR 룰로 1주도 살 수 없음(변동성이 너무 큼) |
| `atr_unavailable` | 일봉이 부족해 ATR 을 계산할 수 없음 → 사지 않음 |
| `ml_weight` | ML 수량 계수를 곱하니 0주 |
| `cooldown` | 같은 종목·방향 쿨다운 |
| `already_ordered_today` | live: 오늘 같은 종목·방향 주문이 열려 있거나 체결됨(일봉 전략은 하루 한 번) |
| `risk_store_unavailable` | 위험 상태 저장소 읽기/쓰기 실패 → 주문 금지(F-R5) |
| `market_pre_open` / `market_after_close` / `market_closed_day` / `market_unknown_calendar` | 장 시작 전·마감 후·휴장일·휴장일 미등록 연도 — submit 단계 생략 |
| `requote_failed` / `price_moved` | 주문 직전 현재가 재조회 실패 / 신호 가격 대비 급변(설정 `max_requote_move_pct`) |
| `real_limit` | 실전 금액 한도(F-O9, M4 에서는 도달하지 않음) |

## 주문 상태(`orders` 테이블, PRD F-O1)

`PENDING → ACCEPTED → PARTIALLY_FILLED → FILLED` / `REJECTED` / `CANCEL_REQUESTED → CANCELLED` / `UNKNOWN → (재확인) → … | LOST`. 전이 표는 `qts/broker/orders.py` `TRANSITIONS`.

- `UNKNOWN`: 전송 결과를 모름(타임아웃·연결 끊김). 다음 체결 확인 회차에 당일 주문 목록에서 종목·방향·수량·시각으로 대조한다. 같은 조건 후보가 2건 이상이면 매칭하지 않고 알림.
- `LOST`: 10분 넘게 찾지 못함. 사람이 증권사 기록으로 확인해야 한다. 같은 날 매도 LOST 는 매도 가능 수량에서 계속 뺀다.
- `fill_source`: `broker`(체결 목록) / `inferred`(KIS 모의투자처럼 목록이 비어 보유수량 변화로 추정) / `paper`(내부 가상 체결).
- `slippage_pct`: (평균 체결가 / 주문 직전 현재가 − 1) × 100, **+ 가 불리**(매도는 부호를 뒤집음). `extra.gap_vs_signal_pct` 는 신호 가격(기준일 종가) 대비 같은 값.

## 예시(live, mock 브로커)

```json
{
  "schema_version": 2,
  "cycle_id": "2026-12-04T09:00:30+09:00#1",
  "mode": "mock",
  "spec_id": null,
  "data": {"source": "mock", "asof": "2026-12-03", "symbols": 30, "failed": []},
  "candidates": [
    {"symbol": "005930.KS", "name": "삼성전자", "price": 71000.0,
     "rule": {"entry": null, "exit": null, "state": null, "score": 2, "action": "매수", "expr_values": {"source": "fixture", "bars": 230}},
     "ml": null, "decision": "BUY", "qty": 14,
     "sizing": {"budget_qty": 14, "weight_cap": 14, "sector_cap": 14, "cash_cap": 140, "final": 14},
     "order": {"client_order_id": "coid-1f0c…", "status": "ACCEPTED", "limit_price": 71100.0},
     "reasons": ["…", "사용자 설정: 점수 +2 …"]}
  ],
  "risk": {"skipped": [{"symbol": "000660.KS", "side": "buy", "reason": "sector_cap", "detail": "반도체 섹터 비중 한도 50%로 …"}],
           "daily_pnl_pct": 0.0, "halt": false},
  "orders": ["coid-1f0c…"],
  "duration_ms": 812,
  "errors": []
}
```
