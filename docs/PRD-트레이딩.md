# PRD — 나만의 퀀트 트레이딩 시스템 (v0.1)

- 작성: 2026-12-04 · 근거: `분석노트/01~03` (원본 코드는 이 대화에서 다시 읽지 않음)
- 기준 커밋: lumina-invest 3459717 · investment-analysis 12f423d · domain-rag-lab 85b2959 · ai-quant-learning 56c6707
- 짝 문서: `챗봇/PRD-챗봇.md` (투자 비서 챗봇이 이 시스템의 데이터를 읽는다)
- 표기: **[결정]** 권장안으로 확정, 바꾸려면 사용자가 지시 · **[확인]** 구현 전 확인 필요 · (PRD n) 분석노트의 PRD 후보 번호

---

## 0. 한 줄 요약
lumina-invest `local-py`를 뼈대로, **연습 레포의 정확한 백테스트 회계**, **서버 auto_trade의 주문·체결 안전장치**, **formula DSL 전략 언어**를 합치고, AI 점수를 **검증을 통과했을 때만** 매매에 반영하는 단일 프로세스 자동매매 시스템. KIS 모의투자에서 충분히 돌린 뒤 소액 실전으로 간다.

## 1. 배경·목표·비목표

### 배경
- 강사님 원본은 기능은 많지만, 백테스트 비용 2배 과대(local-py), 신호 봉 종가 체결, 표본 내 ML 평가·라벨 누수, 실주문 전에 장부를 체결하는 문제가 있다.
- 연습 레포는 회계·체결·누수 검사가 정확하지만 1종목이고 위험관리·주문 계층이 없다.
- 두 쪽을 합치면 "검증 가능한" 시스템이 된다.

### 목표
1. 같은 전략 정의(formula DSL)로 **백테스트 → 모의투자 → 실전**이 같은 체결 규칙으로 돈다.
2. AI 점수의 기여를 **규칙만 쓴 기준선과 비교해 숫자로** 보여준다.
3. 실주문은 멱등·체결 확인·비상정지를 갖추고, 실계좌를 진실 원천으로 쓴다.
4. 모든 판단은 사이클 로그에 구조화해 남겨 챗봇이 설명할 수 있다.

### 비목표 (1차 범위 밖)
- 분봉 단타(공격 모드) 실전 운용, 해외주식·코인, 다중 사용자 서버(PostgreSQL·Redis·Celery·AWS)
- 챗봇이 주문을 실행하는 기능
- 뉴스 감성을 매매 시그널에 넣는 것(이력·검증 전까지)

## 2. 사용자와 운영 시나리오
- 사용자: 나 1명(운영자 겸 개발자). 노트북/개인 서버에서 단일 프로세스로 실행.
- 시나리오
  1. **연구**: 전략 산식을 쓰고 → 백테스트 → 워크포워드 검증 → 합격하면 전략 스펙 버전 저장.
  2. **모의 운영**: 장 시작 전 신호 계산(전일 종가 확정) → 장 시작 직후 KIS 모의계좌 주문 → 체결 확인 루프 → 장 마감 후 일일 리포트.
  3. **실전**: 모의 운영 합격 조건(§8 M6) 충족 후 소액 한도로 전환.
  4. **질문**: "오늘 왜 000660을 샀어?" → 챗봇이 사이클 로그·SHAP를 읽어 답한다.

## 3. 시스템 구성

### 층별 출처 [결정]
| 층 | 출처 | 비고 |
|---|---|---|
| 시세·유니버스·캐시·CLI | lumina local-py | 31종목(반도체·IT·K뷰티) 그대로 시작 → 더존비즈온(012510) 2026-07-15 상장폐지로 30종목(2026-12 M3 후속) |
| 지표 | local-py indicators + formula.py 함수 | Wilder RSI로 통일 |
| 전략 규칙 언어 | lumina formula.py (AST 화이트리스트, shift≥1 2중 차단) | entry/exit를 산식으로 |
| 백테스트 체결·비용·장부 | 연습 레포 day44·45 | local-py backtest 대체 |
| 누수·분할 검증 | 연습 레포 day46·47 → 워크포워드로 확장 | |
| AI 점수 | 1차 ml_symbol_score(Ridge) 개념 → 2차 LightGBM + xai(TreeSHAP) | 학습·검증은 새로 작성 |
| 사이징·위험 | IA RiskManager(ATR 1%, VaR/CVaR, HHI) + local-py risk_guard | 실제 비중 기준 |
| 주문·체결 | lumina 서버 auto_trade(PENDING·clientOrderId·UNKNOWN/LOST·confirm_fills·emergency_halt) + local-py broker.py(KIS 직접) | 게이트웨이 없이 KIS 직접 |
| 리밸런싱(2차) | IA ERC·역변동성 + lumina rebalance.py | 중복 주문 결함 수정 후 |
| 교차검증(2차) | IA lean-hyundai 구조 | |

### 모듈 구성 (패키지 `qts/`)
```
qts/
  config.py        설정(.env → 환경변수 → CLI), 비용 설정 로드
  calendar.py      KRX 거래일·휴장일, 다음 거래일
  data/            market_data(yahoo/kis/mock), universe, 캐시
  features/        지표, formula DSL(파서·평가·Pine 내보내기), ML 피처
  strategy/        전략 스펙 로드·검증, 신호 생성(규칙 + ML 결합)
  ml/              학습·워크포워드·평가·모델 저장, xai
  backtest/        체결·비용·장부(Decimal), 포트폴리오 엔진, 지표
  risk/            사이징, risk_guard, 위험 지표
  broker/          KIS 클라이언트, Mock, 호가 단위, 주문 상태 기계
  engine/          사이클 단계 함수, 체결 확인 루프, 비상정지
  store/           SQLite 저장소(주문·사이클 로그·위험 상태·스냅샷)
  report/          일일 리포트, 알림(텔레그램 선택)
  cli.py
```

## 4. 기능 요구사항

### 4.1 데이터·유니버스·거래일
- F-D1 일봉 OHLCV: Yahoo(기본)·KIS(기간별 100영업일 분할)·Mock. 캐시 유지.
- F-D2 **KRX 휴장일 달력**(연도별 파일 + 주말). `next_trading_day()`, 누락 날짜 검사. 휴장일에는 사이클이 주문 단계를 건너뛴다. (결함 #7)
- F-D3 자료 품질: 0 이하 가격 제거, 거래정지(거래량 0·가격 변동 0) 표시. 신호 계산에 필요한 봉이 없으면 **그 종목은 계산 중단**(추정 채움 금지, 연습 day45 규칙).
- F-D4 실주문 가격은 캐시된 종가가 아니라 **주문 직전 KIS 현재가**로 다시 조회. (결함 #8)

### 4.2 전략 규칙 언어와 전략 스펙
- F-S1 formula DSL 이식: AST 화이트리스트, 함수 36개(원본 `make_functions` 36개 — lumina README 의 37 은 오기, 2026-12 확인), 2,000자·400노드 제한, `shift` 음수·0 금지(파싱·실행 2중). 변수에 `ml_score`(§4.3)를 추가할 수 있게 확장점만 둔다.
- F-S2 전략 스펙 JSON (local-py 형식 + 계약서 1절 합격 기준):
```json
{
  "id": "rsi-trend-v1", "version": 3, "checksum": "sha256-16자",
  "universe": ["005930.KS", "000660.KS"],
  "entry": "rsi(close,14) < 35 and close > sma(close,200)",
  "exit":  "rsi(close,14) > 65 or close < sma(close,200)*0.97",
  "ml": {"enabled": true, "model_id": "ridge-2026-12-wf", "use": "rank"},
  "position_sizing": {"max_symbols": 5, "risk_per_trade_pct": 1.0, "atr_mult": 2.0},
  "stops": {"take_profit_pct": null, "stop_loss_pct": 7.0},
  "acceptance": {"max_mdd_pct": 20, "min_trades": 30, "min_cagr_pct": 0, "must_beat_baseline": true},
  "backtest_result": {"period": "...", "metrics": {}, "engine": "qts-1"}
}
```
- F-S3 합격 기준을 통과한 스펙만 `status=approved`로 저장, 실매매는 approved 스펙만 사용. 스펙 universe 밖 종목에는 규칙을 적용하지 않는다(서버 `QUANT_SPEC_UNIVERSE_STRICT`를 기본 ON).
- F-S4 Pine Script v6 내보내기 유지(TradingView 교차 확인용).
- F-S5 신호는 **상태 신호**(보유해야 하는가)로 통일하고, 이벤트 신호(골든크로스 등)는 `crossover()`로 표현한다.

### 4.3 AI 점수와 규칙의 역할 분담 [결정]
- **규칙 = 진입 후보 필터, ML = 후보 순위와 수량 가중.** (PRD 11번 ①안)
  - 이유: 지금 구조(규칙이 ML을 덮어씀)는 AI 효과를 측정할 수 없다(S6). ①안은 "같은 규칙 + 순위 없음(무작위/규칙 점수)" vs "같은 규칙 + ML 순위"를 그대로 비교할 수 있다.
  - `ml.use`: `off` | `rank`(후보 중 상위 max_symbols 선택) | `weight`(수량 × (0.5 + 0.5·score), 0~1 클립). 기본 `rank`.
  - DSL 변수 `ml_score`(②안)는 2차에서 확장점으로만 연다.
- 청산(exit)은 규칙·손절이 우선하고 ML은 청산을 막지 못한다.
- F-M1 1차 모델: Ridge 회귀(5거래일 뒤 수익률), 피처 14개(수익률 1/5/20, MA5/20/60 괴리, Wilder RSI, MACD·히스토그램(종가 대비), BB 위치·폭, 20일 변동성, 거래량 비율, ATR%; 2026-12 사용자 결정으로 9~12 → 14). **가격 수준 피처 금지**(비정상).
- F-M2 2차 모델: LightGBM(회귀 또는 3-class) + TreeSHAP(`pred_contrib`)로 신호별 기여 상위 5개 저장.
- F-M3 라벨: 미래 수익률이 없는 마지막 h행은 **학습에서 제거**(lumina 라벨 결함 수정). 타깃 기간 h=5.
- F-M4 모델 레지스트리: `models/{model_id}/` 에 모델 파일·피처 목록·학습 구간·검증 성과·코드 checksum. 사이클 로그에 `ml_model_id`, `ml_trained_until` 기록.
- F-M5 **채택 기준**(§4.5 검증을 통과해야 `ml.enabled=true` 가능): 워크포워드 표본 외 IC 평균 > 0.02 이고 IC 양수 비율 ≥ 55%, **겹치지 않는 표본(h일 간격) IC 의 t값 ≥ 2**(2026-12 추가: 랜덤워크 데이터에서 앞 두 기준이 거의 통과해 위양성 방지), 그리고 같은 규칙의 ML off 대비 표본 외 샤프 개선. 기준 미달이면 시스템은 규칙만으로 돈다.
- F-M6 배치 재학습: 주 1회(장 마감 후), 유니버스는 **현재 universe에서 생성**(sagemaker 하드코딩 결함 수정).

### 4.4 백테스트 엔진
- F-B1 체결 규칙 [결정]: 신호는 t일 종가로 확정 → **t+1 거래일 시가 체결**. 시가가 없거나 거래정지면 **취소(이월 없음)**. 자료 미확인이면 계산 중단. 실거래도 같은 규칙. (PRD 23)
- F-B2 비용 설정 파일 하나 `config/costs.json` (백테스트·실거래 슬리피지 기록·LEAN 대조 공유, PRD 24):
```json
{
  "broker": "KIS-뱅키스", "commission_rate": 0.000140527,
  "slippage_bps": 5,
  "sell_tax_by_year": {
    "2025": {"KOSPI": 0.0015, "KOSDAQ": 0.0015},
    "2026": {"KOSPI": 0.0020, "KOSDAQ": 0.0020}
  },
  "rounding": "floor_won_per_fill"
}
```
  - 2026년 세율: 코스피 증권거래세 0.05% + 농어촌특별세 0.15% = 0.20%, 코스닥 0.20% (2026-01-01 양도분부터). 2025년 값은 연습 레포 기준.
  - 수수료율은 **[확인]** 실제 계좌의 수수료표로 바꾼다. 비용은 편도 기준이고 이름에 "편도/왕복"을 혼동하지 않는다(결함 #1).
- F-B3 회계: Decimal, 건별 원 미만 버림, **비용 포함 최대 정수 수량**, 현금 음수 불가, 장부 일관성 검사(현금 + 평가액 = 자산, 매 봉).
- F-B4 **포트폴리오 단위**(다종목 동시 보유, max_symbols, 현금 공유). 지표는 증분 계산(O(n²) 제거, 결함 #3).
- F-B5 성과 지표 두 묶음 분리 보고 (PRD 27):
  - 일별 자산 기준: CAGR, 연변동성, 샤프(√252), 소르티노, MDD·회복 기간, 노출 비율, 회전율
  - 거래 단위: 거래 수, 승률, 손익비, 평균 보유일, 거래당 평균 비용
- F-B6 기준선 동시 계산: 동일가중 보유(Buy&Hold), 규칙만(ML off).
- F-B7 결과는 `runs/{run_id}/`에 설정·스펙 checksum·데이터 해시·거래 내역 CSV·자산 곡선 저장(재현성).

### 4.5 검증
- F-V1 **접두사 불변 테스트**(PRD 25): 모든 지표·DSL 함수·ML 피처에 대해 "앞 N행만으로 다시 계산한 값 = 전체 계산의 앞 N행". 일부러 `shift(-1)`을 넣은 함수가 실패하는지도 테스트. CI 필수.
- F-V2 3단 분할(PRD 26): 개발 / 검증(워크포워드) / **최종 평가 구간**(마지막 12개월, 열람 횟수 기록·1회 원칙). 구간 경계는 설정 파일 해시로 고정.
- F-V3 워크포워드: 확장 창 학습 → 다음 3개월 예측, **purge = h(5)거래일 + embargo 5거래일**. 표본 외 예측만 이어 붙여 백테스트.
- F-V4 ML 평가 지표: IC(스피어만)·IC 양수 비율, 분류면 클래스별 정밀도·재현율과 "항상 상승" 기준선 대비 개선. 정확도 단독 금지.
- F-V5 패턴 피처(지지·저항, H&S 등 극값 기반)는 `order`봉 지연을 적용하고 F-V1을 통과해야 채택. 갭 "메움" 판정은 피처 금지.
- F-V6 (2차) LEAN 교차검증: 같은 전략·같은 비용으로 LEAN 실행 → 거래 목록·최종 자산 차이 ≤ 1% 확인.
- F-V7 (운영 중) 백테스트-실거래 괴리 측정: 같은 날 신호 기준 예상 체결가 vs 실제 체결가, 슬리피지 분포.

### 4.6 위험관리·사이징
- F-R1 사이징 = **min(ATR 1% 룰, 종목 비중 상한, 1회 예산, 현금 기준 비용 포함 최대 정수 수량)** (PRD 28). ATR은 Wilder 평활.
- F-R2 risk_guard 유지·확장: 쿨다운, 일 주문 수, 종목 비중 30%, 섹터 비중 상한(기본 50%), 일손실 -3% → 비상정지, kill switch.
- F-R3 서버 방식 추가분: **미체결 매수 금액을 비중에 포함**, **미확정 매도 예약분(LOST 포함) 차감**, 주문이 미체결·skipped면 쿨다운 슬롯 반환.
- F-R4 위험 지표(일 1회 계산, 챗봇 `get_risk_status`로 노출): 실제 비중 기준 Historical VaR/CVaR(95%, 1일), HHI, 종목별 위험 기여도.
- F-R5 live에서 위험 상태 저장소(SQLite)를 읽거나 쓸 수 없으면 **주문 금지**.

### 4.7 주문·체결 계층 (가장 중요)
- F-O1 주문 상태 기계: `PENDING → ACCEPTED → PARTIALLY_FILLED → FILLED` / `REJECTED` / `CANCEL_REQUESTED → CANCELLED` / `UNKNOWN → (재확인) → … | LOST`.
- F-O2 **주문 전에 PENDING 행을 먼저 커밋**하고 `client_order_id`(uid·종목·방향·날짜·순번 해시)를 붙인 뒤 전송.
- F-O3 KIS 직접 호출이므로 멱등 재전송 대신: 전송 결과가 불명확(타임아웃·네트워크)하면 **UNKNOWN**, 다음 확인 회차에 **당일 주문 목록과 종목·방향·수량·시각으로 대조**. 같은 조건 주문이 2건 이상이면 자동 매칭하지 않고 UNKNOWN 유지 + 알림(S4 대응). 10분 넘게 못 찾으면 LOST.
- F-O4 **호가 단위 맞춤**(KRX 가격대별 표. 매수 지정가는 호가 단위로 내림, 매도 지정가는 올림) (결함 #5). 지정가 기본, 가격 = 주문 직전 현재가 기준 ±n틱(설정).
- F-O5 체결 확인 루프(2분 주기 또는 사이클 끝): 오래된 순 순환, 소프트 데드라인, 당일 목록 회차당 1회 조회, FILLED 시 슬리피지(%) 기록, N분 미체결 자동 취소(기본 30분, 시가 체결 정책과 맞춤).
- F-O6 **KIS 모의투자 체결 추정**: 모의는 체결 목록이 비어 오므로 주문 전후 보유수량 변화로 체결 수량을 추정(`holdings_inference`), 상태에 `fill_source=inferred` 표시.
- F-O7 장부 반영은 **체결 확인 뒤**에만 (결함 #4·S1). live에서는 가상 장부를 쓰지 않고 매 사이클 KIS 잔고를 검증해 진실 원천으로 쓴다(holdings 누락·평가액 ≤0·음수 수량 = 오류로 처리, 주문 보류).
- F-O8 **봇 소유 범위**: 자동 청산 대상 = (봇이 낸 체결 BUY 종목) ∩ 실제 보유. 사용자가 직접 산 종목은 건드리지 않는다.
- F-O9 실전(real) 안전 한도: 1회 주문 금액·일 총 주문 금액 상한(설정, 기본 50만 원/200만 원), 분당 호출 제한 준수, 실전 전환은 설정 + CLI 확인 문구 2중.

### 4.8 운영 모드와 사이클
- F-C1 모드: `backtest` / `paper`(내부 가상 체결) / `kis_paper`(KIS 모의) / `kis_live`. signal_mode는 `spec`(approved 스펙 규칙, 기본)과 `custom`(점수 임계값 + MA20 추세 필터) 2개. 공격 모드는 1차 제외(코드는 남기되 force_buy 기본 OFF).
- F-C2 일봉 운영 일정 [결정]: 15:40 이후 데이터 확정·신호 계산 → 다음 거래일 09:00~09:05 주문 → 체결 확인 루프 → 15:40 일일 리포트·스냅샷. 장중 반복 사이클 없음(1차).
- F-C3 **사이클을 단계 함수로 분해**(S7): `load_state → collect_data → build_candidates → score(rule, ml) → plan_orders(sizing) → risk_gate → submit → record`. 각 단계 입력·출력은 dataclass, 단위 테스트 가능.
- F-C4 비상정지: kill switch ON + 사유 + 자동매매 OFF + **미체결 전량 취소 요청**(실패해도 정지 진행) + 알림 + 감사 로그. 해제는 CLI `resume`(사유 입력).
- F-C5 CLI: `signals / cycle / confirm / loop / status / orders / backtest / validate / train / kill / resume / report`.

### 4.9 사이클 로그 스키마 (챗봇 데이터 원천)
SQLite `cycles` 테이블 + JSON 칼럼. 챗봇 도구는 이 구조만 읽는다.
```json
{
  "cycle_id": "2026-12-05T09:00:03+09:00#1", "mode": "kis_paper", "spec_id": "rsi-trend-v1@3",
  "data": {"source": "yahoo", "asof": "2026-12-04", "symbols": 31, "failed": []},
  "candidates": [
    {"symbol": "000660.KS", "rule": {"entry": true, "exit": false, "expr_values": {"rsi": 31.2, "sma200": 171000}},
     "ml": {"score": 0.42, "rank": 1, "model_id": "ridge-2026-12-wf", "shap_top": [["ret_20", -0.11], ["rsi14", 0.09]]},
     "decision": "BUY", "qty": 12, "sizing": {"atr_rule": 14, "weight_cap": 20, "cash_cap": 12},
     "reasons": ["entry 산식 충족", "ML 순위 1/4"]}
  ],
  "risk": {"skipped": [{"symbol": "005930.KS", "reason": "sector_cap", "detail": "반도체 52% > 50%"}],
           "daily_pnl_pct": -0.4, "halt": false},
  "orders": ["coid-…"], "duration_ms": 8120, "errors": []
}
```
- `orders` 테이블: client_order_id, kis_order_no, symbol, side, qty, limit_price, status, filled_qty, avg_fill_price, slippage_pct, fill_source, origin(auto/manual/rebalance), created/updated_at, cycle_id.
- `snapshots`: 일별 현금·보유·평가액·위험 지표. `events`: 비상정지·설정 변경·모델 교체 감사 로그.

### 4.10 리밸런싱 코어 포트폴리오 (2차)
- 목표 비중은 기대수익률 mu가 필요 없는 방식만: 역변동성·ERC(scipy 최적화)·최소분산.
- 이식 전 수정: R1(열린 주문 반영 + 실행 후 쿨다운), R2(매도 체결 후 매수), R3(미보유 섹터 종목 시세 조회), 허용 오차 밴드(PRD 29), 비용·세금 반영.
- 전략 매매 계좌 몫과 코어 몫을 금액으로 분리(같은 계좌 안 가상 칸막이).

## 5. 비기능 요구사항
- 안전: 실전 키는 `.env`(git 제외)·OS 키체인 선택, 로그에 키·계좌번호 마스킹. 실전 전환 2중 확인.
- 재현성: 모든 백테스트·학습은 설정·데이터 해시·코드 checksum 기록, 난수 시드 고정.
- 테스트: local-py 기존 32개 유지 + 접두사 불변 + 회계 손계산 대조(연습 day48) + 주문 상태 기계 + 호가 단위 + KIS 응답 모의(네트워크 없이). 목표 커버리지 핵심 모듈 80%.
- 성능: 31종목 일봉 사이클 60초 이내, 5년 31종목 백테스트 30초 이내.
- 의존성: Python 3.11+, pandas·numpy·scikit-learn·lightgbm·scipy. 서버 인프라 없음, SQLite.
- 관측: 구조화 로그(JSON), 일일 리포트(텍스트/마크다운), 텔레그램 알림 선택.

## 6. 결정 사항 요약
| # | 항목 | 결정(권장) | 근거 |
|---|---|---|---|
| D1 | 뼈대 | local-py, 단일 프로세스 | 외부 의존 없음, 테스트 존재 |
| D2 | 저장소 | state.json → **SQLite** | 주문 상태·로그 조회·챗봇 읽기 |
| D3 | 봉 주기 | 일봉 | 비용 0.2% 세금에서 단타 불리, 검증 쉬움 |
| D4 | 체결 규칙 | 다음 거래일 시가, 불가 시 취소 | 연습 레포 day45, 백테스트=실거래 |
| D5 | ML 역할 | 규칙 필터 + ML 순위 | AI 효과 측정 가능 |
| D6 | 1차 모델 | Ridge → 2차 LightGBM+SHAP | 단순한 것부터, SHAP은 챗봇 설명용 |
| D7 | 주문 경로 | KIS 직접(게이트웨이 없음) + 목록 대조 | stock-coin-trade 의존 제거 |
| D8 | 세율 | 연도별 표, 2026년 0.20% | 2026-01-01 개정 |
| D9 | 공격 모드 | 1차 제외 | 회전 비용·force_buy 위험 |

## 7. 마일스톤과 완료 기준
| 단계 | 내용 | 완료 기준 |
|---|---|---|
| M0 기반 | 새 레포 `qts`, local-py 이식, 연습 day44~47 코드 이식(경로 하드코딩 제거, PRD 30), SQLite 저장소 | 기존 테스트 32개 + 이식 테스트 통과, `cycle --mode paper` 동작 |
| M1 백테스트 v2 | 다음 시가 체결·비용 파일·Decimal 회계·포트폴리오·지표 2묶음·기준선 | 손계산 대조 3건 일치, 접두사 불변 CI 통과, 5년×31종목 30초 |
| M2 전략 언어 | formula DSL 이식, 스펙 JSON·합격 기준·approved 저장, 사이클 단계 분해 | 템플릿 4종 백테스트, `QUANT_SPEC_UNIVERSE_STRICT` 테스트 |
| M3 검증·AI 1차 | 3단 분할·워크포워드(purge/embargo)·Ridge·IC·채택 기준 | 표본 외 리포트 생성, 채택/불채택 자동 판정 |
| M4 주문 계층 + 모의 | 상태 기계·PENDING·UNKNOWN/LOST·호가 단위·체결 확인·보유수량 추정·휴장일·사이클 로그 스키마·비상정지 | KIS 모의 10거래일 무오류, 장부=잔고 일치 |
| M5 AI 2차·위험 | LightGBM+SHAP, ATR 사이징, VaR/CVaR·HHI, 일일 리포트·알림 | SHAP 상위 기여가 사이클 로그에 저장 |
| M6 소액 실전 | 실전 안전 한도, 2중 확인 | 진입 조건: 모의 20거래일 이상 무사고 + 괴리(슬리피지) 측정 완료 |
| M7 (2차) | 리밸런싱 코어, LEAN 교차검증, 감성 이력 수집 | 각 항목별 테스트 |

챗봇 PRD의 투자 비서는 **M4의 사이클 로그 스키마**가 나온 뒤 시작한다(그 전에는 Mock 데이터로 개발 가능).

## 8. 성공 지표
- 백테스트: 손계산 대조 오차 0원, 누수 테스트 100% 통과.
- 검증: 채택된 전략의 최종 평가 구간 성과가 검증 구간 대비 크게 무너지지 않음(샤프 하락 50% 이내).
- 운영: UNKNOWN→LOST 비율 0%, 장부-잔고 불일치 0건, 비상정지 시 미체결 취소 100%.
- AI: ML on/off 표본 외 비교 리포트가 매 재학습마다 자동 생성.

## 9. 위험과 열린 질문
- 데이터: Yahoo 한국 종목 수정주가·결측 품질 **[확인]**. 필요하면 KIS 일봉을 기본으로.
- KIS 모의투자 체결 목록 공백 → 추정 체결의 오차. 부분 체결 추정은 불완전.
- 수수료율·호가 단위 표·휴장일 목록은 매년 갱신 **[확인]**.
- 생존편향: 31종목은 현재 기준 선정 → 백테스트 성과 과대 가능(연습 day49 보고서 형식으로 명시). 실제 사례: 더존비즈온은 2026-07 상장폐지되어 Yahoo 자료 자체가 사라졌고 유니버스에서 빠졌다.
- 열린 질문: 실전 초기 자금 규모, 알림 채널(텔레그램?), 실행 환경(노트북 vs 상시 서버).

## 10. 참고 파일 목록 (구현 때 Claude Code가 읽을 것)
**lumina-invest (3459717)**
- `local-py/` 전체 (뼈대), 특히 `strategy.py`(apply_to_signal), `broker.py`, `risk_guard.py`, `store.py`, `auto_trade.py`
- `app/services/auto_trade.py`: `_place_live_order_via_gateway`, `confirm_live_fills`, `emergency_halt`, `_validated_kis_balance`, 봇 소유 범위 부분
- `app/services/formula.py` (DSL 전체), `app/services/xai.py`, `app/services/ml_symbol_score.py`, `app/services/signal_mode.py`
- `app/services/brokers/stock_coin_trade_gateway.py` (틱 사이즈·장시간·휴장일)
- `docs/contracts/kis-autotrade-api.md` (주문 상태·holdings_inference)
- (2차) `app/services/rebalance.py`, `app/services/patterns.py`
**ai-quant-learning (56c6707)**
- day44 비용(`costs-day44/`), day45 체결 규칙, day46 기간 분할, day47 접두사 불변 테스트, day48 손계산 대조, day49 생존편향 보고서
**investment-analysis (12f423d)**
- `app/src/RiskManager.py`(ATR 사이징·VaR/CVaR·HHI), `app/src/PortfolioOptimizer.py`(risk_contributions·ERC), `lean-hyundai/`(교차검증 구조)
