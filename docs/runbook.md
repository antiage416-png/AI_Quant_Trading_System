# 운영 런북

모의투자와 소액 실전을 운영할 때 보는 문서다. 명령은 레포 루트에서 실행한다(`.venv/bin/qts`).
실전 전환(5절)과 실전 명령은 **사용자가 직접** 실행한다. Claude Code 에 맡기지 않는다.

**급할 때**

| 상황 | 명령 |
|---|---|
| 모두 멈추고 미체결 취소 | `qts kill --mode live --broker kis --reason "사유"` |
| 실전 새 주문만 끄기 | `qts live disable` |
| 다시 시작 | `qts resume --reason "사유"` |

`kill` 은 실행 중인 run-day 에도 다음 주문부터 적용된다. 취소 실패·미확인 건수가 0 이 아니면 증권사 앱에서 직접 취소한다. `kill` 은 보유 종목을 팔지 않는다.

## 1. 일일 점검

**장 시작 전 (08:50 이전)**
- [ ] `qts preflight` 가 모두 통과
- [ ] `qts orders --status UNKNOWN LOST` 가 비어 있음
- [ ] PC 가 켜져 있고 run-day 가 예약되어 있음(`docs/ops/schedule.md`)

**장 마감 후 (15:40 이후)**
- [ ] `data/reports/daily-YYYY-MM-DD.md`: 장부↔잔고 불일치 0, LOST 0
- [ ] run-day 결과 `status` 가 `ok`. `no_orders` 는 잔고·시세·사전 점검 문제로 주문을 건너뛴 날이다
- [ ] 생략된 주문의 사유 확인(`live_max_order` 등이 반복되면 4절)

**매주**: `qts drift --from <월요일> --to <금요일>` (실전은 `--env real`)

## 2. 장애 대응

### 2.1 UNKNOWN 이 여러 건
주문을 보냈지만 접수됐는지 모르는 상태다. **같은 주문을 손으로 다시 내지 않는다**(두 번 체결될 수 있음).
1. `qts kill …` 로 새 주문을 막는다.
2. `qts confirm --mode live --broker kis` 를 2~3분 간격으로 돌린다. 10분 안에 대부분 정리된다.
3. 10분이 지나면 LOST 가 된다. 증권사 앱의 주문 내역에서 같은 시각·종목·수량을 찾는다.
4. 확인했으면 `qts orders-resolve <client_order_id> --reason "앱에서 미접수 확인"`. 이 명령은 확인했다는 표시만 하고 수량은 바꾸지 않는다. 실제로 체결됐다면 봇은 그 수량을 모르므로 앱에서 직접 관리한다.
5. `qts resume --reason "…"`.

### 2.2 KIS 장애(잔고 조회 실패, 토큰 오류)
- 잔고를 확인할 수 없으면 사이클이 스스로 주문을 보류한다(`balance_unavailable`). 그대로 두면 된다.
- 이미 낸 주문이 걱정되면 증권사 앱에서 확인한다.
- 토큰 오류가 이어지면 `data/kis_token.json` 을 지우고 다시 실행한다(새로 발급됨).

### 2.3 시세 결측
- 절반 넘는 종목의 직전 거래일 종가가 없으면 그날 주문하지 않는다(`data_not_ready`).
- 값을 손으로 채우지 않는다. 다음 날까지 이어지면 `MARKET_DATA_SOURCE=kis` 를 검토한다.

### 2.4 장부와 잔고가 다름
1. `qts kill …`
2. 증권사 앱의 잔고·체결 내역과 `qts orders` 를 비교한다. 흔한 원인은 봇이 산 종목을 손으로 판 경우다.
3. 원인을 알기 전에는 `resume` 하지 않는다. `qts reset` 으로 덮지 않는다(주문 기록이 지워진다).

### 2.5 시계 오차 점검 실패
시각 서버(`config/live.json` `ntp_servers`)에 연결하지 못해도 실패다. WSL 은 절전 뒤 시계가 밀릴 수 있다: `sudo hwclock -s` 또는 Windows 에서 `wsl --shutdown`.

## 3. 비상정지와 재개
- 자동 발동: 당일 손실이 -3% 에 닿으면.
- 해제 전 확인: 원인, 미체결 주문 0건, LOST 0건, 잔고 일치.
- 해제: `qts resume --reason "사유"`. 실전은 `qts preflight` 도 다시 본다.
- 실전 전환 전에 모의투자에서 한 번 이상 해 본다: `qts kill --mode live --broker kis --reason 점검` → `qts resume --reason 점검끝`

## 4. 한도 변경
실전 한도는 `config/live.json` 의 `limits` 에서만 바꾼다.

| 항목 | 기본값 |
|---|---:|
| `max_order_krw` 1회 주문 금액 | 500,000원 |
| `max_daily_krw` 하루 주문 총액(매수+매도) | 2,000,000원 |
| `max_orders_per_day` 하루 주문 수 | 5건 |
| `max_positions` 봇 보유 종목 수 | 3종목 |

1. 바꾸는 이유를 커밋 메시지에 적는다. 올릴 때는 최근 `qts drift` 결과를 먼저 본다.
2. `qts preflight` 를 돌린다. 달라진 한도는 `events` 에 `live_limits_changed` 로 남는다.
3. 장중에 올리지 않는다.

**한도는 매도에도 적용된다.** 산 뒤에 값이 올라 평가액이 50만 원을 넘으면 봇이 팔지 못하고 `live_order_blocked` 알림만 남긴다. 이때는 증권사 앱에서 직접 판다. 이를 줄이려면 실전에서는 `QUANT_PER_TRADE_BUDGET=400000` 처럼 한도보다 여유 있게 둔다. 지금 값(1,000만 원) 그대로면 매수도 대부분 한도에 걸린다.

## 5. 실전 전환 (사용자가 직접)
1. `qts live readiness` 가 통과인지 확인한다. 미통과면 `enable` 이 거부된다.
2. `.env` 를 실전 값으로 바꾼다: 실전 키 3개, `QUANT_MODE=live`, `KIS_PAPER=false`, `KIS_REAL_ENABLED=true`, `QUANT_PER_TRADE_BUDGET=400000`.
3. 빌드 잠금을 푼다: `qts/broker/real_guard.py` 의 `REAL_TRADING_UNLOCKED` 를 `True` 로 바꿔 따로 커밋한다. 잠금 상태를 확인하는 테스트 3개가 실패하게 되므로 함께 고친다.
4. `qts preflight` 가 모두 통과하는지 본다.
5. `.env` 에 `QTS_LIVE_CONFIRM=I-UNDERSTAND` 를 넣는다(예약 실행에도 필요하다).
6. `qts live enable` → 실전 계좌번호 8자리의 끝 4자리 입력.
7. 첫날은 `qts run-day --mode live --broker kis` 를 직접 띄워 지켜본다.

되돌리기: `qts live disable` → `.env` 를 모의 값으로 → `REAL_TRADING_UNLOCKED = False`.

## 6. 키 교체
1. 장 마감 후, 미체결 0건일 때 한다.
2. `.env` 의 키를 바꾸고 `data/kis_token.json` 을 지운다.
3. `qts status --mode live --broker kis` 로 잔고가 조회되는지 확인한다.
4. 키나 계좌가 바뀌면 실전 활성화가 자동으로 꺼진다. 실전이면 `qts live enable` 을 다시 한다.
5. 키가 새어 나간 것 같으면 먼저 `qts kill`, 그다음 KIS 홈페이지에서 키를 폐기한다.
