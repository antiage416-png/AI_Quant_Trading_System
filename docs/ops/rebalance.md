# 리밸런싱 코어 운영법

계좌 안에 "코어" 몫을 금액으로 떼어 두고, 정한 종목을 목표 비중으로 유지한다. 지금은 원금 500만 원으로 켜져 있다. Mock·KIS 모의투자에서만 돌고, 실전은 설정으로도 켤 수 없다.

## 켜기

`config/rebalance.json` 에서 정한다.

| 값 | 뜻 |
|---|---|
| `capital_krw` | 코어 원금. 0 이면 꺼짐. 전략은 나머지 돈만 쓴다 |
| `symbols` | 코어 종목(2개 이상, `qts/data/universe.py` 안에서) |
| `method` | `erc`(위험 기여도 균등) · `inverse_vol`(역변동성) · `min_variance`(최소분산) |
| `invest_pct` | 코어 원금 중 주식 비율. 나머지는 현금 |
| `band_pct` | 목표와 이 %p 이내면 주문하지 않음 |
| `triggers` | `time` 주기마다 / `drift_pct` 이상 벌어지면 / 원금을 `cashflow_min_krw` 이상 바꾸면 제안 |
| `cooldown_days` | 한 번 실행(또는 거절)한 뒤 자동 제안을 쉬는 날 수 |
| `auto_execute` | `true` 면 승인 없이 주문. 기본 `false` |

## 하루 흐름

1. `run-day` 가 전략 주문을 낸 뒤 코어를 점검해, 필요하면 제안을 만들고 알린다(24시간 유효).
2. `qts rebalance status --mode live` 로 보고 `qts rebalance approve <번호> --mode live` 또는 `reject <번호>`. 승인은 장중에만 된다.
3. 매도가 모두 끝나면 `run-day` 가 매수를 낸다. `run-day` 를 돌리지 않았다면 `qts rebalance step --mode live` 를 끝날 때까지 되풀이한다.
4. 이력: `qts rebalance history`. `after` 는 체결이 끝난 뒤의 비중이다.

결과 상태: `done` 전부 체결 / `incomplete` 일부만 / `failed` 체결 없음. 남은 차이는 다음 제안에서 맞춘다.

## 막혔을 때

- "끝나지 않은 코어 주문이 있음 … LOST": 증권사 기록을 확인하고 `qts orders-resolve <client_order_id> --reason 내용`.
- 비상정지 중이던 리밸런스는 해제해도 이어지지 않는다. 새로 제안한다.

## 끄기

- 보유를 정리하고 끄기: `invest_pct` 를 0 으로 → `propose` → `approve` → 체결 뒤 `capital_krw` 를 0 으로.
- `capital_krw` 만 0 으로 바꾸면 코어 보유 주식은 그대로 남고, 전략도 팔지 않는다.
