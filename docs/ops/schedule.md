# 운영 일정 — `qts run-day` 와 OS 스케줄러 (PRD F-C2)

qts 는 스케줄러를 내장하지 않는다(단일 프로세스 원칙). 하루 일정은 `qts run-day` 한 번이 맡는다. 날마다 그 명령을 띄우는 일은 OS(cron·launchd·작업 스케줄러)에 맡긴다.

## run-day 가 하는 일 (config/orders.json `schedule`)

| 시각(KST) | 단계 |
|---|---|
| 시작(예: 08:50) | 휴장일·장 시간 변경일 확인(config/krx_holidays.json). 휴장일이면 기록만 남기고 끝낸다 |
| `order_start` 09:00 (늦은 개장일은 개장 시각) | 사이클: 열린 주문 체결 확인 → 브로커 잔고 검증 → **직전 거래일 종가**로 신호 → 위험 게이트 → 주문 직전 현재가 재조회 → 지정가(±n틱) 주문 |
| `confirm_interval_sec` 120초마다 | 체결 확인(오래된 순, 당일 목록 1회, 30분 미체결 자동 취소, 10분 미확인 → LOST). 열린 주문이 없거나 `confirm_until` 15:30 이면 멈춘다 |
| `report_at` 15:40 | 최종 체결 확인 → 브로커 잔고 스냅샷 → 장부↔잔고 대조 → `data/reports/daily-YYYY-MM-DD.md`·`.json`(운영 기록) → 위험 지표 계산 → `data/reports/YYYY-MM-DD.md`(일일 리포트, `qts report --date` 로 다시 만들 수 있음) → 텔레그램 요약(설정했을 때) |

- 전날 15:40 에 따로 "신호 계산"을 돌리지 않는다. 09:00 사이클이 직전 거래일 종가까지의 일봉만 잘라 쓰므로 결과가 같다. 이렇게 하면 밤사이 상태(체결·잔고)가 바뀌어도 주문 직전 값으로 판단한다.
- 직전 거래일 종가가 절반 넘는 종목에서 확인되지 않으면(데이터 원천 지연) 그날 주문을 보류한다(`skip_reason=data_not_ready`).
- 도중에 프로세스가 죽어도 안전하다. PENDING 은 다음 확인 회차에 UNKNOWN 으로 바뀌고, 당일 목록과 대조된다. `qts confirm --mode live --broker kis` 를 수동으로 돌려도 된다.

## cron (Linux·WSL)

```cron
# 평일 08:50 KST 에 하루 운영 시작. 휴장일은 run-day 가 알아서 건너뛴다.
CRON_TZ=Asia/Seoul
50 8 * * 1-5  cd /path/to/qts && .venv/bin/qts run-day --mode live --broker kis >> data/logs/run-day.log 2>&1
# (선택) 장중 체결 확인을 run-day 와 따로 한 번 더
*/10 9-15 * * 1-5  cd /path/to/qts && .venv/bin/qts confirm --mode live --broker kis >> data/logs/confirm.log 2>&1
```

- WSL 은 cron 서비스가 기본으로 꺼져 있다: `sudo service cron start`. 노트북이 잠들면 실행되지 않는다(PRD §9 열린 질문: 실행 환경).
- `CRON_TZ` 를 지원하지 않는 cron 이면 시스템 시간대를 Asia/Seoul 로 두거나 UTC 로 환산한다(08:50 KST = 23:50 UTC 전날).

## launchd (macOS)

`~/Library/LaunchAgents/com.qts.runday.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.qts.runday</string>
  <key>WorkingDirectory</key><string>/path/to/qts</string>
  <key>ProgramArguments</key>
  <array><string>/path/to/qts/.venv/bin/qts</string><string>run-day</string>
         <string>--mode</string><string>live</string><string>--broker</string><string>kis</string></array>
  <key>StartCalendarInterval</key>
  <array>
    <dict><key>Weekday</key><integer>1</integer><key>Hour</key><integer>8</integer><key>Minute</key><integer>50</integer></dict>
    <dict><key>Weekday</key><integer>2</integer><key>Hour</key><integer>8</integer><key>Minute</key><integer>50</integer></dict>
    <dict><key>Weekday</key><integer>3</integer><key>Hour</key><integer>8</integer><key>Minute</key><integer>50</integer></dict>
    <dict><key>Weekday</key><integer>4</integer><key>Hour</key><integer>8</integer><key>Minute</key><integer>50</integer></dict>
    <dict><key>Weekday</key><integer>5</integer><key>Hour</key><integer>8</integer><key>Minute</key><integer>50</integer></dict>
  </array>
  <key>StandardOutPath</key><string>/path/to/qts/data/logs/run-day.log</string>
  <key>StandardErrorPath</key><string>/path/to/qts/data/logs/run-day.log</string>
</dict></plist>
```

`launchctl load ~/Library/LaunchAgents/com.qts.runday.plist` 로 등록한다. Mac 시간대가 KST 가 아니면 Hour 를 환산한다.

## 비상 상황

| 상황 | 명령 |
|---|---|
| 즉시 멈춤(미체결 전량 취소 요청) | `qts kill --mode live --broker kis --reason "사유"` |
| 다시 시작 | `qts resume --reason "사유"` |
| 미확인·LOST 주문 확인 | `qts orders --status UNKNOWN LOST` → 증권사 앱에서 같은 시각·종목 주문을 확인 |
| 장부↔잔고 확인 | `qts status --mode live --broker kis` |

## 키 없이 리허설(mock)

```bash
qts run-day --mode live --broker mock --source yahoo --strategy <approved-id>                         # 장 시간에
qts run-day --mode live --broker mock --source mock --signal-mode custom --no-wait --ignore-market-hours  # 아무 때나(점검용)
```

mock 브로커 계좌는 `data/mock_broker.json` 에 저장된다(지우면 초기 자본으로 다시 시작). `--ignore-market-hours` 는 mock 에서만 받는다. 이 옵션을 써도 신호 기준일 종가가 없으면(예: 15:40 이후인데 오늘 봉이 아직 없음) 주문하지 않는다.
