# qts — 개인용 퀀트 트레이딩 시스템 + 금융 챗봇

한국 주식(KRX)을 대상으로 백테스트, 주문, 위험 관리, 리밸런싱을 하는 **단일 프로세스 트레이딩 시스템**(`qts`)입니다. 여기에 그 기록을 설명하고 금융 질문에 답하는 **챗봇**(`qchat`)을 붙였습니다. 서버 인프라 없이 Python과 SQLite만으로 한 대의 PC에서 돌아갑니다.

> ⚠️ 개인 학습·연구용입니다. 투자 권유가 아니며, 실전 계좌 주문은 코드에서 잠겨 있습니다(`REAL_TRADING_UNLOCKED = False`).

## 현재 상태 한눈에

| 영역 | 상태 |
|---|---|
| 백테스트·전략·검증 | 동작함. 다만 **채택된(approved) 전략이 없어** 실제 매수는 하지 않습니다 |
| ML 점수(Ridge·LightGBM) | 동작하지만 채택 기준 미달이라 **꺼져 있습니다** |
| 주문 | Mock·내부 가상장부에서만 동작을 확인했습니다. KIS 모의투자는 **아직 0일 운영** |
| 챗봇 | 테스트(가짜 LLM)는 모두 통과. **실제 LLM으로 잰 품질 지표는 아직 없습니다** |
| 테스트 | `pytest` 1,101개 통과(네트워크 없이), `ruff` 통과 |

---

## 만든 것

### 1. 트레이딩 시스템 `qts/`

| 단계 | 내용 |
|---|---|
| M0 기반 | 거래 비용(수수료·매도세, `Decimal`), KRX 휴장일 달력, 학습·검증·평가 3단 분할 |
| M1 백테스트 v2 | 포트폴리오 엔진. 신호 다음 거래일 시가 체결, 비용 반영 |
| M2 전략 언어 | 수식형 규칙 언어(formula DSL)와 전략 스펙(JSON 버전 관리 → 검증 통과 시 approved), Pine Script 내보내기 |
| M3·M5 ML | Ridge·LightGBM 점수, 워크포워드 검증, SHAP 설명. 채택 기준을 넘어야만 사이클에 쓰입니다 |
| M4 주문 | 주문 상태 기계(PENDING → 체결/취소/LOST), Mock 브로커, KIS 모의투자 어댑터 |
| M5 위험 | ATR 기반 수량 결정, 종목·섹터 비중 상한, 일 손실 한도 비상 정지(kill switch), VaR/CVaR, 일일 리포트 |
| M6 실전 준비 | 사전 점검(`qts preflight`), 백테스트와 모의 결과의 차이 리포트(`qts drift`), 실전 금액 한도와 이중 잠금 |
| M7-A 리밸런싱 | 장기 보유 몫(코어)의 목표 비중 리밸런싱. 주문은 사람이 승인해야 나갑니다 |

주요 명령: `qts backtest`, `qts strategy validate`, `qts cycle --dry-run`, `qts run-day`, `qts report`, `qts kill` / `qts resume`, `qts rebalance propose`

### 2. 챗봇 `qchat/`

엔진 하나(LangGraph 도구 호출 루프 + 출력 검사)에 봇 두 개를 얹었습니다.

| 단계 | 내용 |
|---|---|
| B0 공통 엔진 | `LLMClient`(Claude) 추상화, 도구 등록(신원 정보는 도구 인자로 받지 않고 서버가 주입), 토큰 예산, 대화 저장, 과정 기록 |
| B1 검색(RAG) | 구조 청킹 → bge-m3 임베딩(Qdrant 로컬) + 한국어 BM25(kiwi) → RRF. 동의어 사전, 점수 임계값. 검색 평가셋 80문항에서 **Recall@5 0.908** |
| B2 금융 상담 | 문서 근거로만 답하고 인용 번호를 붙입니다. 인용이 틀리거나 매수·매도 권유가 나오면 다시 만들고, 그래도 안 되면 안전 문구로 바꿉니다 |
| B3 투자 비서 | 내 트레이딩 기록을 **읽기 전용**으로 조회하는 도구 8개("왜 샀어?", "이번 주 성과는?"). 답의 숫자가 도구 결과와 다르면 막습니다 |
| B4 에이전트 경로 | 문서 검색·용어 사전·복리 계산 도구. 계산은 코드가 하고 LLM은 하지 않습니다 |
| B5 확장 | 차트 모양·뉴스 감성·리밸런싱 이력 도구, 예금·적금 금리 **실시간 조회**(금융감독원 API, 저장하지 않음), 사용자 문서 업로드(사용자별로 분리) |

주요 명령: `qchat ui`(Streamlit 화면), `qchat ingest`, `qchat search "PER"`, `qchat eval retrieval`, `qchat rates deposit`

---

## 설치와 실행

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # 필요한 키만 채웁니다(아래 표)
pytest -q && ruff check .       # 네트워크 없이 돕니다

qts backtest --help
qchat ingest                    # 처음 한 번: 문서 색인(임베딩 모델을 내려받습니다, 약 2GB)
qchat ui
```

| `.env` 키 | 쓰는 곳 | 없을 때 |
|---|---|---|
| `ANTHROPIC_API_KEY` | 챗봇 답변 | 챗봇이 답하지 못합니다 |
| `KIS_APP_KEY` 등 | KIS 모의투자 주문 | Mock 브로커·가상장부로 동작 |
| `FINLIFE_API_KEY` | 예금·적금 금리 조회 | 금리 질문에 "조회하지 못했다"고 답합니다 |
| `TELEGRAM_BOT_TOKEN` | 리포트 알림(선택) | 로그로만 남습니다 |

LightGBM은 시스템 라이브러리 `libgomp1`이 필요합니다(`sudo apt install libgomp1`).

## 폴더 구조

```
qts/          트레이딩: backtest · strategy · ml · broker · risk · rebalance · live · report
qchat/        챗봇: engine · rag · tools(advisor, finance) · products · eval · ui
config/       설정(JSON). 코드에 값을 박지 않습니다
corpus/       금융 상담 문서 23개와 동의어 사전
strategies/   전략 스펙(drafts → approved)
docs/         PRD, 단계별 보고(progress/), 운영 문서(runbook, ops/)
tests/        테스트(네트워크 차단, 가짜 LLM·가짜 임베딩)
```

## 안전장치

- **실전 주문 잠금.** 실전 경로는 빌드 상수와 설정, 확인 문구가 모두 맞아야 열립니다. 열려도 1회 50만 원, 하루 200만 원 한도가 걸립니다.
- **비상 정지는 테스트 편의로 끄지 않습니다.** 테스트에서는 설정 값만 바꿉니다.
- **키·계좌번호 마스킹.** 키와 계좌번호는 로그·예외·대화 기록에 남지 않게 마스킹하고, `.env`·DB·토큰 캐시는 커밋하지 않습니다.
- **챗봇은 종목 매수·매도를 권하지 않습니다.** 출력 검사 규칙을 테스트로 고정했습니다.
- **트레이딩 DB는 읽기 전용으로만 엽니다**(`mode=ro`).
- **금융감독원 금리는 저장하지 않습니다.** 약관 제9조 3항에 따라 금리 답변은 화면에만 보이고, 대화 기록에는 안내문만 남습니다.

---

## 앞으로 개선할 점

### 바로 해야 할 것(운영 전제)
- [ ] **KIS 모의투자 20거래일 운영.** 실전 진입 조건인데 아직 0일입니다. 확인하지 못한 TR ID 2개와 당일 매도 대금이 현금에 들어오는지도 이때 확인합니다.
- [ ] **2027년 휴장일과 매도세율 등록.** `config/krx_holidays.json`, `config/costs.json`에 없으면 2027년에는 주문하지 않습니다.
- [ ] **실제 LLM으로 챗봇 평가.** `qchat eval answer|advisor|paths|products`로 인용 정확도·금지 응답·지연·비용을 잽니다. 금융 상담의 기본 경로(fixed / agent / auto)를 이 결과로 정해야 합니다(지금은 임시로 `fixed`).

### 전략·AI
- [ ] **approved 전략 만들기.** 지금은 검증을 통과한 전략이 없어 기본 모드에서 매수하지 않습니다.
- [ ] **ML 피처 바꾸기.** 현재 피처 14개로는 Ridge·LightGBM 모두 예측력이 없었습니다. 수급, 업종 상대강도 같은 피처를 시도합니다.
- [ ] **생존편향 줄이기.** 유니버스가 현재 상장 종목 31개뿐이라 과거 성과가 낙관적입니다.
- [ ] 뉴스 감성 수집(M7-C), LEAN 연동(M7-B)은 시작하지 않았습니다.

### 챗봇
- [ ] **검색 속도.** 질문당 약 460ms로 목표 300ms를 넘습니다. 대부분 CPU 임베딩 시간이라 작은 모델이나 GPU, 질문 임베딩 캐시를 검토합니다.
- [ ] **비교 질문 검색.** "PER과 PBR 차이"처럼 두 개념을 비교하는 질문을 잘 놓칩니다. 질문 분해나 리랭커를 검토합니다.
- [ ] **평가셋 보강.** 자료 밖 질문이 10개뿐이라 임계값 판단이 흔들립니다. 30개 이상으로 늘립니다.
- [ ] **약어 검색.** PER처럼 약어로 물으면 동의어 사전에 기대서 찾습니다. 사전에 없는 약어는 놓칠 수 있습니다.
- [ ] **금융감독원 약관 확인.** "전송" 금지 조항이 금리를 LLM 제공자에게 보내는 것에도 해당하는지 확인합니다.
- [ ] **코퍼스 메타데이터 확인.** 문서 23개의 라이선스와 대부분의 기준일이 확인되지 않았습니다.

### 운영
- [ ] 노트북이 절전 중이면 OS 스케줄러가 돌지 않습니다. 상시 실행 환경을 정해야 합니다.
- [ ] 알림이 로그와 텔레그램뿐입니다.

단계마다 상세 보고(완료 기준, PRD와 달라진 점, 발견한 결함)는 [docs/progress/](docs/progress/)에 있습니다.

## 참고한 코드

다음 저장소의 일부 구조를 참고하거나 옮겨 고쳤습니다. 해당 파일 맨 위에 출처(저장소·경로·커밋)를 적었습니다.

- [edumgt/lumina-invest](https://github.com/edumgt/lumina-invest)
- [edumgt/investment-analysis](https://github.com/edumgt/investment-analysis)
- [antiage416-png/ai-quant-learning](https://github.com/antiage416-png/ai-quant-learning)
- [edumgt/domain-rag-lab](https://github.com/edumgt/domain-rag-lab) — `corpus/finance/`의 문서도 이 저장소의 샘플에서 왔습니다
