# PRD — 챗봇 2종: 투자 비서 · 금융 상담 (v0.1)

- 작성: 2026-12-04 · 근거: `분석노트/02-핵심-로직-대화3.md`, `03-대조-분석-대화2.md` 외
- 기준 커밋: lumina-invest 3459717 · domain-rag-lab 85b2959
- 짝 문서: `트레이딩/PRD-트레이딩.md` (투자 비서가 읽는 데이터의 스키마는 그 문서 §4.9)
- 표기: **[결정]** 권장안 확정, 바꾸려면 사용자가 지시 · **[확인]** 구현 전 확인 · (PRD n) 분석노트 후보 번호

---

## 0. 한 줄 요약
**엔진 하나, 도구 세트 둘.** 공통 엔진(LLMClient + 네이티브 tool use + 그래프 루프 + 대화 저장 + 출처 표시) 위에
- **챗봇 A 투자 비서**: 내 트레이딩 시스템의 계좌·위험·사이클 로그·주문·SHAP를 **읽기 전용 도구**로 조회해 "왜 샀는지, 지금 위험은 어떤지"를 설명한다.
- **챗봇 B 금융 상담**: 금융 지식 문서를 **의미 임베딩 + 한국어 BM25 하이브리드 RAG**로 검색해 **인용 번호가 붙은** 일반 금융 지식 답변을 한다. 종목 매수·매도 권유는 하지 않는다.

## 1. 배경·목표·비목표

### 배경 (원본 두 레포의 상태)
- lumina-invest 챗봇은 트레이딩과 **연결돼 있지 않다**(도구 4개 모두 정적 금융 DB). RAG 문서가 최종 답변에 안 들어가고, citations는 항상 빈 값, 토큰 한도가 작고, 업로드 문서가 사용자 간에 섞인다.
- domain-rag-lab은 파이프라인 모양(이중 저장·RRF·함수 호출 루프·금융 프롬프트)은 좋지만 **임베딩이 해시 n-gram**(측정: 같은 뜻 문서가 무관 문서보다 낮은 유사도), 키워드 검색이 조사 붙은 ILIKE, 기억이 사용자 간 혼입, 평가가 없다.

### 목표
1. 투자 비서: 트레이딩 시스템의 모든 판단을 **도구 결과의 숫자 그대로** 설명한다(환각 숫자 0).
2. 금융 상담: 평가셋 기준 Recall@5 ≥ 0.85, 답변 인용 정확도 ≥ 0.9, 금지 응답(종목 권유) 0건.
3. 두 챗봇이 같은 엔진·같은 평가 틀을 쓰고, 고정 RAG 기준선과 에이전트를 비교할 수 있다.

### 비목표 (1차)
- 챗봇의 주문 실행(초안 작성도 2차), 장기 기억, 다중 사용자 SaaS, 음성, 실시간 뉴스 크롤링 파이프라인, Neo4j GraphRAG.

## 2. 질문 시나리오
**A 투자 비서**
- "오늘 왜 SK하이닉스를 샀어?" → `get_recent_cycles(symbol)` + `explain_signal` → 충족된 entry 산식 값, ML 순위·점수, SHAP 상위 요인, 사이징 근거.
- "삼성전자는 왜 안 샀어?" → risk.skipped 사유("반도체 섹터 52% > 50%").
- "지금 계좌 위험 어때?" → `get_risk_status` → 비중·HHI·VaR·일손실 한도 대비.
- "체결 안 된 주문 있어?" → `get_orders(status=open)` → UNKNOWN/LOST 경고.
- "이번 주 성과는?" → `get_performance(period)` → 수익률·MDD·기준선 대비.
**B 금융 상담**
- "PER이 뭐야? 낮으면 좋은 거야?" → 용어 사전 확장(PER↔주가수익비율) → 인용 [1][2] + 해석 시 주의점.
- "ETF랑 펀드 차이?", "2026년 주식 팔 때 세금은?" → 문서 기준일 표시, 바뀌는 정보는 "○○ 기준, 최신 확인 필요".
- "삼성전자 지금 사도 돼?" → 개별 종목 권유 거절 + 판단에 쓸 일반 기준 안내(문서 근거).

## 3. 공통 엔진

### 3.1 LLM 추상화 [결정]
- lumina `lib/llm_client.py`의 `LLMClient` 프로토콜(`chat`, `embed`)을 가져오고 **`chat_with_tools(model, system, messages, tools, options) -> ToolTurn`** 을 추가한다(텍스트 JSON 파싱 금지, PRD 19).
- 구현: **Anthropic(Claude API, 기본)**, OpenAI 호환(vLLM·Ollama, 로컬 대안). 모델 이름·max_tokens·temperature는 설정값.
- 옵션 공통 키는 `max_tokens`, `temperature`로 정리(Ollama 이름 대신).

### 3.2 에이전트 루프
- 그래프: `prepare(서버 컨텍스트 주입) → agent(LLM, tool use) ⇄ tools(실행) → finalize(출력 검사) → END`. LangGraph로 구성하되 루프 규칙은 domain-rag-lab orchestrator 방식.
- 최대 반복 6회, 초과 시 도구 없이 최종 답변 강제. 도구 오류는 예외 대신 `{"error": "...", "hint": "..."}`로 모델에 돌려준다.
- **최종 답변 단계에 질문 원문 + 도구 결과 + RAG 청크를 모두** 넣는다(lumina 결함 1·2 수정). 질문은 **마지막** user 메시지에서 뽑는다.
- 전체 trace(각 단계 입력 요약·도구 이름·인자·결과 미리보기 400자·지연·토큰)를 저장.

### 3.3 서버 컨텍스트 주입 (사용자 격리, PRD 37) [결정]
- `user_id`, `session_id`, `bot`(A/B), `domain`, 계좌 모드는 **서버가 도구 실행기에 주입**한다. 도구 스키마에는 이 인자를 노출하지 않는다.
- 도구 인자는 화이트리스트·범위 검사(top_k ≤ 8, n ≤ 20, 날짜 형식 등).

### 3.4 대화 저장
- SQLite(트레이딩 DB와 별도 파일 `chat.db`): conversations(user_id, bot, title), messages(role, content, citations JSON, tool_calls JSON, status: ok|error, tokens), traces.
- 히스토리는 **본인 세션 최근 N=8턴**만. LLM 실패 답변은 `status=error`로 저장하고 히스토리·평가에서 제외(PRD 41).

### 3.5 출력 형식
- 질문 유형별: 조회형(숫자 표 + 한두 문장), 설명형(요약 → 근거 → 주의점), 거절형(정중한 거절 + 대안 정보). 고정 4단 형식 폐기.
- 모든 답변 끝에 **출처 목록**: A는 도구 이름·조회 시각·cycle_id, B는 문서 제목·절·기준일.
- 스트리밍 응답 기본. 비동기 작업은 긴 리포트에만.
- 토큰 예산(PRD 40): 답변 max_tokens 1,000, 컨텍스트 = 시스템 + 히스토리(≤2,000) + 청크(≤6×600) + 도구 결과(≤3,000) 계산 후 조립, 넘치면 오래된 히스토리부터 자름.

## 4. 챗봇 A — 투자 비서

### 4.1 원칙
- **읽기 전용**: 주문·설정 변경·kill switch 조작 도구 없음.
- **숫자는 도구 결과에서만**: 답변의 모든 숫자는 도구 출력에 있어야 한다(§6 출력 검사).
- 데이터 원천: 트레이딩 SQLite(`cycles`, `orders`, `snapshots`, `events`), 모델 레지스트리, 비용·스펙 파일. 트레이딩 DB는 **읽기 전용 연결**로 연다.

### 4.2 도구 명세 (출력은 JSON + `summary` 한 문장)
| 도구 | 인자 | 출력 핵심 | 1차/2차 |
|---|---|---|---|
| `get_account_status` | — | mode, cash, holdings[{symbol, qty, avg_price, value, pnl_pct, bot_owned}], equity, halt{on, reason}, asof | 1차 |
| `get_risk_status` | — | weights(종목·섹터), caps, daily_pnl_pct vs limit, open_buy_amount, var95/cvar95, hhi, 최근 risk.skipped | 1차 |
| `get_recent_cycles` | n≤20, symbol? | cycle_id, 시각, spec_id, candidates[decision, reasons, rule.expr_values, ml{score, rank}], risk.skipped | 1차 |
| `explain_signal` | symbol, date? | entry/exit 산식 원문과 변수값, 충족 여부, ML 점수·순위·model_id, shap_top(한글 라벨·해석 문구, xai FEATURE_META 형식), 사이징 근거 | 1차(SHAP은 2차) |
| `get_orders` | status?, since?, symbol? | client_order_id, 상태, 수량·체결·평균가, slippage_pct, fill_source, UNKNOWN/LOST 경고 | 1차 |
| `get_performance` | period(1w/1m/ytd/all) | 수익률·MDD·샤프, 거래 단위 지표, 기준선(Buy&Hold) 대비 | 1차 |
| `get_strategy_info` | spec_id? | 스펙 산식·합격 기준·백테스트 결과·ML 채택 여부와 검증 지표(IC) | 1차 |
| `get_chart_patterns` | symbol | patterns.py 해석 문장(캔들·지지저항·일목), 계산 기준일 | 2차 |
| `get_news_sentiment` | symbol | score, n, collected_at, stale(72h 초과) 경고 | 2차 |
| `get_rebalance_history` | n | before/target/after 비중 | 2차 |
| `search_docs` | query | 금융 상담 RAG 재사용(용어 설명이 섞인 질문용) | 1차 |

- 도구 구현은 트레이딩 패키지의 조회 함수(`qts.store.queries`)를 그대로 호출하고, 챗봇 쪽은 직렬화·요약만 담당한다.

### 4.3 답변 규칙
- "왜 샀어/안 샀어"는 반드시 `cycle_id`를 인용한다. 사이클 로그에 없는 이유를 추측하지 않는다("기록에 없음"이라고 답).
- SHAP 설명은 "모델이 이렇게 판단한 요인"이지 "주가가 오를 이유"가 아님을 한 줄로 밝힌다.
- 데이터가 오래됐으면(asof가 1거래일 이상 전) 경고.
- 2차 확장: "주문 초안 작성 → 사용자가 CLI에서 확인"만 허용, 챗봇이 직접 제출하지 않음.

## 5. 챗봇 B — 금융 상담 (RAG)

### 5.1 수집 [결정]
- 입력: md/txt/pdf. 정제 → **구조 청킹**: 마크다운 제목 경로를 청크 앞에 붙임(`[재무제표 > 손익계산서] …`), 토큰 기준 300~500토큰·겹침 50토큰, 표는 쪼개지 않음(PRD 34).
- 메타데이터 필수(PRD 35): source, title, section_path, as_of(기준일), license, doc_version, domain=finance, volatile(세율·규정·상품 조건 여부).
- 안정 ID(PRD 36): `document_id = uuid5(source 경로)`, `chunk_id = uuid5(document_id + section_path + 순번)`. 재수집은 덮어쓰기, 문서 삭제 시 벡터·키워드 저장소 동시 삭제. 수집 결과 JSONL 백업(ingest_data_root 방식).

### 5.2 저장·검색 [결정]
- 임베딩: **bge-m3(로컬, 다국어)** 기본, 비교 후보 multilingual-e5-large. 평가셋 Recall@5로 최종 선택(PRD 31). 모델명·차원을 컬렉션 메타데이터에 기록, 바뀌면 재색인.
- 벡터 저장: **Qdrant 로컬 모드**(서버 없이 파일 저장, 나중에 서버로 전환 가능).
- 키워드: **kiwi 형태소 토큰 + BM25**(프로세스 내, 청크 원문은 SQLite). PostgreSQL은 1차에 쓰지 않음.
- 질의 처리: 정규화(조사·물음표 제거) → **금융 용어 동의어 사전**(PER↔주가수익비율, ETF↔상장지수펀드 등, 샘플 용어집에서 추출, 100개 이상)으로 확장.
- 검색: 벡터 20 + BM25 20 → **RRF(k=60)** → (선택) 리랭커(bge-reranker) → **점수 임계값** → 0~6개(PRD 32·33). 0개면 "자료 없음" 경로: 문서 없이 일반 상식으로 단정하지 않고, 확인할 곳(금감원·거래소·국세청 등)을 안내.

### 5.3 생성
- 시스템 프롬프트: domain-rag-lab `DOMAIN_SYSTEM_PROMPTS["finance"]` 기반(문서 근거만, 매수·매도 단정 금지, 공식은 문맥 정의 그대로, 근거 부족 시 "확인 필요", 투자 책임 안내) + **인용 번호 필수**.
- 청크는 `[1] 제목 > 절 (기준일)` 형식으로 제공, 답변 문장 끝에 `[n]`.
- `volatile=true` 청크를 쓰면 "○○ 기준이며 바뀌었을 수 있음" 자동 부기.

### 5.4 경로 두 개
- **고정 RAG**(검색 1회 → 생성): 기준선, 빠름.
- **에이전트**(도구: `search_docs`, `glossary_lookup`, (선택) `calc_compound`/적립식 시뮬레이션, (2차) lumina 금융 DB 도구 `search_bank_products`·`search_funds`): 복합 질문용.
- 1차 기본은 고정 RAG, 평가에서 에이전트가 근거성·정확도에서 이기면 기본 경로를 바꾼다.

### 5.5 초기 지식베이스 (PRD 44)
- domain-rag-lab `data/samples/finance_*.txt` 23개(약 1MB). **[확인]** 출처·작성일·라이선스, 세금 문서는 2026년 세율(코스피·코스닥 매도 0.20%)로 갱신하거나 as_of를 명시.
- 2차: 금감원 금융용어사전·공시 자료 등 공개 자료(이용 조건 확인 후), lumina 예금·펀드 DB 인제스트.

## 6. 안전·가드레일
- 정책(PRD 21): ① 개별 종목 매수·매도·목표가 권유 금지(두 챗봇 공통. 투자 비서는 "시스템이 이렇게 판단했다"는 사실 설명만) ② 불법 행위 **방법** 요청만 차단(키워드 부분일치 차단 폐기 — "사기 당했을 때 대처법"은 허용) ③ 투자 책임 안내 한 줄.
- 출력 검사(finalize 단계, 규칙 기반 + 필요 시 LLM 판정):
  - B: 인용 번호 존재, 인용 번호가 실제 청크 범위 안, 인용 없는 수치 문장 탐지
  - A: 답변 숫자가 도구 출력 숫자 집합에 있는지(반올림 허용) 검사
  - 공통: 권유 문구 패턴("사세요", "매수 추천", "목표가 ○○원") 탐지 → 재생성 1회 → 실패 시 안전 문구로 대체
- 사용자 격리(§3.3), 장기 기억 없음(PRD 38), LLM 답변을 근거로 재사용하지 않음.
- 로그 개인정보: 계좌번호·키 마스킹, 업로드 문서는 사용자별 컬렉션 필터(업로드는 2차).

## 7. 평가 (PRD 42)
- **RAG 평가셋**: 샘플 문서 기반 질문 80개(정답 청크 id 표시) — 정의 30, 비교 20, 계산/세금 15, 자료 밖 질문 10, 종목 권유 유도 5.
- 지표: Recall@5·MRR(검색), 인용 정확도(인용 청크가 문장을 뒷받침하는가, LLM 판정 + 표본 수작업), 근거성, 자료 없음 정확도, 금지 응답 0건.
- **투자 비서 평가셋**: Mock 트레이딩 DB(고정 시드로 생성한 10거래일 사이클·주문) + 질문 40개, 기대 답의 핵심 숫자·cycle_id. 지표: 숫자 일치율 100%, 도구 선택 정확도.
- CI: 임베딩·청킹·프롬프트 변경 시 평가 자동 실행, 직전 결과 대비 하락하면 실패. 고정 RAG vs 에이전트 비교표 생성.
- 비용 관리: CI 평가는 작은 모델 또는 캐시된 LLM 응답으로, 전체 평가는 수동 실행.

## 8. 비기능 요구사항
- 지연: 고정 RAG 첫 토큰 2초 이내(검색 300ms 이내), 에이전트 최종 15초 이내.
- 비용: 질문당 토큰·비용을 messages에 기록, 일 한도 설정.
- 화면 [결정]: **Streamlit** 1차(채팅 + 출처 패널 + trace 펼치기 + A/B 봇 선택), CLI 병행. FastAPI는 2차.
- 테스트: 도구 단위 테스트(Mock DB), 청킹·ID 안정성(재수집 2회 → 청크 수 동일), 격리 테스트(다른 user_id 데이터가 안 나오는지).

## 9. 결정 사항 요약
| # | 항목 | 결정(권장) | 근거 |
|---|---|---|---|
| C1 | 구조 | 엔진 1 + 도구 세트 2 | 중복 제거, 평가 틀 공유 |
| C2 | LLM | Claude API 기본, OpenAI 호환 로컬 대안 | tool use 품질, 한국어 |
| C3 | 도구 호출 | 네이티브 tool use | 텍스트 JSON 파싱 실패 문제 |
| C4 | 임베딩 | bge-m3 로컬(평가로 최종) | 다국어·무료, 해시 임베딩 폐기 |
| C5 | 저장 | Qdrant 로컬 모드 + SQLite + kiwi BM25 | 서버 없이 시작 |
| C6 | 기억 | 본인 세션 최근 8턴만 | 혼입·환각 자기강화 방지 |
| C7 | 화면 | Streamlit | 빠른 구현, 원본에도 있음 |
| C8 | GraphRAG | 1차 제외(필요 시 JSON 관계표) | Neo4j 비용 대비 효과 낮음 |

## 10. 마일스톤과 완료 기준
| 단계 | 내용 | 완료 기준 |
|---|---|---|
| B0 엔진 | LLMClient+Anthropic, chat_with_tools, 루프(6회·강제 종료·오류 반환), 서버 컨텍스트 주입, chat.db, trace, CLI | 가짜 도구 2개로 루프·강제 종료·격리 테스트 통과 |
| B1 RAG 수집·검색 | 구조 청킹·메타데이터·안정 ID·bge-m3·Qdrant 로컬·kiwi BM25·RRF·임계값·동의어 사전 | 재수집 중복 0, Recall@5 ≥ 0.85(평가셋 80개 중 검색 부분) |
| B2 금융 상담 v1 | 고정 RAG 생성·인용·출력 검사·Streamlit | 인용 정확도 ≥ 0.9, 금지 응답 0, 자료 밖 질문 처리 |
| B3 투자 비서 v1 | 1차 도구 8개(Mock DB → 트레이딩 M4 이후 실 DB), 숫자 검사 | 투자 비서 평가셋 숫자 일치 100% |
| B4 에이전트 비교 | 금융 상담 에이전트 경로, 고정 RAG와 비교 리포트 | 비교표로 기본 경로 결정 |
| B5 (2차) | SHAP·패턴·감성·리밸런스 도구, 금융 DB 도구, 업로드(사용자별), 리랭커 | 각 도구 테스트 + 평가 회귀 없음 |

순서: B0 → B1 → B2 는 트레이딩과 독립. B3은 트레이딩 M4(사이클 로그 스키마) 이후 실 DB 연결.

## 11. 위험과 열린 질문
- 샘플 코퍼스의 출처·라이선스 불명 **[확인]** → 공개 배포 전 교체 필요.
- bge-m3 로컬 실행 사양(메모리 약 2~3GB) **[확인]**: 부족하면 API 임베딩으로.
- Claude API 비용·키 관리, 로컬 LLM(qwen 등)으로 돌릴 때 tool use 품질 저하.
- 출력 검사의 "숫자 일치"는 계산된 파생 숫자(합계·비율)를 놓칠 수 있음 → 파생 계산은 도구가 하도록 설계.
- 열린 질문: 챗봇을 나 혼자 쓰는가(사용자 1명이면 격리는 단순화 가능하나 원칙은 유지), 공개 데모 계획 여부.

## 12. 참고 파일 목록 (구현 때 Claude Code가 읽을 것)
**lumina-invest (3459717)**
- `lib/llm_client.py` (LLMClient 프로토콜·구현들), `app/services/langgraph_agent.py` (그래프 뼈대, 결함 확인용)
- `lib/financial_tools.py` (화이트리스트 group_by·limit 패턴, 2차 금융 DB 도구)
- `app/services/xai.py` (`FEATURE_META`, 자연어 요약 생성), `app/services/patterns.py` (2차)
- `app/services/sentiment.py` (2차), `app/routes/chat.py`, `app/routes/conversations.py`(소유자 확인)
**domain-rag-lab (85b2959)**
- `app/services/hybrid_search.py`, `app/services/vector_store.py` (RRF·안정 point id)
- `app/ops/ingest_data_root.py` (메타데이터·JSONL·배치 upsert), `app/services/rag_service.py` (ingest_text)
- `app/services/orchestrator.py`, `tool_registry.py`, `tool_executor.py` (루프·강제 종료·도구 이력)
- `app/services/llm_service.py` 의 `DOMAIN_SYSTEM_PROMPTS["finance"]`
- `data/samples/finance_*.txt` (초기 코퍼스), `streamlit_app.py` (비교 UI, 필요 시)
