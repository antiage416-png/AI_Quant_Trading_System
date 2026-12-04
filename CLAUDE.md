# 언어 규칙 (최우선)
- 모든 답변과 보고서(docs/progress/*.md 포함)는 한국어로 작성한다. 코드 주석은 한국어 또는 영어 모두 허용.

# 트레이딩 공통 지침 (새 레포의 `CLAUDE.md`로 복사해서 사용)

> 사용법: M0을 시작할 때 이 파일 내용을 새 레포 루트의 `CLAUDE.md`로 저장하고, `PRD-트레이딩.md`를 `docs/PRD-트레이딩.md`로 넣는다. 이후 단계 프롬프트(M0~M7)는 이 지침을 전제로 한다.

## 프로젝트
- 이름: `qts` (나만의 퀀트 트레이딩 시스템). 설계 기준 문서: `docs/PRD-트레이딩.md` — 요구사항 번호(F-D1, F-O3 …)와 결정(D1~D9)을 따른다. PRD와 다르게 구현해야 하면 **먼저 멈추고 이유를 보고**한다.
- 단일 프로세스, Python 3.11+, SQLite. 서버 인프라(PostgreSQL·Redis·Celery·AWS) 쓰지 않음.

## 참고 레포 (읽기 전용, `refs/`에 받고 .gitignore)
```bash
mkdir -p refs && cd refs
git clone https://github.com/edumgt/lumina-invest.git && git -C lumina-invest checkout 3459717
git clone https://github.com/edumgt/investment-analysis.git && git -C investment-analysis checkout 12f423d
git clone https://github.com/antiage416-png/ai-quant-learning.git && git -C ai-quant-learning checkout 56c6707
```
- `refs/` 아래 파일은 **수정하지 않는다**. 가져올 코드는 `qts/`로 복사한 뒤 고치고, 파일 맨 위 주석에 출처(레포·경로·커밋)를 남긴다.
- 파일을 통째로 읽기 전에 `wc -c`로 크기를 보고, 큰 파일은 `grep -n "def \|class "`로 목차부터 본다. 각 단계 프롬프트에 적힌 파일만 읽는다.

## 개발 규칙
- 도구: `pytest`, `ruff`(format + lint). 단계마다 `pytest -q`와 `ruff check .`가 통과해야 완료.
- **테스트는 네트워크 없이** 돈다. Yahoo·KIS 호출은 모의 객체나 `tests/fixtures/`의 고정 데이터로 대신한다.
- 금액 계산(백테스트 회계·비용)은 `Decimal`. 지표·ML은 float 허용.
- 새 지표·DSL 함수·피처를 추가하면 **접두사 불변 테스트**(PRD F-V1)에 등록한다(M1 이후).
- 설정 값을 코드에 박지 않는다: `config/*.json` 또는 `.env`. 경로는 레포 루트 기준 상대경로(절대경로 하드코딩 금지).
- 커밋은 의미 단위로 작게. 단계마다 브랜치 `m0-foundation`, `m1-backtest` … 를 쓴다.

## 안전 규칙 (반드시 지킴)
- **실전 계좌(KIS real) 주문을 절대 실행하지 않는다.** 실행해도 되는 것은 Mock, 내부 paper, KIS 모의투자뿐이며, KIS 모의투자 호출도 사용자가 그 단계 프롬프트에서 허락한 경우에만.
- `.env`, 키, 계좌번호, 토큰 캐시 파일은 커밋하지 않는다. 로그·예외 메시지에 키·계좌번호를 출력하지 않는다(마스킹).
- kill switch·위험 한도 로직을 "테스트 편의"로 끄지 않는다. 테스트에서는 설정으로 값을 바꾼다.

## 단계 종료 보고 형식
단계를 끝내면 아래를 `docs/progress/M{n}.md`로 저장하고 대화에도 요약한다.
1. 완료 기준 항목별 통과 여부(실행한 명령과 결과 숫자)
2. 만든·바꾼 파일 목록(모듈 단위)
3. PRD와 달라진 점과 이유
4. 발견한 원본 코드 결함(분석노트에 없던 것)
5. 다음 단계로 넘기는 할 일·위험
