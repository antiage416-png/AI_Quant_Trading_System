# B5-B — 금융 DB 도구 보고 (2026-12-08, 브랜치 `b5-extend`)

**결론: 코드와 테스트는 통과했지만 실제 자료는 모으지 않았다. 금융감독원 API 약관이 저장을 금지해 사용자의 결정이 필요하다.**

## 1. 완료 기준 항목별 결과

| 완료 기준 | 결과 | 근거 |
|---|---|---|
| 수집 재실행 중복 0 | 통과(가짜 자료) | `tests/test_qchat_products.py::test_collect_twice_has_no_duplicates` |
| 질문 10개 숫자 일치 100% | **미측정(키 없음)** | `qchat eval products`. 정답이 도구 결과에 있는 것은 확인 |
| "기준일" 표시 | 통과 | 코드가 답변 끝에 붙인다: `test_answer_gets_asof_and_source_by_code` |

## 2. 만든·바꾼 파일
- `qchat/products/`(수집·저장), `qchat/tools/finance/products.py`, `config/products.json`, `qchat/eval/products.py`·`products_fixture.json`, 명령 `qchat collect bank|funds`

## 3. PRD 와 달라진 점 — 결정 필요
1. **예금·적금 수집이 잠겨 있다.** [금융상품통합비교공시 오픈API 이용약관](https://finlife.fss.or.kr/finlife/api/finlifeApiKey/list.do?menuNo=700034) 제9조 3항은 받은 정보의 복제·저장·전송을 금지한다. 이 단계의 "수집해서 저장"과 부딪히므로 `config/products.json` 의 `storage_confirmed` 가 `true` 여야 수집한다. 대안은 저장하지 않고 질문할 때마다 API 를 부르는 것이다.
2. **펀드는 CSV 로 받는다.** 예·적금 API 에는 펀드가 없고, 연금저축 API 는 통합연금포털로 옮겨져 확인하지 못했다. 열: `code,name,company,type,risk_grade,return_1y,fee,asof`.

## 4. 발견한 원본 코드 결함
- **lumina `financial_tools.py`**: `max_risk_grade` 를 `risk_grade <= 값` 으로 거른다. 위험등급은 1이 가장 위험하므로, 안전한 것을 찾으면 위험한 펀드가 나온다 → 반대로 고쳤다.

## 5. 다음 단계로 넘기는 할 일·위험
- 사용자: 저장 가능 여부를 금융감독원에 묻거나 실시간 조회로 바꿀지 정한다. 인증키(`FINLIFE_API_KEY`)도 필요하다.
- 응답 모양은 공식 문서의 예금 예시로 맞췄다. `result` 묶음과 오류 코드, 적금 JSON 은 원문을 끝까지 확인하지 못해 첫 실행 때 점검해야 한다.
- 이 도구는 에이전트 경로에만 있다. 기본값 `fixed` 에서는 쓰이지 않는다.

## 6. LLM 토큰·비용
실제 호출 없음(0원).
