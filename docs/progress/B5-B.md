# B5-B — 금융 DB 도구 보고 (2026-12-08, 브랜치 `b5-extend`)

**결론: 예금·적금을 질문할 때마다 금융감독원 API 로 조회하고 저장하지 않게 바꿨다(사용자 결정). 인증키가 없어 실제 API 는 아직 불러 보지 못했다.**

## 1. 완료 기준 항목별 결과

| 완료 기준 | 결과 | 근거 |
|---|---|---|
| 수집 재실행 중복 0 | 해당 없음(예·적금) / 통과(펀드) | 예·적금은 저장하지 않는다. 펀드는 `test_collect_twice_has_no_duplicates` |
| 질문 10개 숫자 일치 100% | **미측정(LLM 키 없음)** | `qchat eval products`. 정답이 도구 결과에 있는 것은 확인 |
| "기준일" 표시 | 통과 | 조회한 날을 코드가 답변 끝에 붙인다: `test_answer_gets_asof_and_source_by_code` |

## 2. 만든·바꾼 파일
- `qchat/products/`: 예·적금은 `fetch_products`(메모리 DB 에만 담고 버림), 펀드는 CSV → `data/products.db`
- `qchat/tools/finance/products.py`, `qchat/engine/nostore.py`(기록에서 빼기), `service`·`route`·`app`·`ui/app` 수정
- 명령: `qchat rates deposit|saving`(LLM 없이 금리만 조회), `qchat collect funds --file`. `qchat collect bank` 는 없앴다.

## 3. PRD 와 달라진 점
1. **예·적금을 수집·저장하지 않고 실시간으로 조회한다(사용자 결정).** [오픈API 이용약관](https://finlife.fss.or.kr/finlife/api/finlifeApiKey/list.do?menuNo=700034) 제9조 3항은 "실시간으로 제공되는 정보를 이용자의 서비스와 연동할 수 있을 뿐이며, 정보를 복제 또는 저장하거나 전송할 수 없습니다"라고 정한다.
2. **금리 답변은 대화 기록에도 남기지 않는다.** 화면에는 보이지만 `data/chat.db` 에는 안내문만 저장한다. 그래서 화면을 새로 열면 그 답변은 사라지고, "그중 두 번째는?" 같은 이어 묻기는 다시 조회해야 한다. `test_rates_never_reach_disk` 가 파일에 금리·상품 이름이 남지 않는 것을 확인한다.
3. **`finance.mode=fixed` 여도 상품 금리 질문은 에이전트 경로로 보낸다.** 도구가 그 경로에만 있다. 인증키나 펀드 자료가 있을 때만 그렇게 한다.
4. **펀드는 CSV 로 받는다.** 예·적금 API 에 펀드가 없다. 열: `code,name,company,type,risk_grade,return_1y,fee,asof`.

## 4. 발견한 원본 코드 결함
- **lumina `financial_tools.py`**: `max_risk_grade` 를 `risk_grade <= 값` 으로 거른다. 위험등급은 1이 가장 위험하므로, 안전한 것을 찾으면 위험한 펀드가 나온다 → 반대로 고쳤다.

## 5. 다음 단계로 넘기는 할 일·위험
- **사용자:** 인증키를 받아 `.env` 의 `FINLIFE_API_KEY` 에 넣고 `qchat rates deposit` 으로 확인한다. 개인은 하루 10,000건, 12개월 쓰지 않으면 키가 삭제된다.
- **약관의 "전송" 금지:** 답변을 만들려면 조회한 금리를 LLM 제공자(Anthropic)에 보내야 한다. 약관이 막는 "전송"에 드는지 확실하지 않으니 금융감독원에 확인하는 것이 안전하다. `qchat rates` 는 LLM 을 쓰지 않는다.
- 적금 응답과 오류 코드는 예시 문서로만 맞췄다. 모양이 다르면 지어내지 않고 "조회하지 못했다"고 답한다.

## 6. LLM 토큰·비용
실제 호출 없음(0원).
