# B5-A — 투자 비서 도구 추가 보고 (2026-12-08, 브랜치 `b5-extend`)

**결론: 도구 테스트 통과. 숫자 일치율은 미측정(키 없음), 뉴스 감성은 선행 단계(M7-C)가 없어 항상 "기록 없음"이다.**

## 1. 완료 기준 항목별 결과

| 완료 기준 | 결과 | 근거 |
|---|---|---|
| 도구 테스트 | 통과 | `tests/test_qchat_advisor2.py` |
| 평가 15문항 추가 후 숫자 일치율 100% | **문항만 추가(40→55), 일치율 미측정** | 기대 숫자가 도구 결과에 있는 것은 확인 |
| SHAP 설명에 "모델 판단 요인" | 통과 | 도구 결과에 들어 있고, 답변이 빠뜨리면 다시 쓰게 한다: `test_shap_answer_must_say_model_factor` |

## 2. 만든·바꾼 파일
- `qchat/tools/advisor/patterns.py`(차트 모양), `tools.py`·`registry.py`·`data.py`, `qchat/prompts/advisor.md`, `qchat/engine/numbers.py`
- 평가: `qchat/eval/{mock_trading_db,advisor_questions}.py`, `advisor.jsonl`

## 3. PRD 와 달라진 점
- 차트 도구에서 원본의 종합 점수(`pattern_score`·`bias`), 일목균형표, 매물대는 뺐다. 점수는 "사라·팔라"로 읽히고, 설명문에 "강한 매수 전환" 같은 표현이 있어서다.
- 차트 시세는 qts 시세 캐시나 Yahoo 에서 온다. KIS 는 부르지 않는다.
- 뉴스 감성은 `queries.news_sentiment(db, symbol)` 이 생기면 바로 연결된다. 돌려줄 모양은 도구 코드에 적어 두었다.

## 4. 발견한 원본 코드 결함
- **lumina `patterns.py`**: 갭의 이름(돌파 갭·메워진 갭)이 뒤에 온 봉에 따라 바뀐다. 같은 갭이 며칠 뒤 다른 이름이 되므로, 이름은 고정하고 메움 여부만 "사후 판정"으로 따로 표시했다.

## 5. 다음 단계로 넘기는 할 일·위험
- 트레이딩 M7-C 를 하면 `news_sentiment` 조회 함수를 위 모양으로 만든다.
- 실제 DB 에는 SHAP·리밸런싱 기록이 아직 없다.

## 6. LLM 토큰·비용
실제 호출 없음(0원).
