# B5-C — 사용자 업로드 문서 보고 (2026-12-08, 브랜치 `b5-extend`)

**결론: 완료 기준을 모두 통과.** 테스트는 가짜 임베딩으로 했다.

## 1. 완료 기준 항목별 결과

| 완료 기준 | 결과 | 근거 (`tests/test_qchat_upload.py`) |
|---|---|---|
| A 의 문서가 B 의 검색에 나오지 않음 | 통과 | 검색 3방식·도구·LLM 에 보낸 글·백업 파일까지 확인: `test_other_user_never_sees_upload`, `test_tools_and_final_documents_are_isolated`, `test_chat_uses_upload_only_for_owner` |
| 삭제하면 세 저장소에서 제거 | 통과 | `test_delete_removes_from_three_stores` (남은 지우지 못하는 것도 확인) |

## 2. 만든·바꾼 파일
- `qchat/rag/upload.py`, `qchat/rag/{store,ingest}.py`, `qchat/ui/app.py`(금융 상담 왼쪽의 "내 문서"), 명령 `qchat docs add|list|delete`, `config/rag.json` 의 `upload` 한도(10MB·200쪽·20만 자·50개), 의존성 `pypdf`
- `qchat ingest --rebuild` 나 임베딩 교체 때 사용자 문서의 벡터가 사라지는 문제를 함께 막았다.

## 3. PRD 와 달라진 점
- 없음. 컬렉션을 나누지 않고 `user_id` 필터를 썼다(프롬프트가 허용한 두 방식 중 하나).

## 4. 발견한 원본 코드 결함
- **lumina `documents.py`**: 삭제할 때 파일 이름으로 만든 `source_key` 의 벡터를 지운다. 같은 파일을 두 번 올리고 하나를 지우면, 목록에 남은 쪽도 검색되지 않는다.

## 5. 다음 단계로 넘기는 할 일·위험
- 스캔한 그림 PDF 는 읽지 못한다. 이 컴퓨터에서는 청크 100개 임베딩에 몇 분이 걸린다.
- 올린 글은 이 컴퓨터에 저장되지만, 답변에 쓰인 부분은 LLM 제공자에게 전달된다(화면에 안내함).
- `data/qdrant` 는 한 프로세스만 연다. 화면을 켜 둔 채 `qchat docs` 를 쓰면 안내 오류가 난다.

## 6. LLM 토큰·비용
실제 호출 없음(0원).
