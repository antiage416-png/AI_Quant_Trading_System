"""구조 청킹 (PRD §5.1): 제목 경로 유지, 토큰 상한, 표는 행을 자르지 않는다.

domain-rag-lab 의 글자 500 자르기는 표·문장을 중간에서 잘라 따르지 않는다.
상한 이하의 표는 쪼개지 않는다. 상한을 넘는 표만 행 경계에서 나누고 조각마다 머리글을 반복한다(사용자 결정, B1).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

CountFn = Callable[[str], int]

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_TABLE_RULE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
_PLAIN_HEADING = re.compile(r"^(제\s*\d+\s*[장절]|\d+(\.\d+)*[.)]|[가-하]\.|[■□◆●▶]|\[[^\]]+\]$)\s*\S{0,40}")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\((?:[^()]|\([^()]*\))*\)")
_TAG = re.compile(r"</?(?:br|b|i|sub|sup|div|span|img|p|details|summary|center|font|a)\b[^>]*>", re.I)
_ICON = re.compile("[\U0001f000-\U0001faff☀-➿️⃣⚿]")
_NOISE = re.compile(r"한자 병기 및 어원 사전\W*[:：(]|^>?\s*$|^\s*(-{3,}|\*{3,}|_{3,})\s*$")
_SKIP_SECTION = re.compile(r"^목차$")
_SENTENCE = re.compile(r"(?<=[.!?。])\s+|\n")


@dataclass
class Chunk:
    section_path: str
    seq: int  # 같은 section_path 안의 순번 (chunk_id 재료)
    body: str
    text: str  # "[제목 > 절]\n" + body — 임베딩·BM25 가 보는 글
    n_tokens: int
    has_table: bool = False


@dataclass
class _Block:
    kind: str  # text | table | code
    text: str


@dataclass
class _Section:
    path: list[str]
    blocks: list[_Block] = field(default_factory=list)


def clean_inline(line: str) -> str:
    line = _LINK.sub(r"\1", _IMAGE.sub("", line))
    return _TAG.sub(" ", line).replace("**", "").replace("__", "").rstrip()


def clean_heading(text: str) -> str:
    return re.sub(r"\s+", " ", _ICON.sub("", clean_inline(text)).replace("`", "")).strip(" :-—")


def parse_sections(text: str, title: str) -> list[_Section]:
    lines = text.replace("\r\n", "\n").split("\n")
    has_markdown = any(_HEADING.match(x) for x in lines)
    stack: list[tuple[int, str]] = []
    cur = _Section([])
    out = [cur]
    buf: list[str] = []
    kind = "text"

    def flush() -> None:
        body = "\n".join(buf).strip("\n")
        if body.strip():
            cur.blocks.append(_Block(kind, body))
        buf.clear()

    def open_section(level: int, name: str) -> None:
        nonlocal cur
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, name))
        cur = _Section([n for _, n in stack if n and n != title])
        out.append(cur)

    # 닫히지 않은 코드 울타리는 문서 끝까지 삼키지 않게 본문으로 본다
    fences = [i for i, x in enumerate(lines) if _FENCE.match(x)]
    unclosed = fences[-1] if len(fences) % 2 else -1
    in_code = False
    for i, raw in enumerate(lines):
        if _FENCE.match(raw) and i != unclosed:
            if in_code:
                flush()
                in_code, kind = False, "text"
            else:
                flush()
                in_code, kind = True, "code"
            continue
        if in_code:
            buf.append(raw.rstrip())
            continue
        m = _HEADING.match(raw)
        if m or (
            not has_markdown
            and len(raw.strip()) <= 50
            and _PLAIN_HEADING.match(raw.strip())
            and not raw.rstrip().endswith(("다.", "요.", ","))
        ):
            flush()
            kind = "text"
            level, name = (len(m.group(1)), m.group(2)) if m else (2, raw.strip())
            open_section(level, clean_heading(name))
            continue
        if raw.lstrip().startswith("|"):
            if kind != "table":
                flush()
                kind = "table"
            buf.append(clean_inline(raw).strip())
            continue
        if kind == "table":
            flush()
            kind = "text"
        if _NOISE.search(raw):
            flush()
            continue
        buf.append(clean_inline(re.sub(r"^\s*>\s?", "", raw)))
    flush()
    return [s for s in out if s.blocks and not (s.path and _SKIP_SECTION.match(s.path[-1]))]


def split_table(table: str, limit: int, count: CountFn) -> list[str]:
    """상한을 넘는 표를 행 경계에서 나눈다. 머리글(과 구분선)은 조각마다 반복한다."""
    rows = table.split("\n")
    head = rows[:2] if len(rows) > 1 and _TABLE_RULE.match(rows[1]) else rows[:1]
    parts, cur = [], list(head)
    for row in rows[len(head) :]:
        if len(cur) > len(head) and count("\n".join([*cur, row])) > limit:
            parts.append("\n".join(cur))
            cur = list(head)
        cur.append(row)
    return [*parts, "\n".join(cur)]


def _split_words(text: str, limit: int, count: CountFn) -> list[str]:
    out, cur = [], ""
    for w in text.split(" "):
        while count(w) > limit:  # 공백 없는 긴 글(URL 등)
            n = max(1, len(w) * limit // (count(w) + 1))
            if cur:
                out.append(cur)
                cur = ""
            out.append(w[:n])
            w = w[n:]
        cand = f"{cur} {w}" if cur else w
        if cur and count(cand) > limit:
            out.append(cur)
            cand = w
        cur = cand
    return [*out, cur] if cur else out


def split_text(text: str, limit: int, count: CountFn, *, code: bool = False) -> list[str]:
    """줄 → 문장 → 낱말 순서로 나눈다."""
    pieces: list[str] = []
    for p in text.split("\n") if code else _SENTENCE.split(text):
        if p.strip():
            pieces += [p] if count(p) <= limit else _split_words(p, limit, count)
    out, cur = [], ""
    for p in pieces:
        cand = f"{cur}\n{p}" if cur else p
        if cur and count(cand) > limit:
            out.append(cur)
            cand = p
        cur = cand
    return [*out, cur] if cur else out


def _tail(text: str, limit: int, count: CountFn) -> str:
    """겹침용: 끝에서부터 문장 단위로 limit 토큰까지."""
    keep: list[str] = []
    for s in reversed([x for x in _SENTENCE.split(text) if x.strip()]):
        if count("\n".join([s, *keep])) > limit:
            break
        keep.insert(0, s)
    return "\n".join(keep)


def _common(a: list[str], b: list[str]) -> list[str]:
    out = []
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        out.append(x)
    return out


def chunk_document(
    text: str, title: str, count: CountFn, *, min_tokens: int = 300, max_tokens: int = 500, overlap_tokens: int = 50
) -> list[Chunk]:
    def prefix(path: list[str]) -> str:
        return "[" + " > ".join([title, *path]) + "]\n"

    raw: list[tuple[list[str], str, bool]] = []  # (경로, 본문, 표 포함)
    for sec in parse_sections(text, title):
        limit = max_tokens - count(prefix(sec.path)) - 4  # 4: 합칠 때 생기는 토큰 경계 오차
        cur, table = "", False
        last_text = ""
        units: list[tuple[str, str]] = []
        for b in sec.blocks:
            if count(b.text) <= limit:
                units.append((b.kind, b.text))
            elif b.kind == "table":
                units += [("table", t) for t in split_table(b.text, limit, count)]
            else:
                units += [(b.kind, t) for t in split_text(b.text, limit - overlap_tokens, count, code=b.kind == "code")]
        for kind, unit in units:
            cand = f"{cur}\n\n{unit}" if cur else unit
            if cur and count(cand) > limit:
                raw.append((sec.path, cur, table))
                over = _tail(last_text, overlap_tokens, count) if last_text else ""
                cur = f"{over}\n\n{unit}" if over and count(f"{over}\n\n{unit}") <= limit else unit
                table = False
            else:
                cur = cand
            table = table or kind == "table"
            last_text = unit if kind == "text" else ""  # 표·코드는 겹치지 않는다
        if cur:
            raw.append((sec.path, cur, table))

    # 작은 절은 같은 상위 절의 이웃과 합친다. 합친 절의 제목은 본문에 남긴다.
    merged: list[dict] = []
    for path, body, table in raw:
        size = count(body)
        if merged:
            m = merged[-1]
            base = _common(m["path"], path)
            if (base or not m["path"]) and (m["size"] < min_tokens or size < min_tokens // 3):
                items = [*m["items"], (path, body)]
                new = _render(items, base)
                if count(prefix(base) + new) <= max_tokens:
                    m.update(path=base, items=items, size=count(new), table=m["table"] or table)
                    continue
        merged.append({"path": path, "items": [(path, body)], "size": size, "table": table})

    seen: dict[str, int] = {}
    out = []
    for m in merged:
        name = " > ".join(m["path"])
        seq = seen.get(name, 0)
        seen[name] = seq + 1
        body = _render(m["items"], m["path"])
        full = prefix(m["path"]) + body
        out.append(Chunk(name, seq, body, full, count(full), m["table"]))
    return out


def _render(items: list[tuple[list[str], str]], base: list[str]) -> str:
    parts, last = [], None
    for path, body in items:
        rest = path[len(base) :]
        if rest and path != last:
            parts.append("## " + " > ".join(rest))
        last = path
        parts.append(body)
    return "\n\n".join(parts)
