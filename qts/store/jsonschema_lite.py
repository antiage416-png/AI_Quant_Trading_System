"""의존성 없는 JSON Schema(2020-12) 부분 검증기 — 사이클 로그 스키마(docs/schema/cycle_log.schema.json) 검증용.

지원 키워드: type(문자열·목록), properties, required, additionalProperties(bool·스키마), items, enum, const, minimum,
maximum, pattern, minLength, maxLength, minItems, maxItems, 그리고 주석용 $schema·$id·title·description·$comment.
모르는 키워드가 스키마에 있으면 SchemaError — 검증을 조용히 건너뛰지 않는다(스키마를 고칠 때 이 목록도 같이 늘린다).
`jsonschema` 패키지가 설치돼 있으면 테스트가 두 검증기 결과를 함께 확인한다.
"""

from __future__ import annotations

import re
from typing import Any

_ANNOTATIONS = {"$schema", "$id", "title", "description", "$comment", "examples", "default"}
_KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "minimum",
    "maximum",
    "pattern",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
}


class SchemaError(Exception):
    pass


def _type_ok(value: Any, t: str) -> bool:
    if t == "null":
        return value is None
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if t == "string":
        return isinstance(value, str)
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    raise SchemaError(f"알 수 없는 type: {t}")


def check_schema(schema: Any, path: str = "#") -> None:
    if not isinstance(schema, dict):
        if isinstance(schema, bool):
            return
        raise SchemaError(f"{path}: 스키마는 객체여야 함")
    unknown = set(schema) - _KEYWORDS - _ANNOTATIONS
    if unknown:
        raise SchemaError(f"{path}: 지원하지 않는 키워드 {sorted(unknown)}")
    for name, sub in (schema.get("properties") or {}).items():
        check_schema(sub, f"{path}/properties/{name}")
    if isinstance(schema.get("additionalProperties"), dict):
        check_schema(schema["additionalProperties"], f"{path}/additionalProperties")
    if "items" in schema:
        check_schema(schema["items"], f"{path}/items")


def iter_errors(value: Any, schema: Any, path: str = "$"):
    if schema is True or schema == {}:
        return
    if schema is False:
        yield f"{path}: 허용되지 않는 값"
        return
    types = schema.get("type")
    if types is not None:
        tl = [types] if isinstance(types, str) else list(types)
        if not any(_type_ok(value, t) for t in tl):
            yield f"{path}: type {tl} 이어야 함 (값 {type(value).__name__})"
            return
    if "enum" in schema and value not in schema["enum"]:
        yield f"{path}: {value!r} 는 {schema['enum']} 중 하나여야 함"
    if "const" in schema and value != schema["const"]:
        yield f"{path}: {value!r} ≠ {schema['const']!r}"
    if isinstance(value, int | float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            yield f"{path}: {value} < 최솟값 {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            yield f"{path}: {value} > 최댓값 {schema['maximum']}"
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"], value):
            yield f"{path}: {value!r} 가 패턴 {schema['pattern']} 과 맞지 않음"
        if "minLength" in schema and len(value) < schema["minLength"]:
            yield f"{path}: 길이 {len(value)} < {schema['minLength']}"
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            yield f"{path}: 길이 {len(value)} > {schema['maxLength']}"
    if isinstance(value, dict):
        for key in schema.get("required") or []:
            if key not in value:
                yield f"{path}: 필수 키 {key!r} 없음"
        props = schema.get("properties") or {}
        for key, sub in props.items():
            if key in value:
                yield from iter_errors(value[key], sub, f"{path}.{key}")
        extra = schema.get("additionalProperties", True)
        for key in value:
            if key in props:
                continue
            if extra is False:
                yield f"{path}: 정의되지 않은 키 {key!r}"
            elif isinstance(extra, dict):
                yield from iter_errors(value[key], extra, f"{path}.{key}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            yield f"{path}: 항목 {len(value)}개 < {schema['minItems']}"
        if len(value) > schema.get("maxItems", len(value)):
            yield f"{path}: 항목 {len(value)}개 > {schema['maxItems']}"
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            yield from iter_errors(item, schema["items"], f"{path}[{i}]")


def validate(value: Any, schema: dict) -> None:
    check_schema(schema)
    errors = list(iter_errors(value, schema))
    if errors:
        raise ValueError("스키마 검증 실패:\n  " + "\n  ".join(errors[:30]))


__all__ = ["SchemaError", "check_schema", "iter_errors", "validate"]
