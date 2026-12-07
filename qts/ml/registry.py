"""모델 레지스트리 (PRD F-M4) — `models/{model_id}/`.

model.json  모델(to_dict: Ridge 계수 또는 LightGBM 나무)
meta.json   피처 목록·학습 구간(trained_from/trained_until/label_until)·워크포워드 검증 성과·채택 판정·
            설정/구간 해시·데이터 해시·코드 checksum·model.json 해시. `adopted: true` 인 모델만 사이클이 쓴다.
final_eval.jsonl  `qts ml final-eval` 실행 기록(열 때마다 한 줄 추가, events 표에도 기록)
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from ..config import BASE_DIR
from .models import model_from_dict

MODEL_ROOT = BASE_DIR / "models"
ML_SOURCE_DIR = Path(__file__).resolve().parent


class ModelError(ValueError):
    pass


def code_checksum() -> str:
    """qts/ml/**/*.py 내용의 sha256 앞 16자(파일 이름 순)."""
    h = hashlib.sha256()
    for path in sorted(ML_SOURCE_DIR.rglob("*.py")):
        h.update(path.relative_to(ML_SOURCE_DIR).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _root(root: Path | None) -> Path:
    return Path(root) if root is not None else MODEL_ROOT


def new_model_id(prefix: str = "ridge", now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return f"{prefix}-{now.strftime('%Y%m%d-%H%M%S')}"


def save_model(model_id: str, model, meta: dict, root: Path | None = None) -> Path:
    if not model_id or "/" in model_id or model_id.startswith("."):
        raise ModelError(f"잘못된 model_id: {model_id!r}")
    out = _root(root) / model_id
    if out.exists():
        raise ModelError(f"이미 있는 model_id: {model_id}")
    out.mkdir(parents=True)
    body = json.dumps(model.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)
    (out / "model.json").write_text(body + "\n", encoding="utf-8")
    meta = {**meta, "model_id": model_id, "model_sha": _sha(body)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def load_meta(model_id: str, root: Path | None = None) -> dict:
    path = _root(root) / model_id / "meta.json"
    if not path.exists():
        raise ModelError(f"모델이 없습니다: {model_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(model_id: str, root: Path | None = None) -> tuple[object, dict]:
    meta = load_meta(model_id, root)
    body = (_root(root) / model_id / "model.json").read_text(encoding="utf-8").rstrip("\n")
    if _sha(body) != meta.get("model_sha"):
        raise ModelError(f"{model_id}: model.json 해시가 meta 와 다릅니다(손으로 고친 파일?)")
    return model_from_dict(json.loads(body)), meta


def list_models(root: Path | None = None) -> list[dict]:
    base = _root(root)
    if not base.exists():
        return []
    out = []
    for d in sorted(base.iterdir()):
        if (d / "meta.json").exists():
            try:
                out.append(json.loads((d / "meta.json").read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
    return sorted(out, key=lambda m: m.get("created_at") or "")


def latest_adopted(root: Path | None = None) -> dict | None:
    adopted = [m for m in list_models(root) if m.get("adopted") is True]
    return adopted[-1] if adopted else None


def latest(root: Path | None = None) -> dict | None:
    models = list_models(root)
    return models[-1] if models else None


def append_final_eval(model_id: str, record: dict, root: Path | None = None) -> int:
    """final_eval.jsonl 에 한 줄 추가하고 지금까지 연 횟수를 돌려준다."""
    path = _root(root) / model_id / "final_eval.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return sum(1 for _ in path.open(encoding="utf-8"))


def final_eval_count(model_id: str, root: Path | None = None) -> int:
    path = _root(root) / model_id / "final_eval.jsonl"
    return sum(1 for _ in path.open(encoding="utf-8")) if path.exists() else 0
