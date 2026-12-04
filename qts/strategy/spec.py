"""전략 스펙 (PRD F-S2·F-S3) — formula DSL 로 쓴 entry/exit 와 합격 기준을 한 파일에 담는다.

백테스트(`qts backtest`·`qts strategy validate`)와 운영 사이클(`qts cycle`)이 **같은 스펙 파일**을 읽는다.

저장 위치 (레포 루트 기준)
  strategies/drafts/{id}.json      작성 중인 스펙(status=draft). validate 의 입력.
  strategies/{id}/v{n}.json        합격해서 저장된 버전(status=approved, 이후 retired 로만 바뀜).
  strategies/legacy/{id}.json      (구) local-py 형식. M0 사이클 대조용(qts.strategy.legacy).

checksum = 동작을 정하는 필드(definition)의 정규 JSON sha256 앞 16자. 버전·상태·백테스트 결과·설명은 빠진다
→ 같은 규칙이면 같은 checksum. 저장된 버전을 읽을 때 checksum 이 다르면(손으로 고친 파일) 거부한다.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..config import BASE_DIR
from ..data.universe import STOCK_MAP
from ..features.formula import FormulaError, validate_definition
from ..features.formula.core import lookback_bars

SPEC_ROOT = BASE_DIR / "strategies"
DRAFT_DIRNAME = "drafts"
RESERVED_IDS = frozenset({"drafts", "legacy"})
STATUSES = ("draft", "approved", "retired")
# checksum 에 들어가는 필드(동작을 바꾸는 것만)
DEFINITION_FIELDS = (
    "id",
    "universe",
    "entry",
    "exit",
    "indicator",
    "params",
    "ml",
    "position_sizing",
    "stops",
    "acceptance",
)


class SpecError(ValueError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MlConfig(_Strict):
    enabled: bool = False
    model_id: str | None = (
        None  # None = 최신 adopted 모델(models/). 채택되지 않은 모델이면 사이클이 자동으로 off + 경고
    )
    use: Literal["off", "rank", "weight"] = "rank"  # PRD §4.3 기본 rank. enabled=false 면 실제로는 off

    @property
    def effective_use(self) -> str:
        return self.use if self.enabled else "off"


class PositionSizing(_Strict):
    max_symbols: int = Field(5, ge=1, le=50)
    risk_per_trade_pct: float = Field(1.0, gt=0, le=10)  # ATR 1% 룰(M5). 지금은 기록만
    atr_mult: float = Field(2.0, gt=0, le=10)


class Stops(_Strict):
    take_profit_pct: float | None = None
    stop_loss_pct: float | None = Field(None, gt=0, lt=100)

    @field_validator("take_profit_pct")
    @classmethod
    def _no_take_profit(cls, v):
        if v is not None:
            raise ValueError("take_profit_pct 는 아직 엔진이 지원하지 않습니다(null 로 두세요).")
        return v


class Acceptance(_Strict):
    max_mdd_pct: float = Field(20.0, gt=0, le=100)
    min_trades: int = Field(30, ge=0)
    min_cagr_pct: float = 0.0
    must_beat_baseline: bool = True


class BacktestRecord(BaseModel):
    """validate 가 채우는 기록. 새 키를 더해도 읽을 수 있게 extra 허용."""

    model_config = ConfigDict(extra="allow")
    period: dict[str, Any]
    engine: str
    metrics: dict[str, Any]
    verdict: dict[str, Any] = Field(default_factory=dict)
    run_id: str | None = None
    data_source: str | None = None
    data_hash: str | None = None


class StrategySpec(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,63}$")
    version: int = Field(0, ge=0)
    checksum: str | None = None
    status: Literal["draft", "approved", "retired"] = "draft"
    name: str = ""
    description: str = ""
    source: str = ""  # 어디서 왔는지(변환 원본 등)
    universe: list[str] = Field(min_length=1)
    entry: str
    exit: str
    indicator: str | None = None  # 숫자 산식(선택). ML off 일 때 후보 순위 점수, Pine plot
    params: dict[str, float] = Field(default_factory=dict)
    ml: MlConfig = Field(default_factory=MlConfig)
    position_sizing: PositionSizing = Field(default_factory=PositionSizing)
    stops: Stops = Field(default_factory=Stops)
    acceptance: Acceptance = Field(default_factory=Acceptance)
    backtest_result: BacktestRecord | None = None
    approved_at: str | None = None
    retired_at: str | None = None

    @field_validator("id")
    @classmethod
    def _id_not_reserved(cls, v):
        if v in RESERVED_IDS:
            raise ValueError(f"id '{v}' 는 예약된 폴더 이름입니다.")
        return v

    @field_validator("universe")
    @classmethod
    def _universe_known(cls, v):
        unknown = [s for s in v if s not in STOCK_MAP]
        if unknown:
            raise ValueError(f"유니버스에 없는 종목: {unknown} (qts/data/universe.py 의 symbol 형식, 예 005930.KS)")
        if len(set(v)) != len(v):
            raise ValueError("universe 에 중복 종목이 있습니다.")
        return v

    @model_validator(mode="after")
    def _formula_ok(self):
        try:
            validate_definition(
                {"entry": self.entry, "exit": self.exit, "indicator": self.indicator},
                self.params,
                required=("entry", "exit"),
            )
        except FormulaError as exc:
            raise ValueError(f"산식 오류 — {exc}") from None
        if self.ml.enabled and self.ml.use == "off":
            raise ValueError("ml.enabled=true 이면 ml.use 는 rank 또는 weight 여야 합니다(끄려면 enabled=false).")
        return self

    # ── 파생 값 ──
    def definition(self) -> dict:
        data = self.model_dump(mode="json")
        return {k: data[k] for k in DEFINITION_FIELDS}

    def compute_checksum(self) -> str:
        canonical = json.dumps(self.definition(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        """엔진·runs 저장용 dict. 엔진이 읽는 strategy_id 키를 덧붙인다."""
        return {"strategy_id": self.id, **self.model_dump(mode="json", exclude_none=False)}

    def lookback_bars(self) -> int:
        """신호 계산에 필요한 과거 봉 수의 상한(중첩 함수는 기간을 더함). 워밍업 길이를 정하는 데 쓴다."""
        return max(
            (lookback_bars(e, self.params) for e in (self.entry, self.exit, self.indicator) if e),
            default=0,
        )

    def label(self) -> str:
        return f"{self.id} v{self.version} ({self.status})"


# ── 읽기·쓰기 ─────────────────────────────────────────────────────────────


def _root(root: Path | None) -> Path:
    return Path(root) if root else SPEC_ROOT


def parse_spec(data: dict, *, origin: str = "") -> StrategySpec:
    try:
        spec = StrategySpec.model_validate(data)
    except ValidationError as exc:
        msgs = "; ".join(f"{'.'.join(map(str, e['loc'])) or '-'}: {e['msg']}" for e in exc.errors())
        raise SpecError(f"스펙 형식 오류{f' ({origin})' if origin else ''}: {msgs}") from None
    if spec.status != "draft":
        if not spec.checksum or spec.checksum != spec.compute_checksum():
            raise SpecError(
                f"checksum 불일치{f' ({origin})' if origin else ''}: 파일 {spec.checksum} ≠ 계산 {spec.compute_checksum()} "
                "— 저장된 버전은 고칠 수 없습니다. drafts 에서 고친 뒤 다시 validate 하세요."
            )
        if spec.backtest_result is None:
            raise SpecError(f"{spec.status} 스펙에 backtest_result 가 없습니다{f' ({origin})' if origin else ''}.")
    return spec


def load_spec(path: Path | str) -> StrategySpec:
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SpecError(f"스펙 파일이 없습니다: {p}") from None
    except json.JSONDecodeError as exc:
        raise SpecError(f"JSON 오류 {p}: {exc}") from None
    return parse_spec(data, origin=p.name)


def draft_path(spec_id: str, root: Path | None = None) -> Path:
    return _root(root) / DRAFT_DIRNAME / f"{spec_id}.json"


def version_path(spec_id: str, version: int, root: Path | None = None) -> Path:
    return _root(root) / spec_id / f"v{version}.json"


def versions(spec_id: str, root: Path | None = None) -> list[int]:
    d = _root(root) / spec_id
    out = []
    for p in d.glob("v*.json"):
        stem = p.stem[1:]
        if stem.isdigit():
            out.append(int(stem))
    return sorted(out)


def load_version(spec_id: str, version: int | None = None, root: Path | None = None) -> StrategySpec:
    vs = versions(spec_id, root)
    if not vs:
        raise SpecError(f"저장된 버전이 없습니다: {spec_id}")
    v = vs[-1] if version is None else int(version)
    if v not in vs:
        raise SpecError(f"{spec_id} v{v} 가 없습니다 (있는 버전: {vs})")
    return load_spec(version_path(spec_id, v, root))


def latest_approved(spec_id: str, root: Path | None = None) -> StrategySpec | None:
    """가장 높은 approved 버전. 없으면 None (실매매는 approved 만 사용, PRD F-S3)."""
    for v in reversed(versions(spec_id, root)):
        spec = load_spec(version_path(spec_id, v, root))
        if spec.status == "approved":
            return spec
    return None


def list_specs(root: Path | None = None) -> list[dict]:
    """drafts 와 저장된 버전 목록(표시용)."""
    r = _root(root)
    rows = []
    for p in sorted((r / DRAFT_DIRNAME).glob("*.json")):
        rows.append({"id": p.stem, "version": None, "status": "draft", "path": p})
    for d in sorted(x for x in r.iterdir() if x.is_dir() and x.name not in RESERVED_IDS) if r.exists() else []:
        for v in versions(d.name, r):
            spec = load_spec(version_path(d.name, v, r))
            rows.append({"id": d.name, "version": v, "status": spec.status, "path": version_path(d.name, v, r)})
    return rows


def resolve(ref: str, root: Path | None = None) -> StrategySpec:
    """CLI 인자 → 스펙. 파일 경로 / `id@v3` / `id`(최신 approved, 없으면 draft)."""
    p = Path(ref)
    if p.suffix == ".json" or p.exists():
        return load_spec(p if p.is_absolute() else Path.cwd() / p)
    if "@" in ref:
        spec_id, v = ref.split("@", 1)
        return load_version(spec_id, int(v.lstrip("v")), root)
    approved = latest_approved(ref, root)
    if approved is not None:
        return approved
    d = draft_path(ref, root)
    if d.exists():
        return load_spec(d)
    raise SpecError(f"스펙을 찾을 수 없습니다: {ref} (drafts/{ref}.json 또는 {ref}/v<n>.json)")


def _write(path: Path, spec: StrategySpec) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(spec.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n", "utf-8")
    tmp.replace(path)


def save_approved(
    spec: StrategySpec, record: BacktestRecord | dict, root: Path | None = None
) -> tuple[StrategySpec, Path]:
    """합격한 스펙을 새 버전으로 저장한다(기존 버전은 건드리지 않음). (저장된 스펙, 경로)."""
    rec = record if isinstance(record, BacktestRecord) else BacktestRecord.model_validate(record)
    if not rec.verdict.get("passed"):
        raise SpecError("합격하지 않은 결과로는 approved 버전을 만들 수 없습니다.")
    vs = versions(spec.id, root)
    version = (vs[-1] + 1) if vs else 1
    saved = spec.model_copy(
        update={
            "version": version,
            "status": "approved",
            "backtest_result": rec,
            "approved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "retired_at": None,
        }
    )
    saved = saved.model_copy(update={"checksum": saved.compute_checksum()})
    path = version_path(spec.id, version, root)
    if path.exists():
        raise SpecError(f"이미 있는 버전입니다: {path}")
    parse_spec(saved.model_dump(mode="json"), origin=path.name)  # 저장 전 왕복 검증
    _write(path, saved)
    return saved, path


def retire(spec_id: str, version: int, root: Path | None = None) -> Path:
    """approved → retired. 규칙·checksum 은 그대로 두고 상태만 바꾼다."""
    spec = load_version(spec_id, version, root)
    if spec.status != "approved":
        raise SpecError(f"{spec.label()} 은 approved 가 아니라 retire 할 수 없습니다.")
    path = version_path(spec_id, version, root)
    _write(
        path,
        spec.model_copy(update={"status": "retired", "retired_at": datetime.now(UTC).isoformat(timespec="seconds")}),
    )
    return path


def save_draft(spec: StrategySpec, root: Path | None = None) -> Path:
    if spec.status != "draft":
        spec = spec.model_copy(update={"status": "draft", "version": 0, "checksum": None, "backtest_result": None})
    path = draft_path(spec.id, root)
    _write(path, spec.model_copy(update={"checksum": spec.compute_checksum()}))
    return path
