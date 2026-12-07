"""ML 파이프라인 — 데이터 → 워크포워드 → IC 평가 → ML on/off 비교 백테스트 → 채택 판정 → 레지스트리.

`qts ml report <spec>`   워크포워드 + 비교 백테스트(off / rank / weight + B&H) → runs/{run_id}/ml_compare.md
`qts ml train`           위와 같은 검증 + 판정 → 최종 모델(개발+검증 구간 전체로 학습) models/{model_id}/ 저장
`qts ml final-eval <id>` 최종 평가 구간(마지막 12개월)을 연다. 실행할 때마다 events 와 final_eval.jsonl 에 기록

봉인 원칙: train·report 는 시세 패널을 **검증 구간 끝에서 자른 뒤** 피처·라벨을 만든다. 그래서 검증 끝 h행의 라벨은
NaN 이 되고(최종 평가 구간 가격을 보지 않음), 최종 평가 구간은 final-eval 만 연다.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from ..backtest.costs import CostSettings, load_costs
from ..backtest.data import weekday_calendar
from ..backtest.engine import BacktestParams, BacktestResult, run_backtest
from ..calendar import KrxCalendar, load_calendar, to_date
from ..config import BASE_DIR, CONFIG_DIR
from ..data.panel import PricePanel, mock_panel, panel_from_candles
from ..data.universe import QUANT_STOCKS
from ..strategy.signal import build_spec_signals, ml_weight
from ..strategy.spec import StrategySpec
from ..validation.split import periods_hash, validate_periods
from . import registry, xai
from .evaluate import evaluate
from .features import DEFAULT_FEATURES, panel_dataset, resolve_features
from .model import RidgeModel, prepare, to_scores
from .models import MODEL_TYPES, make_model
from .walkforward import Fold, run_walkforward

ML_CONFIG_PATH = CONFIG_DIR / "ml.json"
USES = ("off", "rank", "weight")


# ── 설정 ────────────────────────────────────────────────────────────────
@dataclass
class MlConfig:
    periods: dict
    data_period: str = "5y"
    horizon: int = 5
    purge: int = 5
    embargo: int = 5
    test_months: int = 3
    mode: str = "pooled"
    features: list[str] = field(default_factory=lambda: list(DEFAULT_FEATURES))
    model_type: str = "ridge"
    ridge_alpha: float = 10.0
    lgbm: dict = field(default_factory=dict)
    zscore_clip: float = 3.0
    min_cross_section: int = 5
    min_train_rows: int = 500
    quantiles: int = 5
    adoption: dict = field(
        default_factory=lambda: {
            "min_ic_mean": 0.02,
            "min_ic_positive_ratio": 0.55,
            "min_t_nonoverlap": 2.0,
            "require_sharpe_improvement": True,
            "use": "rank",
        }
    )
    adoption_spec: str = "ma-cross-basic"
    retrain_days: int = 7

    def __post_init__(self) -> None:
        validate_periods(self.periods)
        if self.model_type not in MODEL_TYPES:
            raise ValueError(f"model_type 은 {MODEL_TYPES} 중 하나")
        if self.purge < self.horizon:
            raise ValueError("purge 는 horizon 이상이어야 합니다.")
        if self.adoption.get("use", "rank") not in ("rank", "weight"):
            raise ValueError("adoption.use 는 rank 또는 weight")

    @classmethod
    def load(cls, path: Path | None = None, **overrides) -> MlConfig:
        raw = json.loads(Path(path or ML_CONFIG_PATH).read_text(encoding="utf-8"))
        data = {k: v for k, v in raw.items() if not k.startswith("_")}
        data.update({k: v for k, v in overrides.items() if v is not None})
        if "lgbm" in data:
            data["lgbm"] = {k: v for k, v in data["lgbm"].items() if not k.startswith("_")}
        return cls(**data)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def period(self, key: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        p = self.periods[key]
        return pd.Timestamp(p["start"]), pd.Timestamp(p["end"])


# ── 데이터 ──────────────────────────────────────────────────────────────
def universe_symbols() -> list[str]:
    """F-M6: 학습 유니버스는 하드코딩하지 않고 현재 universe(qts.data.universe)에서 만든다."""
    return [s["symbol"] for s in QUANT_STOCKS]


def load_ml_panel(
    settings, symbols: list[str], cfg: MlConfig, *, cache_hours: float | None = None
) -> tuple[PricePanel, KrxCalendar, list[str]]:
    """(패널, 백테스트용 달력, 메모). 개발 시작 300일 전(워밍업) ~ 최종 평가 끝. 자료 없는 종목은 빼고 메모."""
    start = cfg.period("development")[0].date() - timedelta(days=300)
    end = cfg.period("final_evaluation")[1].date()
    if settings.market_data_source == "mock":
        cal = weekday_calendar(start.year, end.year)
        return mock_panel(symbols, cal.trading_days(start, end)), cal, ["합성 mock 시세(랜덤워크) + 합성 평일 달력"]
    from ..backtest.data import _market_client
    from ..data.market_data import MarketData, MarketDataError

    market = MarketData(settings, _market_client(settings))
    period = cfg.data_period
    candles, notes = {}, [f"시세 {settings.market_data_source} period={period}"]
    for sym in symbols:
        try:
            rows = market.daily_candles(sym, period=period, max_age_hours=cache_hours).get("candles") or []
        except MarketDataError as exc:
            notes.append(f"{sym}: 시세 없음({str(exc)[:80]}) — 제외")
            continue
        if not rows:
            notes.append(f"{sym}: 시세 없음 — 제외")
            continue
        candles[sym] = rows
    panel = panel_from_candles(candles)
    keep = (panel.close.index >= pd.Timestamp(start)) & (panel.close.index <= pd.Timestamp(end))
    panel = PricePanel(
        **{f: getattr(panel, f).loc[keep] for f in ("open", "high", "low", "close", "volume")},
        halted=panel.halted.loc[keep],
    )
    return panel, load_calendar(), notes


def truncate(panel: PricePanel, end) -> PricePanel:
    keep = panel.close.index <= pd.Timestamp(end)
    return PricePanel(
        **{f: getattr(panel, f).loc[keep] for f in ("open", "high", "low", "close", "volume")},
        halted=panel.halted.loc[keep],
    )


def build_dataset(panel: PricePanel, cfg: MlConfig, *, include_final: bool = False, registry_=None) -> pd.DataFrame:
    """긴 표 + prepare. include_final=False 면 검증 끝에서 자른 패널로 만든다(최종 평가 구간 봉인)."""
    end = cfg.period("final_evaluation" if include_final else "validation")[1]
    data = panel_dataset(truncate(panel, end), cfg.features, cfg.horizon, registry=registry_)
    return prepare(data, cfg.features, cfg.mode, cfg.zscore_clip, cfg.min_cross_section)


def walk_forward(data: pd.DataFrame, cfg: MlConfig) -> tuple[pd.DataFrame, list[Fold]]:
    preds, folds = run_walkforward(
        data,
        features=cfg.features,
        periods=cfg.periods,
        horizon=cfg.horizon,
        purge=cfg.purge,
        embargo=cfg.embargo,
        test_months=cfg.test_months,
        alpha=cfg.ridge_alpha,
        mode=cfg.mode,
        clip=cfg.zscore_clip,
        min_train_rows=cfg.min_train_rows,
        model_factory=lambda: make_model(cfg),
    )
    preds["score"] = to_scores(preds)
    return preds, folds


def score_table(preds: pd.DataFrame, panel: PricePanel) -> pd.DataFrame:
    """긴 표 점수 → 날짜×종목 넓은 표(패널 날짜·종목에 맞춤, 예측 없는 칸 NaN)."""
    wide = preds.pivot(index="date", columns="symbol", values="score")
    return wide.reindex(index=panel.close.index, columns=panel.symbols).astype("float64")


# ── 비교 백테스트 ─────────────────────────────────────────────────────────
def backtest_window(
    panel: PricePanel, calendar: KrxCalendar, symbols: list[str], start, end
) -> tuple[date, date, list[str], list[str]]:
    """[start, end] 안에서 엔진이 돌 수 있는 가장 긴 연속 거래일 구간.

    - 휴장일이 등록되지 않은 연도는 뺀다(추정 금지).
    - 구간 안에 시세가 전혀 없는 종목은 뺀다(메모).
    - 남은 종목 중 하나라도 종가가 없는 거래일, 달력상 휴장일인데 시세가 있는 날에서 구간을 끊는다.
    """
    s, e = to_date(start), to_date(end)
    notes = []
    days: list[date] = []
    for y in range(s.year, e.year + 1):
        if y not in calendar.years:
            notes.append(f"{y}년 휴장일 미등록 — 비교 백테스트에서 제외")
            continue
        days += calendar.trading_days(max(s, date(y, 1, 1)), min(e, date(y, 12, 31)))
    if not days:
        raise ValueError("비교 백테스트를 돌릴 수 있는 거래일이 없습니다(휴장일 등록 연도 확인).")
    lo, hi = pd.Timestamp(days[0]), pd.Timestamp(days[-1])
    close = panel.close.loc[(panel.close.index >= lo) & (panel.close.index <= hi)]
    syms = [x for x in symbols if x in close.columns and close[x].notna().any()]
    dropped = [x for x in symbols if x not in syms]
    if dropped:
        notes.append(f"구간 안 시세가 없는 종목 제외: {dropped}")
    if not syms:
        raise ValueError("비교 백테스트 구간에 시세가 있는 종목이 없습니다.")
    extra = {ts.date() for ts in close.index} - set(days)

    def longest(cols: list[str]) -> tuple[tuple[int, int], list[bool]]:
        ok = [pd.Timestamp(d) in close.index and bool((close.loc[pd.Timestamp(d), cols] > 0).all()) for d in days]
        best, cur = (0, -1), None
        for i, good in enumerate(ok):
            # 휴장일 시세가 끼어 있으면 그 앞뒤를 끊는다
            if good and cur is not None and any(days[i - 1] < x < days[i] for x in extra):
                cur = None
            if good:
                cur = i if cur is None else cur
                if i - cur > best[1] - best[0]:
                    best = (cur, i)
            else:
                cur = None
        return best, ok

    best, ok = longest(syms)
    # 구간 중간에 상장한 종목 때문에 구간이 짧아지면 그 종목을 빼는 쪽이 더 긴지 비교한다(긴 쪽 선택, 메모).
    first = {x: close[x].first_valid_index() for x in syms}
    late = [x for x in syms if first[x] is not None and first[x].date() > days[0]]
    if late:
        rest = [x for x in syms if x not in late]
        if rest:
            best2, ok2 = longest(rest)
            if best2[1] - best2[0] > best[1] - best[0]:
                best, ok, syms = best2, ok2, rest
                notes.append(
                    "구간 중간 상장 종목 제외(구간을 더 길게): "
                    + ", ".join(f"{x}(첫 시세 {first[x].date()})" for x in late)
                )
    if best[1] < 0:
        raise ValueError("모든 종목 시세가 갖춰진 거래일이 없습니다.")
    a, b = days[best[0]], days[best[1]]
    missing = [d.isoformat() for d, g in zip(days, ok, strict=True) if not g]
    if missing:
        notes.append(f"시세 누락 거래일 {len(missing)}일(예: {missing[:3]}) — 가장 긴 연속 구간 {a} ~ {b} 사용")
    return a, b, syms, notes


@dataclass
class Compare:
    start: date
    end: date
    symbols: list[str]
    results: dict[str, BacktestResult]
    notes: list[str]

    def metrics(self) -> dict:
        out = {}
        for use, r in self.results.items():
            out[use] = _summary(r.metrics)
        base = next(iter(self.results.values())).metrics.get("baseline_buy_and_hold")
        if base:
            out["buy_and_hold"] = _summary(base, trades=base.get("trades"))
        return out


def _summary(m: dict, trades: dict | None = None) -> dict:
    eq = m.get("equity") or {}
    tr = trades if trades is not None else (m.get("trades") or {})
    return {
        "final_equity": m.get("final_equity"),
        "total_return": eq.get("total_return"),
        "cagr": eq.get("cagr"),
        "mdd": eq.get("mdd"),
        "sharpe": eq.get("sharpe"),
        "trades": tr.get("trades"),
        "win_rate": tr.get("win_rate"),
    }


def compare_backtests(
    spec: StrategySpec,
    panel: PricePanel,
    calendar: KrxCalendar,
    scores: pd.DataFrame,
    settings,
    start,
    end,
    *,
    costs: CostSettings | None = None,
    uses: tuple[str, ...] = USES,
) -> Compare:
    """같은 스펙·같은 비용·같은 구간으로 off / rank / weight 백테스트(+ B&H 기준선). scores = 표본 외 ML 점수(0~1)."""
    costs = costs or load_costs(settings.costs_path)
    universe = [x for x in spec.universe if x in panel.symbols]
    notes = []
    if len(universe) < len(spec.universe):
        notes.append(f"스펙 universe 중 시세 패널에 없는 종목 제외: {[x for x in spec.universe if x not in universe]}")
    a, b, syms, wnotes = backtest_window(panel, calendar, universe, start, end)
    notes += wnotes
    sub = panel.select(syms)
    state, rule_score = build_spec_signals(sub, spec, strict=True)
    ml = scores.reindex(index=sub.close.index, columns=syms)
    params = BacktestParams.from_settings(settings, spec.to_dict())
    results = {}
    for use in uses:
        if use == "off":
            sc, scale = rule_score, None
        elif use == "rank":
            sc, scale = ml, None
        else:
            sc, scale = rule_score, ml.apply(lambda col: col.map(ml_weight))
        results[use] = run_backtest(
            state,
            sub,
            spec.to_dict(),
            costs,
            a,
            b,
            params=params,
            calendar=calendar,
            scores=sc,
            qty_scale=scale,
            baseline=(use == uses[0]),
        )
    days_with_ml = int(ml.loc[pd.Timestamp(a) : pd.Timestamp(b)].notna().any(axis=1).sum())
    notes.append(f"구간 {a} ~ {b} 중 ML 점수가 있는 날 {days_with_ml}일")
    return Compare(a, b, syms, results, notes)


# ── 채택 판정 (F-M5) ─────────────────────────────────────────────────────
def judge_adoption(ev: dict, cmp: Compare | None, cfg: MlConfig) -> dict:
    ad = cfg.adoption
    ic = ev["ic"]
    checks = [
        {
            "name": "ic_mean",
            "value": ic["ic_mean"],
            "threshold": f"> {ad['min_ic_mean']}",
            "ok": ic["ic_mean"] is not None and ic["ic_mean"] > ad["min_ic_mean"],
        },
        {
            "name": "ic_positive_ratio",
            "value": ic["ic_positive_ratio"],
            "threshold": f">= {ad['min_ic_positive_ratio']}",
            "ok": ic["ic_positive_ratio"] is not None and ic["ic_positive_ratio"] >= ad["min_ic_positive_ratio"],
        },
    ]
    if ad.get("min_t_nonoverlap") is not None:
        t = ic.get("t_stat_nonoverlap")
        checks.append(
            {
                "name": "t_nonoverlap",
                "value": t,
                "threshold": f">= {ad['min_t_nonoverlap']}",
                "ok": t is not None and t >= ad["min_t_nonoverlap"],
            }
        )
    if ad.get("require_sharpe_improvement", True):
        use = ad.get("use", "rank")
        if cmp is None or use not in cmp.results or "off" not in cmp.results:
            checks.append(
                {"name": f"sharpe_{use}_vs_off", "value": None, "threshold": "비교 백테스트 없음", "ok": False}
            )
        else:
            on = cmp.results[use].metrics["equity"].get("sharpe")
            off = cmp.results["off"].metrics["equity"].get("sharpe")
            checks.append(
                {
                    "name": f"sharpe_{use}_vs_off",
                    "value": on,
                    "threshold": f"> {off:.4f}" if off is not None else "off 샤프 없음",
                    "ok": on is not None and off is not None and on > off,
                }
            )
    return {"adopted": all(c["ok"] for c in checks), "checks": checks}


# ── 실행 단위 ────────────────────────────────────────────────────────────
@dataclass
class Evaluation:
    cfg: MlConfig
    panel: PricePanel
    calendar: KrxCalendar
    data: pd.DataFrame
    preds: pd.DataFrame
    folds: list[Fold]
    ev: dict
    compare: Compare | None
    verdict: dict
    spec: StrategySpec | None
    notes: list[str]
    symbols: list[str]


def run_evaluation(
    settings,
    cfg: MlConfig,
    spec: StrategySpec | None,
    *,
    inputs: tuple[PricePanel, KrxCalendar, list[str]] | None = None,
    costs: CostSettings | None = None,
    cache_hours: float | None = None,
    registry_=None,
) -> Evaluation:
    """워크포워드(표본 외) → IC → (스펙이 있으면) 비교 백테스트 → 채택 판정. 최종 평가 구간은 쓰지 않는다."""
    resolve_features(cfg.features, registry_)
    symbols = universe_symbols()
    if spec is not None:
        symbols += [x for x in spec.universe if x not in symbols]
    panel, calendar, notes = inputs or load_ml_panel(settings, symbols, cfg, cache_hours=cache_hours)
    notes = list(notes)
    data = build_dataset(panel, cfg, registry_=registry_)
    preds, folds = walk_forward(data, cfg)
    ev = evaluate(preds, cfg.horizon, cfg.quantiles, cfg.min_cross_section)
    cmp = None
    if spec is not None:
        val_s, val_e = cfg.period("validation")
        oos = preds["date"]
        cmp = compare_backtests(
            spec,
            truncate(panel, val_e),
            calendar,
            score_table(preds, panel),
            settings,
            max(val_s, oos.min()).date(),
            min(val_e, oos.max()).date(),
            costs=costs,
        )
    verdict = judge_adoption(ev, cmp, cfg)
    return Evaluation(cfg, panel, calendar, data, preds, folds, ev, cmp, verdict, spec, notes, list(panel.symbols))


def fit_final(ev: Evaluation) -> tuple[object, dict]:
    """개발 + 검증 구간 전체(라벨이 검증 끝 안에 있는 행)로 최종 모델 학습."""
    cfg = ev.cfg
    dev_s = cfg.period("development")[0]
    rows = ev.data.loc[ev.data["date"] >= dev_s]
    rows = RidgeModel.trainable(rows, cfg.features)
    model = make_model(cfg).fit(rows)
    info = {
        "trained_from": rows["date"].min().date().isoformat(),
        "trained_until": rows["date"].max().date().isoformat(),
        "label_until": rows["label_end"].max().date().isoformat(),
        "train_rows": len(rows),
    }
    return model, info


# ── 모델 비교 (M5: Ridge vs LightGBM) ────────────────────────────────────
def compare_models(
    settings,
    cfg: MlConfig,
    spec: StrategySpec | None,
    types: tuple[str, ...] = MODEL_TYPES,
    *,
    inputs: tuple[PricePanel, KrxCalendar, list[str]] | None = None,
    cache_hours: float | None = None,
) -> dict[str, Evaluation]:
    """같은 시세·피처·라벨·워크포워드·스펙으로 모델 종류만 바꿔 평가한다."""
    symbols = universe_symbols()
    if spec is not None:
        symbols += [x for x in spec.universe if x not in symbols]
    inputs = inputs or load_ml_panel(settings, symbols, cfg, cache_hours=cache_hours)
    return {t: run_evaluation(settings, replace(cfg, model_type=t), spec, inputs=inputs) for t in types}


def choose_model(evs: dict[str, Evaluation]) -> tuple[str | None, str]:
    """(채택 모델 종류 또는 None, IC 가 가장 높은 종류). 채택 기준(F-M5)을 통과한 것 중 IC 평균이 높은 쪽."""

    def ic(t: str) -> float:
        v = evs[t].ev["ic"]["ic_mean"]
        return float("-inf") if v is None else v

    adopted = [t for t in evs if evs[t].verdict["adopted"]]
    return (max(adopted, key=ic) if adopted else None), max(evs, key=ic)


def write_model_comparison(evs: dict[str, Evaluation], settings, runs_root: Path | None = None) -> Path:
    """runs/{run_id}/ model_compare.md · summary.json · oos_{type}.csv."""
    first = next(iter(evs.values()))
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-ml-models-{first.spec.id if first.spec else 'no-spec'}-{first.panel.data_hash()[:6]}"
    root = Path(runs_root) if runs_root else BASE_DIR / "runs"
    out, n = root / name, 1
    while out.exists():
        n += 1
        out = root / f"{name}-{n}"
    out.mkdir(parents=True)
    summaries = {t: summary_dict(ev, settings) for t, ev in evs.items()}
    winner, _best = choose_model(evs)
    body = {"winner": winner, "models": summaries}
    (out / "summary.json").write_text(
        json.dumps(body, ensure_ascii=False, indent=2, default=_jsonable) + "\n", encoding="utf-8"
    )
    for t, ev in evs.items():
        ev.preds.to_csv(out / f"oos_{t}.csv", index=False)
    (out / "model_compare.md").write_text(render_model_comparison(summaries, winner), encoding="utf-8")
    return out


def render_model_comparison(summaries: dict[str, dict], winner: str | None) -> str:
    types = list(summaries)
    s0 = summaries[types[0]]
    cfg = s0["config"]
    head = "| 지표 | " + " | ".join(model_label(summaries[t]["config"]) for t in types) + " |"
    rule = "|---|" + "---:|" * len(types)

    def row(label: str, fn) -> str:
        return f"| {label} | " + " | ".join(fn(summaries[t]) for t in types) + " |"

    def ic(key: str, digits: int = 4):
        return lambda s: _n(s["evaluation"]["ic"].get(key), digits)

    val = cfg["periods"]["validation"]
    lines = [
        "# 모델 비교 — " + " vs ".join(model_label(summaries[t]["config"]) for t in types),
        "",
        f"- 생성 {s0['created_at']} / 시세 {s0['market_data_source']} / 데이터 해시 `{s0['data_hash']}` / 종목 {len(s0['symbols'])}개",
        f"- 같은 피처 {len(cfg['features'])}개·라벨(h={cfg['horizon']})·워크포워드(검증 {val['start']}~{val['end']}, "
        f"{cfg['test_months']}개월 단위, purge {cfg['purge']} + embargo {cfg['embargo']})·스펙. 최종 평가 구간은 쓰지 않음",
        "",
        "## 1. 표본 외 IC",
        "",
        head,
        rule,
        row("IC 평균", ic("ic_mean")),
        row("IC 양수 비율", ic("ic_positive_ratio", 3)),
        row("겹침 없는 t", ic("t_stat_nonoverlap", 2)),
        row("IC 계산일(예측이 모두 같은 날은 빠짐)", lambda s: str(s["evaluation"]["ic"]["days"])),
        row("상위−하위 분위 수익 차이", lambda s: _p(s["evaluation"]["quantile"]["spread_mean"], 3)),
        "",
        "### fold 별 IC 평균 (괄호 = LightGBM 나무 수)",
        "",
        "| fold | 검증 구간 | " + " | ".join(types) + " |",
        "|---:|---|" + "---:|" * len(types),
    ]
    for i, f in enumerate(s0["folds"]):
        cells = []
        for t in types:
            s = summaries[t]
            b = s["evaluation"]["by_fold"].get(f["index"]) or {}
            es = s["folds"][i].get("early_stop")
            cells.append(_n(b.get("ic_mean")) + (f" ({es['rounds']})" if es else ""))
        lines.append(f"| {f['index']} | {f['test_start']}~{f['test_end']} | " + " | ".join(cells) + " |")
    lines += ["", "## 2. 표본 외 백테스트 샤프 (같은 규칙)", ""]
    if s0["compare"] is None:
        lines.append("스펙이 없어 비교 백테스트를 하지 않았습니다.")
    else:
        lines += [f"구간 {s0['compare']['start']} ~ {s0['compare']['end']}", "", head, rule]
        for use in ("off", "rank", "weight", "buy_and_hold"):
            lines.append(
                row(
                    use,
                    lambda s, use=use: (
                        _n(m["sharpe"], 3) + f" (CAGR {_p(m['cagr'])}, MDD {_p(m['mdd'])})"
                        if (m := s["compare"]["metrics"].get(use))
                        else "-"
                    ),
                )
            )
    lines += ["", "## 3. 채택 판정 (PRD F-M5, M3 기준 그대로)", ""]
    for t in types:
        v = summaries[t]["verdict"]
        lines.append(f"- **{t}: {'통과' if v['adopted'] else '불합격'}**")
        for ch in v["checks"]:
            lines.append(f"  - {ch['name']} {_n(ch['value'])} ({ch['threshold']}) {'통과' if ch['ok'] else '불합격'}")
    lines += ["", f"**채택 모델: {winner}**" if winner else "**채택 모델 없음 — 시스템은 규칙만(ML off)으로 돈다.**"]
    for t in types:
        c = summaries[t]["evaluation"].get("classes")
        if c:
            lines += ["", f"### {t} 클래스별(3-class)", "", f"```json\n{json.dumps(c, ensure_ascii=False)}\n```"]
    return "\n".join(lines) + "\n"


def _jsonable(x):
    if isinstance(x, (pd.Timestamp, date, datetime)):
        return x.isoformat()
    return str(x)


def write_report(ev: Evaluation, settings, runs_root: Path | None = None, *, model_id: str | None = None) -> Path:
    """runs/{run_id}/ ml_compare.md · summary.json · oos_predictions.csv."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    spec_id = ev.spec.id if ev.spec else "no-spec"
    root = Path(runs_root) if runs_root else BASE_DIR / "runs"
    out = root / f"{stamp}-ml-{spec_id}-{ev.panel.data_hash()[:6]}"
    n = 1
    while out.exists():
        n += 1
        out = root / f"{stamp}-ml-{spec_id}-{ev.panel.data_hash()[:6]}-{n}"
    out.mkdir(parents=True)
    summary = summary_dict(ev, settings, model_id=model_id)
    summary["run_id"] = out.name
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_jsonable) + "\n")
    ev.preds.assign(date=ev.preds["date"].dt.date, label_end=ev.preds["label_end"].dt.date).to_csv(
        out / "oos_predictions.csv", index=False
    )
    (out / "ml_compare.md").write_text(render_markdown(summary), encoding="utf-8")
    return out


def summary_dict(ev: Evaluation, settings, *, model_id: str | None = None) -> dict:
    cfg = ev.cfg
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_id": model_id,
        "spec": None
        if ev.spec is None
        else {"id": ev.spec.id, "version": ev.spec.version, "checksum": ev.spec.compute_checksum()},
        "market_data_source": settings.market_data_source,
        "data_hash": ev.panel.data_hash(),
        "symbols": ev.symbols,
        "config": cfg.to_dict(),
        "config_hash": cfg.hash(),
        "periods_hash": periods_hash(cfg.periods),
        "code_checksum": registry.code_checksum(),
        "folds": [f.to_dict() for f in ev.folds],
        "evaluation": ev.ev,
        "compare": None
        if ev.compare is None
        else {
            "start": ev.compare.start.isoformat(),
            "end": ev.compare.end.isoformat(),
            "symbols": ev.compare.symbols,
            "metrics": ev.compare.metrics(),
            "notes": ev.compare.notes,
            "warnings": next(iter(ev.compare.results.values())).warnings,
        },
        "verdict": ev.verdict,
        "notes": ev.notes,
    }


def _p(x, digits=2) -> str:
    return "-" if x is None else f"{float(x) * 100:+.{digits}f}%"


def _n(x, digits=4) -> str:
    return "-" if x is None else f"{float(x):.{digits}f}"


def model_label(cfg: dict) -> str:
    if cfg.get("model_type", "ridge") == "lgbm":
        return f"LightGBM({(cfg.get('lgbm') or {}).get('objective', 'regression')})"
    return f"Ridge(alpha={cfg['ridge_alpha']})"


def render_markdown(s: dict) -> str:
    cfg = s["config"]
    ic = s["evaluation"]["ic"]
    q = s["evaluation"]["quantile"]
    lines = [
        f"# ML on/off 비교 — {s['spec']['id'] + ' v' + str(s['spec']['version']) if s['spec'] else '스펙 없음'}",
        "",
        f"- 생성: {s['created_at']} / 시세: {s['market_data_source']} / 데이터 해시 `{s['data_hash']}` / 코드 `{s['code_checksum']}`",
        f"- 모델: {model_label(cfg)} {cfg['mode']}, 피처 {len(cfg['features'])}개 "
        f"({', '.join(cfg['features'])}), 라벨 h={cfg['horizon']}거래일 수익률",
        f"- 워크포워드: 확장 창, 검증 {cfg['test_months']}개월 단위, purge {cfg['purge']} + embargo {cfg['embargo']} 거래일",
        f"- 구간(해시 `{s['periods_hash']}`): 개발 {cfg['periods']['development']['start']}~{cfg['periods']['development']['end']}"
        f" / 검증 {cfg['periods']['validation']['start']}~{cfg['periods']['validation']['end']}"
        f" / 최종 평가 {cfg['periods']['final_evaluation']['start']}~{cfg['periods']['final_evaluation']['end']} (봉인 — 이 리포트는 쓰지 않음)",
        f"- 종목 {len(s['symbols'])}개" + (f" / 모델 `{s['model_id']}`" if s.get("model_id") else ""),
        "",
        "## 1. 표본 외 IC (워크포워드 이어 붙임)",
        "",
        "| 지표 | 값 |",
        "|---|---:|",
        f"| IC 평균(스피어만, 날짜별) | {_n(ic['ic_mean'])} |",
        f"| IC 표준편차 | {_n(ic.get('ic_std'))} |",
        f"| IC 양수 비율 | {_n(ic['ic_positive_ratio'], 3)} |",
        f"| t값(날짜별, 겹침 있음 → 부풀려짐) | {_n(ic['t_stat'], 2)} |",
        f"| t값(h일 간격, 겹침 없음, n={ic.get('nonoverlap_days', '-')}) | {_n(ic.get('t_stat_nonoverlap'), 2)} |",
        f"| IC 계산일 | {ic['days']} |",
        f"| 상위−하위 {q.get('quantiles', cfg['quantiles'])}분위 {cfg['horizon']}일 수익 차이(평균) | {_p(q['spread_mean'], 3)} |",
        f"| 상위 분위 평균 / 하위 분위 평균 | {_p(q['top_mean'], 3)} / {_p(q['bottom_mean'], 3)} |",
        f"| 분위 차이 양수 비율 | {_n(q['spread_positive_ratio'], 3)} |",
        "",
        "### fold 별",
        "",
        "| fold | 학습 | 검증 | 간격(거래일) | 학습 행 | 검증 행 | IC 평균 | IC>0 |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    by_fold = s["evaluation"]["by_fold"]
    for f in s["folds"]:
        b = by_fold.get(f["index"]) or by_fold.get(str(f["index"])) or {}
        lines.append(
            f"| {f['index']} | {f['train_start']}~{f['train_end']} | {f['test_start']}~{f['test_end']} | {f['gap_days']} | "
            f"{f['n_train']:,} | {f['n_test']:,} | {_n(b.get('ic_mean'))} | {_n(b.get('ic_positive_ratio'), 3)} |"
            + (f" 건너뜀: {f['skipped']}" if f.get("skipped") else "")
        )
    lines += ["", "## 2. 같은 규칙 ML off / rank / weight 표본 외 백테스트", ""]
    c = s["compare"]
    if c is None:
        lines.append("스펙이 없어 비교 백테스트를 하지 않았습니다.")
    else:
        lines += [
            f"구간 {c['start']} ~ {c['end']}, {len(c['symbols'])}종목, 다음 거래일 시가 체결, 비용 config/costs.json.",
            "",
            "| 방식 | 최종 자산 | 총수익 | CAGR | MDD | 샤프 | 거래 | 승률 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        names = {
            "off": "off(규칙만)",
            "rank": "rank(ML 순위)",
            "weight": "weight(ML 수량 가중)",
            "buy_and_hold": "B&H(기준선)",
        }
        for k, m in c["metrics"].items():
            lines.append(
                f"| {names.get(k, k)} | {float(m['final_equity']):,.0f} | {_p(m['total_return'])} | {_p(m['cagr'])} | "
                f"{_p(m['mdd'])} | {_n(m['sharpe'], 2)} | {m['trades'] if m['trades'] is not None else '-'} | "
                f"{'-' if m['win_rate'] is None else format(float(m['win_rate']) * 100, '.1f') + '%'} |"
            )
        for n in [*c["notes"], *c["warnings"]]:
            lines.append(f"- {n}")
    v = s["verdict"]
    lines += [
        "",
        f"## 3. 채택 판정 (PRD F-M5): **{'채택' if v['adopted'] else '불채택 — 시스템은 규칙만(ML off)으로 돈다'}**",
        "",
        "| 기준 | 값 | 기준값 | 판정 |",
        "|---|---:|---:|---|",
    ]
    for ch in v["checks"]:
        lines.append(f"| {ch['name']} | {_n(ch['value'])} | {ch['threshold']} | {'통과' if ch['ok'] else '불합격'} |")
    if s["notes"]:
        lines += ["", "## 메모", "", *[f"- {n}" for n in s["notes"]]]
    return "\n".join(lines) + "\n"


# ── train / final-eval / 사이클 점수 ──────────────────────────────────────
def train_and_register(
    ev: Evaluation,
    settings,
    *,
    model_id: str | None = None,
    models_root: Path | None = None,
    report_dir: Path | None = None,
) -> tuple[str, Path, dict]:
    model, info = fit_final(ev)
    model_id = model_id or registry.new_model_id(ev.cfg.model_type)
    meta = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "type": ev.cfg.model_type,
        "early_stop": getattr(model, "early_stop", None) or None,
        "mode": ev.cfg.mode,
        "features": ev.cfg.features,
        "horizon": ev.cfg.horizon,
        **info,
        "universe": ev.symbols,
        "market_data_source": settings.market_data_source,
        "data_hash": ev.panel.data_hash(),
        "config_hash": ev.cfg.hash(),
        "periods": ev.cfg.periods,
        "periods_hash": periods_hash(ev.cfg.periods),
        "code_checksum": registry.code_checksum(),
        "validation": {
            "ic": ev.ev["ic"],
            "quantile": ev.ev["quantile"],
            "folds": [f.to_dict() for f in ev.folds],
            "compare": None if ev.compare is None else ev.compare.metrics(),
            "compare_period": None
            if ev.compare is None
            else {"start": ev.compare.start.isoformat(), "end": ev.compare.end.isoformat()},
            "spec": None if ev.spec is None else f"{ev.spec.id}@{ev.spec.version}#{ev.spec.compute_checksum()}",
        },
        "verdict": ev.verdict,
        "adopted": bool(ev.verdict["adopted"]),
        "report": str(report_dir.relative_to(BASE_DIR))
        if report_dir and report_dir.is_relative_to(BASE_DIR)
        else (str(report_dir) if report_dir else None),
    }
    path = registry.save_model(model_id, model, meta, models_root)
    return model_id, path, meta


def final_evaluation(
    settings,
    cfg: MlConfig,
    model_id: str,
    *,
    inputs: tuple[PricePanel, KrxCalendar, list[str]] | None = None,
    models_root: Path | None = None,
    cache_hours: float | None = None,
) -> dict:
    """최종 평가 구간에서 저장된 모델의 IC·분위 차이. 기록은 호출자(CLI)가 events 에 남긴다."""
    model, meta = registry.load_model(model_id, models_root)
    if meta.get("periods_hash") != periods_hash(cfg.periods):
        raise ValueError(
            "모델의 구간 해시가 현재 config/ml.json 과 다릅니다 — 경계가 바뀐 설정으로 최종 평가하지 않습니다."
        )
    symbols = list(meta.get("universe") or universe_symbols())
    panel, _cal, notes = inputs or load_ml_panel(settings, symbols, cfg, cache_hours=cache_hours)
    data = build_dataset(panel, cfg, include_final=True)
    fs, fe = cfg.period("final_evaluation")
    rows = data.loc[(data["date"] >= fs) & (data["date"] <= fe)].copy()
    if rows.empty:
        raise ValueError("최종 평가 구간에 자료가 없습니다.")
    rows["pred"] = model.predict(rows)
    ev = evaluate(rows, cfg.horizon, cfg.quantiles, cfg.min_cross_section)
    return {
        "model_id": model_id,
        "period": {"start": fs.date().isoformat(), "end": fe.date().isoformat()},
        "data_end": rows["date"].max().date().isoformat(),
        "data_hash": panel.data_hash(),
        "ic": ev["ic"],
        "quantile": ev["quantile"],
        "notes": notes,
    }


def latest_scores(model, panel: PricePanel, cfg: MlConfig) -> tuple[dict[str, dict], str | None]:
    """운영 사이클용: 패널 마지막 날짜의 종목별 {pred, score(0~1), rank, shap_top …}. 그날 자료가 없는 종목은 빠진다."""
    data = panel_dataset(panel, model.features, cfg.horizon)
    last = data["date"].max()
    raw = data.loc[data["date"] == last]
    rows = prepare(raw, model.features, model.mode, model.clip, cfg.min_cross_section)
    rows = rows.assign(pred=model.predict(rows))
    rows["score"] = to_scores(rows)
    rows = rows.dropna(subset=["pred"]).sort_values("pred", ascending=False, kind="stable")
    why = xai.explain(model, rows, raw)
    out = {}
    for i, r in enumerate(rows.itertuples(index=False), start=1):
        out[r.symbol] = {"pred": round(float(r.pred), 6), "score": round(float(r.score), 6), "rank": i, "of": len(rows)}
        out[r.symbol].update(why.get(r.symbol) or {})
    return out, None if pd.isna(last) else last.date().isoformat()
