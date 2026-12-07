"""M5 ML — LightGBM·early stopping 격리·TreeSHAP/선형 기여 가법성·모델 선택·사이클 로그 shap_top. 네트워크 없음."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import test_ml as M
from test_ml import CFG, INPUTS, PANEL, SETTINGS, SYMBOLS, _spec

from qts.ml import registry, xai
from qts.ml.features import FEATURES, panel_dataset
from qts.ml.model import RidgeModel, prepare
from qts.ml.models import LgbmModel, make_model
from qts.ml.pipeline import (
    MlConfig,
    build_dataset,
    choose_model,
    compare_models,
    latest_scores,
    walk_forward,
    write_model_comparison,
)
from qts.ml.walkforward import run_walkforward
from qts.store.jsonschema_lite import validate

FAST = {**CFG.lgbm, "max_rounds": 40, "early_stopping_rounds": 10}
LCFG = replace(CFG, model_type="lgbm", lgbm=FAST)
SCHEMA = json.loads((Path(__file__).resolve().parent.parent / "docs/schema/cycle_log.schema.json").read_text("utf-8"))


@pytest.fixture(scope="module")
def data():
    return build_dataset(PANEL, CFG)


@pytest.fixture(scope="module")
def train(data):
    """실제로 나무가 자라도록 신호를 조금 심은 학습 행."""
    rows = RidgeModel.trainable(data, CFG.features).copy()
    rows["target"] = rows["target"] + 0.02 * np.tanh(rows["ret_20"]) * (rows["vol20"] > 0)
    return rows


def _models(train):
    return {
        "ridge": RidgeModel(CFG.features, CFG.ridge_alpha).fit(train),
        "ridge-per-symbol": RidgeModel(CFG.features, CFG.ridge_alpha, "per_symbol").fit(train),
        "regression": LgbmModel(CFG.features, FAST).fit(train),
        "multiclass": LgbmModel(CFG.features, {**FAST, "objective": "multiclass"}).fit(train),
    }


@pytest.fixture(scope="module")
def models(train):
    return _models(train)


# ── 완료 기준: SHAP 합 + 기저값 = 예측 ─────────────────────────────────────
@pytest.mark.parametrize("name", ["ridge", "ridge-per-symbol", "regression", "multiclass"])
def test_contributions_plus_base_equal_prediction(models, train, name):
    m, rows = models[name], train.tail(300)
    contrib, base = m.contributions(rows)
    pred = m.predict(rows)
    assert pred.std() > 0 and contrib.abs().to_numpy().max() > 0  # 상수 예측이면 검사가 무의미하다
    np.testing.assert_allclose(contrib.sum(axis=1) + base, pred, atol=1e-6, rtol=0)


def test_nan_feature_gives_no_prediction_or_contribution(models, train):
    rows = train.tail(3).copy()
    rows.iloc[0, rows.columns.get_loc("rsi14")] = np.nan
    for m in models.values():
        contrib, base = m.contributions(rows)
        assert m.predict(rows).isna().tolist() == [True, False, False]
        assert contrib.iloc[0].isna().all() and np.isnan(base.iloc[0])


# ── 완료 기준: Ridge 도 같은 출력 형식 ─────────────────────────────────────
def test_explain_has_same_format_for_every_model(models):
    raw = panel_dataset(PANEL, CFG.features, CFG.horizon)
    raw = raw.loc[raw["date"] == raw["date"].max()]
    for name in ("ridge", "regression", "multiclass"):
        m = models[name]
        rows = prepare(raw, m.features, m.mode, m.clip, CFG.min_cross_section)
        out = xai.explain(m, rows, raw)
        assert set(out) == set(SYMBOLS)
        contrib, _ = m.contributions(rows)
        for symbol, e in out.items():
            idx = rows.index[rows["symbol"] == symbol][0]
            assert e["shap_method"] == ("linear" if name == "ridge" else "treeshap")
            assert len(e["shap_top"]) == 5
            sizes = [abs(r[1]) for r in e["shap_top"]]
            assert sizes == sorted(sizes, reverse=True)
            assert sizes[0] == pytest.approx(contrib.loc[idx].abs().max(), abs=1e-7)
            for feature, value, label, rawvalue, text in e["shap_top"]:
                assert feature in CFG.features and isinstance(value, float) and label == xai.FEATURE_META[feature][0]
                assert rawvalue == pytest.approx(raw.at[idx, feature], abs=1e-6)  # z-score 가 아니라 원래 값
                assert label in text and ("높임" in text or "낮춤" in text or "영향 없음" in text)


def test_every_feature_has_korean_meta():
    assert set(xai.FEATURE_META) == set(FEATURES)


# ── 완료 기준: early stopping 이 검증 구간을 쓰지 않음 ───────────────────────
def _walk(data):
    made = []

    def factory():
        made.append(LgbmModel(CFG.features, FAST))
        return made[-1]

    _preds, folds = run_walkforward(
        data, features=CFG.features, periods=CFG.periods, horizon=CFG.horizon, purge=CFG.purge, embargo=CFG.embargo,
        test_months=CFG.test_months, alpha=0, mode="pooled", model_factory=factory,
    )  # fmt: skip
    return made, folds


def test_early_stopping_window_is_inside_training_window(data):
    _made, folds = _walk(data)
    assert len(folds) >= 7
    for f in folds:
        es = f.early_stop
        assert es["fit_until"] < es["valid_start"] <= es["valid_end"] == f.train_end < f.test_start
        assert es["valid_label_end"] < f.test_start  # 정지 판단에 쓴 라벨도 검증 구간에 닿지 않는다


def test_changing_validation_block_does_not_change_model(data):
    made, folds = _walk(data)
    t0 = pd.Timestamp(folds[0].test_start)
    broken = data.copy()
    late = broken["date"] >= t0
    broken.loc[late, ["target", "label"]] = 99.0
    broken.loc[late, CFG.features] *= -7
    made2, _ = _walk(broken)
    assert made2[0].to_dict() == made[0].to_dict()
    assert made2[-1].to_dict() != made[-1].to_dict()  # 뒤 fold 는 그 행이 학습 창에 들어가므로 바뀐다(검사가 살아 있음)


def test_inner_split_purges_overlapping_labels(train):
    m = LgbmModel(CFG.features, FAST)
    inner, valid = m.inner_split(train)
    assert inner["label_end"].max() < valid["date"].min()
    dates = train["date"].nunique()
    assert valid["date"].nunique() == round(dates * FAST["early_stopping_fraction"])


# ── 재현성·저장 ──────────────────────────────────────────────────────────
def test_same_seed_same_model_and_registry_roundtrip(models, train, tmp_path):
    for name in ("regression", "multiclass"):
        again = _models(train)[name]
        assert again.to_dict() == models[name].to_dict()
        registry.save_model(name, again, {"created_at": "2026-12-07"}, tmp_path)
        loaded, _ = registry.load_model(name, tmp_path)
        pd.testing.assert_series_equal(loaded.predict(train.tail(50)), again.predict(train.tail(50)))


def test_lgbm_config_is_checked():
    with pytest.raises(ValueError, match="알 수 없는"):
        LgbmModel(CFG.features, {"num_leafs": 3})
    with pytest.raises(ValueError, match="pooled"):
        LgbmModel(CFG.features, mode="per_symbol")
    with pytest.raises(ValueError, match="model_type"):
        replace(CFG, model_type="xgb")
    assert isinstance(make_model(MlConfig.load(model_type="lgbm")), LgbmModel)


def test_multiclass_reports_precision_against_always_up(data):
    cfg = replace(LCFG, lgbm={**FAST, "objective": "multiclass"})
    preds, _ = walk_forward(data, cfg)
    from qts.ml.evaluate import evaluate

    c = evaluate(preds)["classes"]
    assert set(c["classes"]) == {"down", "flat", "up"} and 0 < c["always_up_precision"] < 1
    assert sum(x["actual"] for x in c["classes"].values()) == c["rows"] == preds["label"].notna().sum()


# ── 모델 비교·채택 ───────────────────────────────────────────────────────
def _ev(ic, adopted):
    return SimpleNamespace(ev={"ic": {"ic_mean": ic}}, verdict={"adopted": adopted})


def test_choose_model_prefers_higher_ic_among_adopted():
    assert choose_model({"ridge": _ev(0.03, True), "lgbm": _ev(0.05, True)}) == ("lgbm", "lgbm")
    assert choose_model({"ridge": _ev(0.03, True), "lgbm": _ev(0.05, False)}) == ("ridge", "lgbm")
    assert choose_model({"ridge": _ev(0.01, False), "lgbm": _ev(None, False)}) == (None, "ridge")


def test_compare_report_uses_same_data_for_both(tmp_path):
    evs = compare_models(SETTINGS, LCFG, _spec(), inputs=INPUTS)
    out = write_model_comparison(evs, SETTINGS, tmp_path)
    text = (out / "model_compare.md").read_text(encoding="utf-8")
    for word in ("Ridge(alpha=10.0)", "LightGBM(regression)", "표본 외 IC", "채택 판정", "샤프"):
        assert word in text
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))["models"]
    assert s["ridge"]["data_hash"] == s["lgbm"]["data_hash"]
    a, b = s["ridge"]["compare"]["metrics"], s["lgbm"]["compare"]["metrics"]
    assert a["off"] == b["off"] and a["rank"] != b["rank"]
    pd.testing.assert_frame_equal(evs["ridge"].preds[["date", "symbol", "label"]], evs["lgbm"].preds[["date", "symbol", "label"]])  # fmt: skip


# ── 완료 기준: 사이클 로그 shap_top ────────────────────────────────────────
@pytest.mark.parametrize("kind", ["linear", "treeshap"])
def test_cycle_log_stores_shap_top(tmp_path, monkeypatch, models, kind):
    if kind == "treeshap":

        def save(root, model_id, adopted, created):
            meta = {"created_at": created, "adopted": adopted, "trained_until": "2025-11-21", "features": CFG.features}
            registry.save_model(model_id, models["regression"], meta, root)

        monkeypatch.setattr(M, "_save_model", save)
    log, _ = M._cycle(tmp_path, monkeypatch, {"enabled": True, "use": "rank"}, adopted=True)
    payload = json.loads(json.dumps(log, ensure_ascii=False, default=str))
    validate(payload, SCHEMA)
    assert payload["schema_version"] == 2
    with_ml = [c for c in payload["candidates"] if c["ml"]["score"] is not None]
    assert len(with_ml) == len(SYMBOLS)
    assert all(len(c["ml"]["shap_top"]) == 5 and c["ml"]["shap_method"] == kind for c in with_ml)
    # v1 로그(shap 없음)도 같은 스키마를 통과한다
    for c in payload["candidates"]:
        for k in ("shap_top", "shap_base", "shap_method"):
            c["ml"].pop(k)
        if c["sizing"]:
            c["sizing"] = {"budget_qty": 1, "atr_rule": None, "final": 1}
    payload["schema_version"] = 1
    validate(payload, SCHEMA)
    payload["candidates"][0]["ml"]["shap_top"] = [["ret_1", 0.1]]
    with pytest.raises(ValueError):
        validate(payload, SCHEMA)


def test_latest_scores_explanation_matches_prediction(models):
    scores, _ = latest_scores(models["regression"], PANEL, LCFG)
    assert all(len(v["shap_top"]) == 5 and v["shap_base"] is not None for v in scores.values())


def test_cycle_warns_when_model_was_judged_on_another_spec(tmp_path, monkeypatch):
    def save(root, model_id, adopted, created):
        data = build_dataset(PANEL, CFG)
        m = RidgeModel(CFG.features, CFG.ridge_alpha).fit(RidgeModel.trainable(data, CFG.features))
        registry.save_model(model_id, m, {"created_at": created, "adopted": adopted, "validation": {"spec": "other@1#x"}}, root)  # fmt: skip

    monkeypatch.setattr(M, "_save_model", save)
    log, _ = M._cycle(tmp_path, monkeypatch, {"enabled": True, "use": "rank"}, adopted=True)
    assert any("other" in w for w in log["settings"]["strategy"]["ml"]["warnings"])
