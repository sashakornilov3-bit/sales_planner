from __future__ import annotations

"""Диагностика/фикс дрейфа уровня: detrend-target (ratio to trend) по фолдам."""

import json
import math
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from ml.evaluate import bias, wape
from storage import write_json_atomic, write_text_atomic


def _load_run(run_id: str) -> dict[str, Any]:
    model_dir = Path(f"data/models/{run_id}")
    pred = pd.read_parquet(model_dir / "fold_predictions.parquet")
    features = pd.read_parquet(model_dir / "features.parquet")
    folds = json.loads((model_dir / "folds.json").read_text())["folds"]
    meta = json.loads((model_dir / "metadata.json").read_text())
    snap = yaml.safe_load((model_dir / "config_snapshot.yaml").read_text())
    return {"pred": pred, "features": features, "folds": folds, "meta": meta, "snap": snap, "model_dir": model_dir}


def _weekly_total(df: pd.DataFrame, date_col: str = "Дата", y_col: str = "y") -> pd.Series:
    d = pd.to_datetime(df[date_col])
    week = (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.normalize()
    return df.assign(_week=week).groupby("_week")[y_col].sum().sort_index()


def _fit_trend(train_weekly: pd.Series) -> dict[str, float]:
    """Линейный тренд по недельным тоталам: y = a + b*t."""
    y = train_weekly.to_numpy(dtype=float)
    t = np.arange(len(y), dtype=float)
    if len(y) < 2:
        return {"a": float(y.mean()) if len(y) else 0.0, "b": 0.0, "mean": float(y.mean()) if len(y) else 0.0}
    # least squares
    t_mean = t.mean()
    y_mean = y.mean()
    denom = ((t - t_mean) ** 2).sum()
    b = float(((t - t_mean) * (y - y_mean)).sum() / denom) if denom else 0.0
    a = float(y_mean - b * t_mean)
    return {"a": a, "b": b, "mean": float(y_mean), "n_weeks": int(len(y))}


def _trend_value(trend: dict[str, float], week_index: int) -> float:
    val = trend["a"] + trend["b"] * float(week_index)
    # не даём тренду схлопнуться в ноль/отрицательное
    floor = max(1.0, 0.1 * max(trend["mean"], 1.0))
    return float(max(val, floor))


def _week_index(week: pd.Timestamp, anchor: pd.Timestamp) -> int:
    return int(round((week - anchor) / pd.Timedelta(days=7)))


def _add_trend_factor(df: pd.DataFrame, trend: dict[str, float], anchor: pd.Timestamp, train_mean: float) -> pd.Series:
    d = pd.to_datetime(df["Дата"])
    week = (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.normalize()
    idx = ((week - anchor) / pd.Timedelta(days=7)).round().astype(int)
    # factor = trend_week / train_mean, so mean factor in train around 1
    base = max(train_mean, 1.0)
    factors = idx.map(lambda i: _trend_value(trend, int(i)) / base)
    return factors.astype(float)


def _lgb_predict(Xtr, ytr, Xte, cat_cols, params, num_boost_round, objective="regression_l1", extra=None):
    p = dict(params)
    p["objective"] = objective
    p.pop("n_estimators", None)
    if extra:
        p.update(extra)
    dtr = lgb.Dataset(Xtr, label=ytr, categorical_feature=cat_cols, free_raw_data=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = lgb.train(p, dtr, num_boost_round=num_boost_round)
    return model.predict(Xte)


def _bootstrap_ci_delta(actual: np.ndarray, base: np.ndarray, new: np.ndarray, n: int = 1000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    nobs = len(actual)
    deltas = []
    for _ in range(n):
        idx = rng.integers(0, nobs, nobs)
        a, b, nw = actual[idx], base[idx], new[idx]
        deltas.append(wape(a, b) - wape(a, nw))  # positive = improvement
    deltas = np.array(deltas, dtype=float)
    return {
        "mean": float(np.mean(deltas)),
        "p025": float(np.quantile(deltas, 0.025)),
        "p975": float(np.quantile(deltas, 0.975)),
    }


def run_trend_fix(run_id: str = "94046e52179a") -> dict[str, Any]:
    ctx = _load_run(run_id)
    pred, features, folds, meta, snap = ctx["pred"], ctx["features"], ctx["folds"], ctx["meta"], ctx["snap"]
    feature_cols = list(meta["feature_columns"])
    cat_cols = [c for c in meta.get("categorical_features", []) if c in feature_cols]
    for c in cat_cols:
        if c in features.columns:
            features[c] = features[c].astype("category")
    params_base = dict(snap.get("model", {}).get("params", {}))
    base = {
        "learning_rate": float(params_base.get("learning_rate", 0.02)),
        "num_leaves": int(params_base.get("num_leaves", 31)),
        "min_child_samples": int(params_base.get("min_child_samples", 10)),
        "subsample": float(params_base.get("subsample", 0.8)),
        "colsample_bytree": float(params_base.get("colsample_bytree", 0.8)),
        "seed": 42,
        "num_threads": 1,
        "verbosity": -1,
        "force_row_wise": True,
        "deterministic": True,
    }
    num_boost_round = int(params_base.get("n_estimators", 600))

    keys = ["Клиент", "Номенклатура", "Адрес доставки"]
    pred_key = [*keys, "Дата", "fold"]
    pred_small = pred[pred_key + ["y_true_nonpromo", "y_pred_nonpromo_raw"]].copy()
    pred_small["Дата"] = pd.to_datetime(pred_small["Дата"])
    features["Дата"] = pd.to_datetime(features["Дата"])

    all_rows = []
    fold_reports = []
    for fold_info in folds:
        fold = fold_info["fold"]
        train_start = pd.Timestamp(fold_info["train_start"])
        train_end = pd.Timestamp(fold_info["train_end"])
        test_start = pd.Timestamp(fold_info["test_start"])
        test_end = pd.Timestamp(fold_info["test_end"])
        tr = features[(features["Дата"] >= train_start) & (features["Дата"] <= train_end)].copy()
        te = features[(features["Дата"] >= test_start) & (features["Дата"] <= test_end)].copy()
        if "is_censored" in tr.columns:
            tr = tr[~tr["is_censored"].astype(bool)].copy()

        weekly = _weekly_total(tr, "Дата", "y")
        anchor = weekly.index.min() if len(weekly) else train_start
        trend = _fit_trend(weekly)
        train_mean = float(weekly.mean()) if len(weekly) else 1.0

        tr_factor = _add_trend_factor(tr, trend, anchor, train_mean)
        te_factor = _add_trend_factor(te, trend, anchor, train_mean)
        # detrended target
        ytr = tr["y"].astype(float)
        ytr_det = (ytr / tr_factor.clip(lower=0.1)).astype(float)
        Xtr = tr[feature_cols]
        Xte = te[feature_cols]

        test_rows = pred_small[pred_small["fold"] == fold].copy()
        te_key = te[[*keys, "Дата"]].copy()
        te_key["_row"] = np.arange(len(te_key))
        merged = test_rows.merge(te_key, on=[*keys, "Дата"], how="left")
        matched = merged["_row"].notna()
        idx = merged.loc[matched, "_row"].astype(int).to_numpy()

        # baseline retrain (control) to avoid comparing against stored model with tiny drift from codepath
        p_base = np.full(len(test_rows), np.nan)
        p_det = np.full(len(test_rows), np.nan)
        if len(idx):
            p_base[matched.to_numpy()] = _lgb_predict(Xtr, ytr, Xte.iloc[idx], cat_cols, base, num_boost_round, "regression_l1")
            raw_ratio = _lgb_predict(Xtr, ytr_det, Xte.iloc[idx], cat_cols, base, num_boost_round, "regression_l1")
            p_det[matched.to_numpy()] = np.clip(raw_ratio, 0, None) * te_factor.iloc[idx].to_numpy(dtype=float)

        out = test_rows.copy()
        out["pred_baseline_l1"] = out["y_pred_nonpromo_raw"].astype(float)  # original stored
        out["pred_retrain_l1"] = p_base
        out["pred_detrend_l1"] = p_det
        out["trend_factor_test_mean"] = float(te_factor.iloc[idx].mean()) if len(idx) else math.nan
        out["trend_b"] = trend["b"]
        out["trend_mean"] = train_mean
        all_rows.append(out)

        y = out["y_true_nonpromo"].to_numpy(float)
        def rep(name, pp):
            m = np.isfinite(pp)
            yy, ppp = y[m], pp[m]
            return {
                "model": name,
                "sum_y": float(yy.sum()),
                "sum_pred": float(ppp.sum()),
                "F_over_A": float(ppp.sum() / yy.sum()) if yy.sum() else math.nan,
                "BIAS_pct": float((ppp.sum() - yy.sum()) / yy.sum() * 100) if yy.sum() else math.nan,
                "WAPE_pct": float(np.abs(yy - ppp).sum() / np.abs(yy).sum() * 100) if np.abs(yy).sum() else math.nan,
                "n": int(len(yy)),
            }
        base_m = rep("baseline_stored_l1", out["pred_baseline_l1"].to_numpy(float))
        retr_m = rep("retrain_l1_control", out["pred_retrain_l1"].to_numpy(float))
        det_m = rep("detrend_l1", out["pred_detrend_l1"].to_numpy(float))
        fold_reports.append({
            "fold": int(fold),
            "train_rows": int(len(tr)),
            "test_rows": int(len(out)),
            "trend": trend,
            "trend_factor_test_mean": out["trend_factor_test_mean"].iloc[0] if len(out) else None,
            "baseline_stored_l1": base_m,
            "retrain_l1_control": retr_m,
            "detrend_l1": det_m,
            "delta_wape_pp_vs_stored": base_m["WAPE_pct"] - det_m["WAPE_pct"],
            "delta_wape_pp_vs_retrain": retr_m["WAPE_pct"] - det_m["WAPE_pct"],
            "delta_bias_pp_vs_stored": det_m["BIAS_pct"] - base_m["BIAS_pct"],
        })

    diag = pd.concat(all_rows, ignore_index=True)
    y = diag["y_true_nonpromo"].to_numpy(float)
    stored = diag["pred_baseline_l1"].to_numpy(float)
    retrain = diag["pred_retrain_l1"].to_numpy(float)
    det = diag["pred_detrend_l1"].to_numpy(float)
    mask = np.isfinite(y) & np.isfinite(stored) & np.isfinite(retrain) & np.isfinite(det)
    y, stored, retrain, det = y[mask], stored[mask], retrain[mask], det[mask]
    A = float(y.sum())

    def overall(name, p):
        return {
            "name": name,
            "sum_y": A,
            "sum_pred": float(p.sum()),
            "F_over_A": float(p.sum()/A),
            "BIAS_pct": float((p.sum()-A)/A*100),
            "WAPE_pct": float(np.abs(y-p).sum()/np.abs(y).sum()*100),
        }

    # drift mass removed: compare bias change to fold1 reference
    f1 = next(f for f in fold_reports if f["fold"] == 1)
    f4 = next(f for f in fold_reports if f["fold"] == 4)
    drift_mass_total_pp = 11.2544  # reference from previous step
    # actual drift component in this run reference is overall minus fold1 = -23.7238 - (-12.4694) = -11.2544
    stored_overall_bias = overall("stored", stored)["BIAS_pct"]
    det_overall_bias = overall("detrend", det)["BIAS_pct"]
    stored_f1_bias = f1["baseline_stored_l1"]["BIAS_pct"]
    det_f1_bias = f1["detrend_l1"]["BIAS_pct"]
    stored_f4_bias = f4["baseline_stored_l1"]["BIAS_pct"]
    det_f4_bias = f4["detrend_l1"]["BIAS_pct"]
    # drift proxy as fold4-fold1 deterioration
    stored_drift_pp = stored_f4_bias - stored_f1_bias  # negative
    det_drift_pp = det_f4_bias - det_f1_bias
    drift_removed_pp = abs(stored_drift_pp) - abs(det_drift_pp)
    drift_removed_share = drift_removed_pp / abs(stored_drift_pp) if stored_drift_pp else math.nan

    ci_vs_stored = _bootstrap_ci_delta(y, stored, det, n=1000, seed=42)
    ci_vs_retrain = _bootstrap_ci_delta(y, retrain, det, n=1000, seed=42)

    result = {
        "run_id": run_id,
        "method": "detrend_target_ratio_to_linear_trend",
        "description": "y_ratio = y / trend_factor_train(week); train L1 on y_ratio; prediction = clip(ratio_hat,0)*trend_factor_test(week). Trend = linear fit on weekly totals in train.",
        "seed": 42,
        "bootstrap_n": 1000,
        "overall": {
            "stored_l1": overall("stored_l1", stored),
            "retrain_l1_control": overall("retrain_l1_control", retrain),
            "detrend_l1": overall("detrend_l1", det),
        },
        "folds": fold_reports,
        "drift": {
            "reference_drift_mass_pp": drift_mass_total_pp,
            "stored_fold1_bias_pct": stored_f1_bias,
            "stored_fold4_bias_pct": stored_f4_bias,
            "stored_fold4_minus_fold1_pp": stored_drift_pp,
            "detrend_fold1_bias_pct": det_f1_bias,
            "detrend_fold4_bias_pct": det_f4_bias,
            "detrend_fold4_minus_fold1_pp": det_drift_pp,
            "drift_removed_pp": drift_removed_pp,
            "drift_removed_share_of_stored_drift": drift_removed_share,
            "drift_removed_share_pct": drift_removed_share * 100,
        },
        "bootstrap_ci_wape_improvement_pp": {
            "vs_stored": {k: v * 100 for k, v in ci_vs_stored.items()},  # convert to pp
            "vs_retrain_control": {k: v * 100 for k, v in ci_vs_retrain.items()},
        },
        "acceptance_targets": {
            "F_over_A_range": [0.95, 1.05],
            "fold4_wape_must_decrease": True,
        },
        "checks": {
            "fold4_wape_decreased": f4["detrend_l1"]["WAPE_pct"] < f4["baseline_stored_l1"]["WAPE_pct"],
            "fold4_wape_delta_pp": f4["baseline_stored_l1"]["WAPE_pct"] - f4["detrend_l1"]["WAPE_pct"],
            "all_folds_F_over_A_in_0_95_1_05": all(0.95 <= f["detrend_l1"]["F_over_A"] <= 1.05 for f in fold_reports),
            "ci_vs_stored_excludes_zero": ci_vs_stored["p025"] > 0 or ci_vs_stored["p975"] < 0,
            "ci_vs_retrain_excludes_zero": ci_vs_retrain["p025"] > 0 or ci_vs_retrain["p975"] < 0,
        },
    }

    out_json = Path("reports/realized_gain.json")
    write_json_atomic(str(out_json), result)

    # markdown
    lines = []
    lines.append(f"# Trend/drift fix report — {run_id}")
    lines.append("")
    lines.append("## Метод")
    lines.append("")
    lines.append("- Базовая модель: сохранённый L1 (`regression_l1`) из run (control = retrain L1 на тех же признаках/фолдах).")
    lines.append("- Фикс дрейфа: detrend-target. На train считаем недельные тоталы и линейный тренд `trend(week)=a+b*t`; `factor=trend(week)/mean(train_totals)`. Обучаем L1 на `y_ratio = y / factor`; прогноз `ŷ = clip(ratio_hat,0) * factor_test`.")
    lines.append("- Оценка: те же 4 rolling-origin фолда, без изменения исходной модели/артефактов run.")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    o = result["overall"]
    lines.append("| Модель | Σy | Σŷ | F/A | BIAS % | WAPE % |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for k in ["stored_l1", "retrain_l1_control", "detrend_l1"]:
        r = o[k]
        lines.append(f"| {r['name']} | {r['sum_y']:.3f} | {r['sum_pred']:.3f} | {r['F_over_A']:.6f} | {r['BIAS_pct']:.4f}% | {r['WAPE_pct']:.4f}% |")
    lines.append("")
    lines.append("## По фолдам")
    lines.append("")
    lines.append("| Fold | F/A stored | BIAS stored | WAPE stored | F/A detrend | BIAS detrend | WAPE detrend | ΔWAPE pp | F/A в [0.95,1.05] |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for f in fold_reports:
        ok = "yes" if 0.95 <= f["detrend_l1"]["F_over_A"] <= 1.05 else "no"
        lines.append(f"| {f['fold']} | {f['baseline_stored_l1']['F_over_A']:.4f} | {f['baseline_stored_l1']['BIAS_pct']:.4f}% | {f['baseline_stored_l1']['WAPE_pct']:.4f}% | {f['detrend_l1']['F_over_A']:.4f} | {f['detrend_l1']['BIAS_pct']:.4f}% | {f['detrend_l1']['WAPE_pct']:.4f}% | {f['delta_wape_pp_vs_stored']:.4f} | {ok} |")
    lines.append("")
    lines.append("## Дрейфовая масса")
    lines.append("")
    d = result["drift"]
    lines.append(f"- Stored fold1 BIAS: {d['stored_fold1_bias_pct']:.4f}%")
    lines.append(f"- Stored fold4 BIAS: {d['stored_fold4_bias_pct']:.4f}%")
    lines.append(f"- Stored drift (fold4-fold1): {d['stored_fold4_minus_fold1_pp']:.4f} п.п.")
    lines.append(f"- Detrend fold1 BIAS: {d['detrend_fold1_bias_pct']:.4f}%")
    lines.append(f"- Detrend fold4 BIAS: {d['detrend_fold4_bias_pct']:.4f}%")
    lines.append(f"- Detrend drift (fold4-fold1): {d['detrend_fold4_minus_fold1_pp']:.4f} п.п.")
    lines.append(f"- Устранено дрейфовой массы: {d['drift_removed_pp']:.4f} п.п. из {abs(d['stored_fold4_minus_fold1_pp']):.4f} п.п. ({d['drift_removed_share_pct']:.2f}%).")
    lines.append(f"- Доля от эталонных ≈11.26 п.п. (overall-fold1): {d['drift_removed_pp']/11.2544*100:.2f}% (справочно).")
    lines.append("")
    lines.append("## Парный bootstrap CI (улучшение WAPE, п.п., B=1000, seed=42)")
    lines.append("")
    for name, ci in result["bootstrap_ci_wape_improvement_pp"].items():
        lines.append(f"- {name}: mean={ci['mean']:.4f} п.п., 95% CI [{ci['p025']:.4f}, {ci['p975']:.4f}]")
    lines.append("")
    lines.append("## DoD")
    lines.append("")
    lines.append(f"- Fold4 WAPE снизился: {'YES' if result['checks']['fold4_wape_decreased'] else 'NO'} (Δ={result['checks']['fold4_wape_delta_pp']:.4f} п.п.).")
    lines.append(f"- Все fold F/A в [0.95,1.05]: {'YES' if result['checks']['all_folds_F_over_A_in_0_95_1_05'] else 'NO'}.")
    lines.append(f"- CI (vs stored) не включает 0: {'YES' if result['checks']['ci_vs_stored_excludes_zero'] else 'NO'}.")
    lines.append("")
    write_text_atomic("reports/trend_fix_report.md", "\n".join(lines) + "\n")
    return result
