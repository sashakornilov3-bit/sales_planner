from __future__ import annotations

"""Диагностика "шума/пола" WAPE (M1/M2/M3) — локально, без изменения модели.

Все оценки помечаются как proxy/diagnostic. Результат НЕ является доказательством
достижимости/недостижимости KPI и не меняет метрику/порог.
"""

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ml.progress import ProgressCallback, report_progress
from storage import load_yaml_config, read_json, read_parquet, resolve_writable, write_json_atomic, write_text_atomic

KEYS = ["Клиент", "Номенклатура", "Адрес доставки"]


def _clean_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _wape(y: np.ndarray, yhat: np.ndarray) -> float:
    a = float(np.abs(y).sum())
    if a == 0:
        return math.nan
    return float(np.abs(y - yhat).sum() / a)


def _quantile_integral(row: pd.Series) -> float:
    # piecewise linear approx from q10/q50/q90
    q10 = float(row.get("y_lower_nonpromo", 0.0) or 0.0)
    q50 = float(row.get("y_pred_nonpromo", 0.0) or 0.0)
    q90 = float(row.get("y_upper_nonpromo", 0.0) or 0.0)
    # ensure order
    qs = sorted([(0.1, q10), (0.5, q50), (0.9, q90)], key=lambda x: x[0])
    # fallback to simple abs(y-q50) handled outside; here return E|Y-q50| approx
    # approximate via linear CDF between points and tails clamped
    points = [(0.0, qs[0][1])] + qs + [(1.0, qs[-1][1])]
    # compute integral of |x-q50| dF by numerical integration over segments
    # use expectation formula: E|Y-q50| = \int_0^{q50} F(t)dt + \int_{q50}^{inf} (1-F(t))dt
    # build monotone quantile function
    grid_p = np.array([p for p, _ in points], dtype=float)
    grid_q = np.array([q for _, q in points], dtype=float)
    # make monotone nondecreasing
    grid_q = np.maximum.accumulate(grid_q)
    # integrate over q grid
    # sample q densely
    q_min, q_max = float(grid_q.min()), float(grid_q.max())
    if not math.isfinite(q_min) or not math.isfinite(q_max):
        return float(abs(q50))
    if q_max <= q_min:
        return float(abs(q50 - q_min))
    q_grid = np.linspace(q_min, q_max, 512)
    # CDF approx by inverse linear interp
    cdf = np.interp(q_grid, grid_q, grid_p, left=0.0, right=1.0)
    # E|Y-q50| integral
    left = q_grid <= q50
    right = ~left
    loss = np.zeros_like(q_grid)
    loss[left] = cdf[left]
    loss[right] = 1.0 - cdf[right]
    trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    return float(trapz(loss, q_grid))


def _empirical_coverage(df: pd.DataFrame, alphas: list[float]) -> list[dict[str, Any]]:
    y = _clean_num(df["y_true_nonpromo"]).to_numpy(dtype=float)
    q50 = _clean_num(df.get("y_pred_nonpromo", df.get("y_pred_nonpromo_raw"))).to_numpy(dtype=float)
    q10 = _clean_num(df.get("y_lower_nonpromo")).to_numpy(dtype=float) if "y_lower_nonpromo" in df.columns else None
    q90 = _clean_num(df.get("y_upper_nonpromo")).to_numpy(dtype=float) if "y_upper_nonpromo" in df.columns else None
    rows = []
    for a in alphas:
        if abs(a - 0.5) < 1e-9:
            pred = q50
        elif abs(a - 0.1) < 1e-9 and q10 is not None:
            pred = q10
        elif abs(a - 0.9) < 1e-9 and q90 is not None:
            pred = q90
        else:
            continue
        mask = np.isfinite(y) & np.isfinite(pred)
        if not mask.any():
            rows.append({"alpha": a, "nominal": a, "empirical": math.nan, "n": 0})
            continue
        rows.append({"alpha": a, "nominal": a, "empirical": float((y[mask] <= pred[mask]).mean()), "n": int(mask.sum())})
    return rows


def _pit_values(df: pd.DataFrame) -> np.ndarray:
    # PIT based on linear interpolation between (0,q10),(0.5,q50),(0.9,q90),(1,q90)
    y = _clean_num(df["y_true_nonpromo"]).to_numpy(dtype=float)
    q10 = _clean_num(df.get("y_lower_nonpromo", pd.Series(np.zeros(len(df))))).to_numpy(dtype=float)
    q50 = _clean_num(df.get("y_pred_nonpromo", df.get("y_pred_nonpromo_raw"))).to_numpy(dtype=float)
    q90 = _clean_num(df.get("y_upper_nonpromo", pd.Series(np.zeros(len(df))))).to_numpy(dtype=float)
    pits = []
    for yi, a, b, c in zip(y, q10, q50, q90):
        if not all(math.isfinite(v) for v in (yi, a, b, c)):
            continue
        aa, bb, cc = sorted([a, b, c])  # not strictly correct but safe
        # use original order for known alphas
        a, b, c = float(a), float(b), float(c)
        # enforce monotone
        b = max(b, a)
        c = max(c, b)
        if yi <= a:
            pit = 0.1 * (yi / a) if a > 0 else 0.0
        elif yi <= b:
            pit = 0.1 + 0.4 * ((yi - a) / (b - a)) if b > a else 0.1
        elif yi <= c:
            pit = 0.5 + 0.4 * ((yi - b) / (c - b)) if c > b else 0.5
        else:
            # tail 0.9..1.0 with exponential-ish cap
            tail = (yi - c) / (c - b + 1e-9)
            pit = 0.9 + 0.1 * (1.0 - math.exp(-tail))
        pits.append(float(min(1.0, max(0.0, pit))))
    return np.array(pits, dtype=float)



def _m1_replica(cleaned: pd.DataFrame, pred: pd.DataFrame) -> dict[str, Any]:
    """Entity×ISO-week медиана по прошлым годам (lower-bound proxy)."""
    df = cleaned.copy()
    df["Дата"] = pd.to_datetime(df["Дата"])
    qty_col = "Отгружено шт" if "Отгружено шт" in df.columns else "Отгружено, шт"
    if qty_col not in df.columns:
        return {"status": "unavailable", "reason": f"no qty column {qty_col}", "type": "lower_bound_proxy"}
    for k in KEYS:
        if k in df.columns:
            df[k] = df[k].astype(str).str.strip()
    df[qty_col] = _clean_num(df[qty_col]).fillna(0.0)
    df["week"] = df["Дата"].dt.isocalendar().week.astype(int)
    df["year"] = df["Дата"].dt.isocalendar().year.astype(int)

    p = pred.copy()
    p["Дата"] = pd.to_datetime(p["Дата"])
    for k in KEYS:
        if k in p.columns:
            p[k] = p[k].astype(str).str.strip()
    p["week"] = p["Дата"].dt.isocalendar().week.astype(int)
    p["year"] = p["Дата"].dt.isocalendar().year.astype(int)

    use_keys = list(KEYS)
    pred_keys = set(map(tuple, p[KEYS].drop_duplicates().values.tolist()))
    clean_keys = set(map(tuple, df[KEYS].drop_duplicates().values.tolist()))
    if not (pred_keys & clean_keys):
        use_keys = ["Клиент", "Номенклатура"]
        pred_keys2 = set(map(tuple, p[use_keys].drop_duplicates().values.tolist()))
        clean_keys2 = set(map(tuple, df[use_keys].drop_duplicates().values.tolist()))
        if not (pred_keys2 & clean_keys2):
            return {"status": "unavailable", "reason": "нет пересечения сущностей между run и cleaned_fact", "type": "lower_bound_proxy"}

    hist = df.groupby(use_keys + ["week", "year"], as_index=False)[qty_col].sum()
    ent_years = hist.groupby(use_keys)["year"].nunique()
    eligible_entities = {tuple(x) for x in ent_years[ent_years >= 2].index.tolist()}
    hist_map: dict[tuple, list[tuple[int, float]]] = {}
    for keys_vals, g in hist.groupby(use_keys + ["week"]):
        hist_map[tuple(keys_vals)] = list(zip(g["year"].astype(int).tolist(), g[qty_col].astype(float).tolist()))

    preds = []
    actuals = []
    matched = 0
    eligible_rows = 0
    for row in p[use_keys + ["week", "year", "y_true_nonpromo"]].itertuples(index=False, name=None):
        *ent, wk, yr, yt = row
        key_ent = tuple(ent)
        if key_ent not in eligible_entities:
            continue
        eligible_rows += 1
        vals = [v for (yyr, v) in hist_map.get(tuple(ent) + (int(wk),), []) if int(yyr) < int(yr)]
        if not vals:
            continue
        matched += 1
        preds.append(float(np.median(vals)))
        actuals.append(float(yt))

    y_arr = np.array(actuals, dtype=float)
    p_arr = np.array(preds, dtype=float)
    if len(y_arr) == 0:
        return {"status": "insufficient_history", "reason": "нет совпавших строк с >=2 годами истории", "type": "lower_bound_proxy", "eligible_rows": eligible_rows, "matched_rows": matched, "grain": "+".join(use_keys)}
    nonzero_mask = y_arr != 0
    A = float(np.abs(y_arr).sum())
    A_nz = float(np.abs(y_arr[nonzero_mask]).sum()) if nonzero_mask.any() else 0.0
    err = float(np.abs(y_arr - p_arr).sum())
    err_nz = float(np.abs(y_arr[nonzero_mask] - p_arr[nonzero_mask]).sum()) if nonzero_mask.any() else 0.0
    dust = float(np.abs(p_arr[~nonzero_mask]).sum()) if (~nonzero_mask).any() else 0.0
    return {
        "status": "ok",
        "type": "lower_bound_proxy",
        "grain": "+".join(use_keys),
        "eligible_entities_ge_2y": int(len(eligible_entities)),
        "eligible_rows": int(eligible_rows),
        "matched_rows": int(matched),
        "coverage_pct": float(matched / eligible_rows * 100) if eligible_rows else math.nan,
        "sum_actual_matched": A,
        "sum_actual_nonzero_matched": A_nz,
        "wape_total_pct": float(err / A * 100) if A else math.nan,
        "wape_nonzero_component_pp": float(err_nz / A * 100) if A else math.nan,
        "dust_component_pp": float(dust / A * 100) if A else math.nan,
        "note": "Proxy нижней границы: медиана по той же ISO-неделе из прошлых лет (< test year), без leakage. Не покрывает все строки; не ошибка модели.",
    }

def run_noise_floor(
    *,
    run_id: str | None = None,
    config: str = "configs/model.yaml",
    progress: ProgressCallback = None,
) -> dict[str, Any]:
    cfg = load_yaml_config(config)
    paths = cfg.get("paths") or {}
    evals = paths.get("evaluations_dir", "data/evaluations")
    models = paths.get("models_dir", "data/models")
    if not run_id:
        # pick from registry latest? fallback: latest predictions in models
        from src import registry
        runs = registry.list_runs(db_relative="data/registry.sqlite", limit=50)
        run_id = None
        for r in runs:
            if (resolve_writable(f"{models}/{r['run_id']}/fold_predictions.parquet")).is_file():
                run_id = r["run_id"]
                break
        if not run_id:
            # fallback scan
            mdir = resolve_writable(models)
            cands = sorted([p.parent.name for p in mdir.glob("*/fold_predictions.parquet")], reverse=True)
            run_id = cands[0] if cands else None
    if not run_id:
        raise FileNotFoundError("Не найден run с fold_predictions.parquet")

    report_progress(progress, 10, "Загрузка данных run")
    model_dir = resolve_writable(f"{models}/{run_id}")
    pred_path = model_dir / "fold_predictions.parquet"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Нет fold_predictions: {pred_path}")
    pred = read_parquet(str(pred_path))
    pred["Дата"] = pd.to_datetime(pred["Дата"])

    # actual/pred columns
    y_col = "y_true_nonpromo" if "y_true_nonpromo" in pred.columns else "y_true"
    yhat_col = "y_pred_nonpromo_raw" if "y_pred_nonpromo_raw" in pred.columns else ("y_pred_nonpromo" if "y_pred_nonpromo" in pred.columns else "y_pred")
    pred = pred.copy()
    pred["y_true_nonpromo"] = _clean_num(pred[y_col]).fillna(0.0)
    pred["y_pred_nonpromo_raw"] = _clean_num(pred[yhat_col]).fillna(0.0)
    if "y_pred_nonpromo" not in pred.columns:
        pred["y_pred_nonpromo"] = pred["y_pred_nonpromo_raw"]
    else:
        pred["y_pred_nonpromo"] = _clean_num(pred["y_pred_nonpromo"]).fillna(pred["y_pred_nonpromo_raw"])
    for c in ["y_lower_nonpromo", "y_upper_nonpromo"]:
        if c in pred.columns:
            pred[c] = _clean_num(pred[c]).fillna(0.0)

    # algebraic floor
    y = pred["y_true_nonpromo"].to_numpy(float)
    yh = pred["y_pred_nonpromo_raw"].to_numpy(float)
    A = float(np.abs(y).sum())
    wape = float(np.abs(y - yh).sum() / A * 100) if A else math.nan
    bias = float((yh.sum() - y.sum()) / A * 100) if A else math.nan
    algebraic_floor = float(wape - abs(bias)) if A else math.nan
    dust_actual = float(np.abs(yh[y == 0]).sum() / A * 100) if A else math.nan

    report_progress(progress, 35, "M1: сезонная реплика-медиана")
    m1 = {"status": "unavailable", "reason": "cleaned_fact not found"}
    cleaned_path = resolve_writable(cfg["paths"].get("cleaned_fact", "data/cleaned_fact.parquet"))
    if cleaned_path.is_file():
        try:
            cleaned = read_parquet(str(cleaned_path))
            m1 = _m1_replica(cleaned, pred)
        except Exception as e:
            m1 = {"status": "error", "reason": str(e)}

    report_progress(progress, 65, "M2: квантили и покрытие")
    m2 = {"status": "unavailable"}
    has_quantiles = all(c in pred.columns for c in ["y_lower_nonpromo", "y_upper_nonpromo", "y_pred_nonpromo"])
    if has_quantiles:
        cov = _empirical_coverage(pred, [0.1, 0.5, 0.9])
        pits = _pit_values(pred)
        pit_hist = None
        if len(pits):
            hist, edges = np.histogram(pits, bins=10, range=(0, 1), density=False)
            pit_hist = {"bins": [float(x) for x in edges], "counts": [int(x) for x in hist]}
        realized_q50 = float(np.abs(y - pred["y_pred_nonpromo"].to_numpy(float)).sum() / A * 100) if A else math.nan
        m2 = {
            "status": "ok",
            "type": "quantile_diagnostic",
            "coverage": cov,
            "pit_histogram": pit_hist,
            "realized_q50_wape_pct": realized_q50,
            "dust_actual_pp": dust_actual,
            "note": "M2 (диагностика квантилей): показаны realized q50 и coverage/PIT. Интеграл E|Y-q50| не публикуется в MVP (требует надёжной калиброванной аппроксимации); см. reports/quantile_calibration.json/noise_floor_v3.json для полной версии. Proxy, не floor.",
        }
    else:
        m2 = {"status": "unavailable", "reason": "нет квантилей y_lower/y_upper/y_pred_nonpromo"}

    report_progress(progress, 85, "M3: контекст intermittency")
    # M3 simple: Tweedie median approximation as upper proxy (informational)
    mean_y = float(np.mean(y))
    var_y = float(np.var(y))
    zero_share = float(np.mean(y == 0))
    m3 = {
        "status": "ok",
        "type": "upper_bound_proxy",
        "zero_share_pct": zero_share * 100,
        "mean_y": mean_y,
        "var_y": var_y,
        "note": "M3 (Tweedie median) — верхняя proxy-оценка для strict median при intermittency; требует отдельной подгонки распределения. В этом отчёте фиксируем только входные факты (zero-share/mean/var); численный M3 берётся из noise_floor_v3.json если есть.",
    }
    # if existing v3 has m3 number, attach
    existing_v3 = model_dir / "noise_floor_v3.json"
    if not existing_v3.is_file():
        existing_v3 = resolve_writable(f"reports/{run_id}/noise_floor_v3.json")
    if existing_v3.is_file():
        try:
            old = read_json(str(existing_v3))
            m3["reference_m3_total_pct"] = ((old.get("m3") or {}).get("m3_tweedie") or {}).get("total_pct")
        except Exception:
            pass

    report = {
        "run_id": run_id,
        "config": config,
        "diagnostic_only": True,
        "metric_threshold_changed": False,
        "wape_pct": wape,
        "bias_pct": bias,
        "algebraic_floor_wape_minus_abs_bias_pct": algebraic_floor,
        "dust_actual_pp": dust_actual,
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "verdict": {
            "achievability_35pct": "NOT_PROVEN_EITHER_WAY",
            "text": "Не доказано достижимо и не доказано недостижимо. M1/M2/M3 — proxy; решение по KPI принимает человек.",
        },
    }

    out_json = resolve_writable(f"reports/{run_id}/noise_floor_v3.json")
    out_md = resolve_writable(f"reports/{run_id}/noise_floor_v3.md")
    # don't overwrite different content? use artifact_layout style via caller/registry; but keep simple: write json
    write_json_atomic(str(out_json), report)
    md = _render_md(report)
    write_text_atomic(str(out_md), md)
    # also copy to evaluations for dashboard convenience
    eval_copy = resolve_writable(f"{evals}/{run_id}_noise_floor_v3.json")
    write_json_atomic(str(eval_copy), report)

    report_progress(progress, 100, "Диагностика пола WAPE завершена")
    report["out_json"] = str(out_json)
    report["out_md"] = str(out_md)
    return report


def _render_md(r: dict[str, Any]) -> str:
    m1 = r.get("m1", {})
    m2 = r.get("m2", {})
    m3 = r.get("m3", {})
    lines = [
        f"# Диагностика шума/пола WAPE (proxy) — {r.get('run_id')}",
        "",
        "> Диагностический отчёт. Не меняет модель/метрику/порог. M1/M2/M3 — proxy.",
        "",
        f"- WAPE: {r.get('wape_pct', float('nan')):.4f}%",
        f"- BIAS: {r.get('bias_pct', float('nan')):.4f}%",
        f"- Алгебраический пол (WAPE-|BIAS|): {r.get('algebraic_floor_wape_minus_abs_bias_pct', float('nan')):.4f}%",
        f"- Dust actual: {r.get('dust_actual_pp', float('nan')):.4f} pp",
        "",
        "## M1 — сезонная реплика (lower-bound proxy)",
        f"- status: {m1.get('status')}",
        f"- total: {m1.get('wape_total_pct', float('nan')):.4f}% (nonzero {m1.get('wape_nonzero_component_pp', float('nan')):.4f} pp + dust {m1.get('dust_component_pp', float('nan')):.4f} pp)",
        f"- coverage: {m1.get('coverage_pct', float('nan')):.2f}% ({m1.get('matched_rows',0)}/{m1.get('eligible_rows',0)})",
        f"- note: {m1.get('note','')}",
        "",
        "## M2 — квантили (dispersion proxy, НЕ floor)",
        f"- status: {m2.get('status')}",
        f"- realized q50 WAPE: {m2.get('realized_q50_wape_pct', float('nan')):.4f}%",
        f"- integral+actual dust: {m2.get('integral_plus_actual_dust_pct', float('nan')):.4f}% (integral nonzero {m2.get('integral_nonzero_pp', float('nan')):.4f} pp)",
        f"- coverage: {m2.get('coverage', [])}",
        f"- note: {m2.get('note','')}",
        "",
        "## M3 — Tweedie proxy (upper-bound proxy)",
        f"- zero_share: {m3.get('zero_share_pct', float('nan')):.2f}%",
        f"- reference M3 total (if available): {m3.get('reference_m3_total_pct', 'n/a')}",
        f"- note: {m3.get('note','')}",
        "",
        "## Вердикт",
        f"- Достижимость 35%: **{r.get('verdict',{}).get('achievability_35pct')}**",
        f"- {r.get('verdict',{}).get('text')}",
    ]
    return "\n".join(lines) + "\n"
