from __future__ import annotations

"""Сравнение прогноза с фактом после среза для диагностики смещения."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.evaluate import bias, mae, rmse, wape
from ml.features import read_ml_fact
from ml.predict import parse_horizon_days
from storage import load_config, load_yaml_config, read_json, read_parquet, resolve_writable, write_json_atomic


def _resolve_run_id(run_id: str | None, paths: dict[str, Any]) -> str:
    """Возвращает run_id или последний из latest_model.json."""
    if run_id:
        return str(run_id)
    latest = read_json(str(paths.get("latest_model", "data/models/latest.json")))
    value = latest.get("run_id") if isinstance(latest, dict) else None
    if not value:
        raise ValueError("Не указан run_id и нет latest_model.json")
    return str(value)


def _metric_columns(metric: str) -> tuple[str, str]:
    """Возвращает колонку факта и прогноза для метрики."""
    mapping = {
        "units": ("Отгружено шт", "Прогноз шт"),
        "kg": ("Отгружено кг", "Прогноз кг"),
        "amount": ("Сумма без НДС", "Прогноз сумма без НДС"),
    }
    if metric not in mapping:
        raise ValueError(f"Неизвестная метрика для bias-отчёта: {metric}")
    return mapping[metric]

def dust_report_from_fold_predictions(run_id: str | None = None, config_path: str = "configs/model.yaml") -> dict[str, Any]:
    '''Считает пыль (прогноз на нулевых фактах) по fold_predictions.'''
    config = load_yaml_config(config_path, required=("paths",))
    paths = config["paths"]
    selected = _resolve_run_id(run_id, paths)
    pred_path = Path(str(paths.get("models", "data/models"))) / selected / "fold_predictions.parquet"
    if not pred_path.is_file():
        raise ValueError(f"Нет fold_predictions.parquet для run_id={selected}")
    frame = pd.read_parquet(pred_path)
    y_col = "y_true" if "y_true" in frame.columns else ("y" if "y" in frame.columns else None)
    p_col = "y_pred" if "y_pred" in frame.columns else None
    if y_col is None or p_col is None:
        raise ValueError("В fold_predictions нет колонок y_true/y_pred")
    actual = pd.to_numeric(frame[y_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pred = pd.to_numeric(frame[p_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    zero = np.isclose(actual, 0.0)
    nz = ~zero
    pred_total = float(np.sum(pred))
    actual_total = float(np.sum(actual))
    pred_on_zero = float(np.sum(pred[zero]))
    report = {
        "run_id": selected,
        "rows": int(len(frame)),
        "zero_actual_rows": int(np.sum(zero)),
        "nonzero_actual_rows": int(np.sum(nz)),
        "actual_total": actual_total,
        "pred_total": pred_total,
        "bias_total": float((pred_total - actual_total) / actual_total) if actual_total else math.nan,
        "forecast_sum_on_zero_actual": pred_on_zero,
        "dust_share_of_forecast": float(pred_on_zero / pred_total) if pred_total else math.nan,
        "bias_nonzero_actual": float((np.sum(pred[nz]) - np.sum(actual[nz])) / np.sum(actual[nz])) if np.sum(actual[nz]) else math.nan,
        "wape_nonzero_actual": wape(actual[nz], pred[nz]),
        "wape_total": wape(actual, pred),
    }
    out = Path(str(paths.get("evaluations", "data/evaluations"))) / f"{selected}_dust.json"
    write_json_atomic(str(out), report)
    report["output"] = str(out)
    return report


def bias_report_run(
    run_id: str | None = None,
    config_path: str = "configs/model.yaml",
    horizon: str = "6w",
    segments: list[str] | str | None = None,
) -> dict[str, Any]:
    """Считает смещение прогноза относительно факта после среза."""
    config = load_yaml_config(config_path, required=("paths", "data", "target"))
    paths = config["paths"]
    selected = _resolve_run_id(run_id, paths)
    meta_path = f"{paths['forecasts']}/{selected}/forecast_{horizon}_metadata.json"
    if not resolve_writable(meta_path).is_file():
        meta_path = f"{paths['forecasts']}/{selected}/forecast_6w_metadata.json"
    metadata = read_json(meta_path)
    as_of = pd.Timestamp(str(metadata.get("as_of"))).normalize()
    metric = str(metadata.get("metric") or config["data"].get("metric") or "units")
    horizons = load_config()
    forecast = read_parquet(f"{paths['forecasts']}/{selected}/forecast_{horizon}.parquet")
    fact = read_ml_fact(str(config["data"]["input"]), horizons, config, metric)
    actual_col, pred_col = _metric_columns(metric)
    if pred_col not in forecast.columns:
        raise ValueError(f"В прогнозе нет колонки {pred_col}")
    if actual_col not in fact.columns:
        raise ValueError(f"В факте нет колонки {actual_col}")
    days = parse_horizon_days(horizon, 6)
    end = as_of + pd.Timedelta(days=days)
    fact = fact[(fact["Дата"] > as_of) & (fact["Дата"] <= end)].copy()
    candidate_keys = [
        name
        for name in ["Клиент", "Номенклатура", "Адрес доставки", "Дата"]
        if name in forecast.columns and name in fact.columns
    ]
    if not candidate_keys:
        raise ValueError("Не найдены общие ключи для сравнения факта и прогноза")
    keys: list[str] = []
    for key in candidate_keys:
        if key == "Дата":
            keys.append(key)
            continue
        forecast_values = set(forecast[key].astype(str).dropna().unique())
        fact_values = set(fact[key].astype(str).dropna().unique())
        # Если прогноз агрегирован по ключу ("Все"/одно значение), сравниваем на более грубом grain.
        if len(forecast_values) <= 1 and forecast_values != fact_values:
            continue
        keys.append(key)
    if "Дата" not in keys:
        raise ValueError("Для сравнения после среза нужна колонка Дата")
    actual = (
        fact.groupby(keys, dropna=False)[actual_col]
        .sum()
        .reset_index()
        .rename(columns={actual_col: "actual"})
    )
    pred = (
        forecast.groupby(keys, dropna=False)[pred_col]
        .sum()
        .reset_index()
        .rename(columns={pred_col: "forecast"})
    )
    for key in keys:
        if key == "Дата":
            actual[key] = pd.to_datetime(actual[key], errors="coerce").dt.normalize()
            pred[key] = pd.to_datetime(pred[key], errors="coerce").dt.normalize()
        else:
            actual[key] = actual[key].astype(str)
            pred[key] = pred[key].astype(str)
    merged = actual.merge(pred, on=keys, how="inner")
    if merged.empty:
        raise ValueError("Нет пересечения факта и прогноза после среза для выбранного горизонта")
    actual_arr = merged["actual"].to_numpy(dtype=float)
    pred_arr = merged["forecast"].to_numpy(dtype=float)
    denom = float(np.sum(actual_arr))
    report: dict[str, Any] = {
        "run_id": selected,
        "as_of": as_of.date().isoformat(),
        "horizon": horizon,
        "metric": metric,
        "rows_compared": int(len(merged)),
        "actual_total": float(np.sum(actual_arr)),
        "forecast_total": float(np.sum(pred_arr)),
        "bias": float((np.sum(pred_arr) - np.sum(actual_arr)) / denom) if denom else math.nan,
        "wape": wape(actual_arr, pred_arr),
        "mae": mae(actual_arr, pred_arr),
        "rmse": rmse(actual_arr, pred_arr),
    }
    rows = [{
        "срез": f"после {report['as_of']}",
        "горизонт": horizon,
        "строк сравнения": report["rows_compared"],
        "факт": round(report["actual_total"], 3),
        "прогноз": round(report["forecast_total"], 3),
        "bias": report["bias"],
        "WAPE": report["wape"],
        "MAE": report["mae"],
        "RMSE": report["rmse"],
    }]
    requested = segments or config.get("segments", ["Категория"])
    if isinstance(requested, str):
        requested = [item.strip() for item in requested.split(",") if item.strip()]
    zero_mask = np.isclose(actual_arr, 0.0)
    nonzero_mask = ~zero_mask
    pred_on_zero = float(np.sum(pred_arr[zero_mask]))
    pred_total = float(np.sum(pred_arr))
    actual_nonzero = float(np.sum(actual_arr[nonzero_mask]))
    pred_nonzero = float(np.sum(pred_arr[nonzero_mask]))
    report["dust"] = {
        "zero_actual_rows": int(np.sum(zero_mask)),
        "nonzero_actual_rows": int(np.sum(nonzero_mask)),
        "forecast_sum_on_zero_actual": pred_on_zero,
        "forecast_sum_on_nonzero_actual": pred_nonzero,
        "dust_share_of_forecast": float(pred_on_zero / pred_total) if pred_total else math.nan,
        "bias_nonzero_actual": float((pred_nonzero - actual_nonzero) / actual_nonzero) if actual_nonzero else math.nan,
        "wape_nonzero_actual": wape(actual_arr[nonzero_mask], pred_arr[nonzero_mask]),
    }
    rows[0]["dust_share"] = report["dust"]["dust_share_of_forecast"]
    rows[0]["bias_nonzero"] = report["dust"]["bias_nonzero_actual"]

    segment_rows: list[dict[str, Any]] = []
    work = merged
    for segment in requested:
        col = str(segment)
        if col not in work.columns and col in fact.columns:
            extra = fact[keys + [col]].drop_duplicates(keys)
            work = work.merge(extra, on=keys, how="left")
        if col not in work.columns:
            continue
        for value, part in work.groupby(col, dropna=False):
            a = part["actual"].to_numpy(dtype=float)
            p = part["forecast"].to_numpy(dtype=float)
            d = float(np.sum(a))
            if len(part) < 5 or d == 0:
                continue
            segment_rows.append({
                "segment": f"{col}={value}",
                "rows": int(len(part)),
                "actual": float(np.sum(a)),
                "forecast": float(np.sum(p)),
                "bias": float((np.sum(p) - np.sum(a)) / d),
                "wape": wape(a, p),
            })
    report["segments"] = sorted(segment_rows, key=lambda x: abs(float(x.get("bias", 0.0))), reverse=True)[:20]
    report["rows"] = rows
    out = Path(str(paths.get("evaluations", "data/evaluations"))) / f"{selected}_bias_after_asof.json"
    write_json_atomic(str(out), report)
    report["output"] = str(out)
    return report
