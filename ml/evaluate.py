from __future__ import annotations

"""Метрики, сегментные срезы и bootstrap-интервалы ML-модели."""

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ml.progress import ProgressCallback, report_progress
from src.censored import attach_censoring_flags, refresh_censored_report
from storage import (
    load_config,
    load_yaml_config,
    read_fact,
    read_json,
    read_parquet,
    resolve_writable,
    write_json_atomic,
    write_text_atomic,
)

FOCUS_SEGMENTS = (
    ("store_format", "Формат ТТ"),
    ("channel", "Канал продаж"),
)
WEIGHT_HINTS = ("вес", "навес", "кг", "kg", "килограмм")
SEGMENT_ALIASES = {
    "client": "Клиент",
    "category": "Категория",
    "region": "Область",
    "super_category": "Супер Категория",
    "channel": "Канал продаж",
    "format": "ФорматТТ",
    "zero_share": "zero_share",
}


def _clean(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Убирает строки с нечисловыми значениями и возвращает float-массивы."""
    values = pd.DataFrame({"actual": actual, "predicted": predicted}).apply(
        pd.to_numeric, errors="coerce"
    )
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    return values["actual"].to_numpy(dtype=float), values["predicted"].to_numpy(dtype=float)


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Взвешенная абсолютная процентная ошибка."""
    y_true, y_pred = _clean(actual, predicted)
    denominator = np.abs(y_true).sum()
    if denominator == 0:
        return math.nan
    return float(np.abs(y_true - y_pred).sum() / denominator)


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Средняя абсолютная ошибка."""
    y_true, y_pred = _clean(actual, predicted)
    return float(np.abs(y_true - y_pred).mean()) if len(y_true) else math.nan


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Корень среднеквадратичной ошибки."""
    y_true, y_pred = _clean(actual, predicted)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else math.nan


def bias(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Систематическое смещение: Σ(pred-actual)/Σactual."""
    y_true, y_pred = _clean(actual, predicted)
    denominator = y_true.sum()
    if denominator == 0:
        return math.nan
    return float((y_pred.sum() - y_true.sum()) / denominator)


def over_forecast_share(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Доля строк с перепрогнозом (pred > actual)."""
    y_true, y_pred = _clean(actual, predicted)
    if not len(y_true):
        return math.nan
    return float((y_pred > y_true).mean())


def under_forecast_share(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Доля строк с недопрогнозом (pred < actual)."""
    y_true, y_pred = _clean(actual, predicted)
    if not len(y_true):
        return math.nan
    return float((y_pred < y_true).mean())


def mase(actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray) -> float:
    """MAE, масштабированная ошибкой сезонного наивного прогноза."""
    y_true, y_pred = _clean(actual, predicted)
    _, y_base = _clean(actual, baseline)
    if not len(y_true) or not len(y_base):
        return math.nan
    denominator = np.abs(y_true - y_base).mean()
    if denominator == 0:
        return math.nan
    return float(np.abs(y_true - y_pred).mean() / denominator)


def interval_coverage(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Доля фактических значений внутри интервала."""
    frame = pd.DataFrame({"actual": actual, "lower": lower, "upper": upper}).apply(
        pd.to_numeric, errors="coerce"
    )
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        return math.nan
    inside = (frame["actual"] >= frame["lower"]) & (frame["actual"] <= frame["upper"])
    return float(inside.mean())


def bootstrap_ci(
    actual: np.ndarray,
    predicted: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    """Считает 95% bootstrap-интервал метрики."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = _clean(actual, predicted)
    if not len(y_true):
        return math.nan, math.nan
    values: list[float] = []
    for _ in range(iterations):
        indices = rng.integers(0, len(y_true), len(y_true))
        value = metric(y_true[indices], y_pred[indices])
        if not math.isnan(value):
            values.append(value)
    if not values:
        return math.nan, math.nan
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def paired_bootstrap_delta(
    actual: np.ndarray,
    model: np.ndarray,
    baseline: np.ndarray,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    """Считает 95% интервал разницы WAPE модели и baseline."""
    rng = np.random.default_rng(seed)
    y_true, y_model = _clean(actual, model)
    if not len(y_true):
        return math.nan, math.nan
    _, y_base = _clean(actual, baseline)
    if len(y_base) != len(y_true):
        return math.nan, math.nan
    deltas: list[float] = []
    for _ in range(iterations):
        indices = rng.integers(0, len(y_true), len(y_true))
        model_value = wape(y_true[indices], y_model[indices])
        base_value = wape(y_true[indices], y_base[indices])
        if not math.isnan(model_value) and not math.isnan(base_value):
            deltas.append(model_value - base_value)
    if not deltas:
        return math.nan, math.nan
    lower, upper = np.percentile(deltas, [2.5, 97.5])
    return float(lower), float(upper)


def bootstrap_mase_ci(
    actual: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    """Считает bootstrap-интервал MASE с той же baseline-выборкой."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = _clean(actual, predicted)
    _, y_base = _clean(actual, baseline)
    if not len(y_true) or len(y_base) != len(y_true):
        return math.nan, math.nan
    values: list[float] = []
    for _ in range(iterations):
        indices = rng.integers(0, len(y_true), len(y_true))
        value = mase(y_true[indices], y_pred[indices], y_base[indices])
        if not math.isnan(value):
            values.append(value)
    if not values:
        return math.nan, math.nan
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def _fold_time(metadata: dict[str, Any], fold: int) -> float | None:
    """Возвращает время обучения фолда без падения на коротком списке."""
    values = metadata.get("fold_train_seconds", [])
    return float(values[fold - 1]) if fold - 1 < len(values) else None


def normalize_segments(values: str | list[str]) -> list[str]:
    """Приводит английские алиасы сегментов к полям данных."""
    items = values.split(",") if isinstance(values, str) else list(values)
    result: list[str] = []
    for item in items:
        name = item.strip()
        if not name:
            continue
        result.append(SEGMENT_ALIASES.get(name.lower(), name))
    return result


def _zero_share_bucket(value: object) -> str:
    """Категоризует долю нулей в ряду (каноническая 4-бакетная схема)."""
    if pd.isna(value):
        return "не указано"
    share = float(value)
    if share == 0.0:
        return "0% (no zeros)"
    if share <= 0.3:
        return "(0-30%]"
    if share <= 0.6:
        return "(30-60%]"
    return "(60-100%]"


def _add_zero_share(predictions: pd.DataFrame, features: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Добавляет долю нулей по истории каждой сущности."""
    result = predictions.copy()
    zeros = (
        features.groupby(keys, sort=False)[ "y" ]
        .apply(lambda values: float((pd.to_numeric(values, errors="coerce").fillna(0) == 0).mean()))
        .rename("zero_share")
        .reset_index()
    )
    result = result.merge(zeros, on=keys, how="left")
    result["zero_share_bucket"] = result["zero_share"].map(_zero_share_bucket)
    return result


def _stage_prediction_columns(predictions: pd.DataFrame, metadata: dict[str, Any]) -> list[tuple[str, str]]:
    """Возвращает доступные стадии прогноза для диагностики bias."""
    nonpromo = str(metadata.get("promo_scenario", "historical")).strip().lower() == "none"
    pred_col = "y_pred_nonpromo" if nonpromo and "y_pred_nonpromo" in predictions else "y_pred"
    raw_col = "y_pred_nonpromo_raw" if nonpromo and "y_pred_nonpromo_raw" in predictions else "y_pred_raw"
    stages: list[tuple[str, str]] = []
    if raw_col in predictions:
        stages.append(("raw_model", raw_col))
    if pred_col in predictions:
        stages.append(("after_reconcile", pred_col))
    if not stages and pred_col in predictions:
        stages.append(("after_reconcile", pred_col))
    # dedupe while preserving order
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for name, col in stages:
        key = f"{name}:{col}"
        if key in seen:
            continue
        seen.add(key)
        out.append((name, col))
    return out


def _aggregate_level(frame: pd.DataFrame, level: str, actual_col: str, pred_col: str, keys: list[str]) -> pd.DataFrame:
    """Агрегирует фактические/прогнозные значения до уровня диагностики."""
    work = frame.copy()
    work[actual_col] = pd.to_numeric(work[actual_col], errors="coerce")
    work[pred_col] = pd.to_numeric(work[pred_col], errors="coerce")
    if level == "entity_week":
        group = [*keys, "Дата", "fold"] if "fold" in work else [*keys, "Дата"]
    elif level == "client_week":
        group = ["Клиент", "Дата", "fold"] if "fold" in work else ["Клиент", "Дата"]
    elif level == "portfolio_week":
        group = ["Дата", "fold"] if "fold" in work else ["Дата"]
    elif level == "portfolio_month":
        work["_month"] = pd.to_datetime(work["Дата"], errors="coerce").dt.to_period("M").astype(str)
        group = ["_month", "fold"] if "fold" in work else ["_month"]
    else:
        raise ValueError(f"Неизвестный уровень диагностики: {level}")
    grouped = work.groupby(group, dropna=False, sort=False)[[actual_col, pred_col]].sum().reset_index()
    return grouped


def _bias_diagnostics(predictions: pd.DataFrame, metadata: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    """Считает bias/WAPE/доли пере-недопрогноза по стадиям и уровням."""
    nonpromo = str(metadata.get("promo_scenario", "historical")).strip().lower() == "none"
    actual_col = "y_true_nonpromo" if nonpromo and "y_true_nonpromo" in predictions else "y_true"
    if actual_col not in predictions:
        return {"stages": [], "rows": [], "warnings": ["Нет факта для диагностики bias"]}
    stages = _stage_prediction_columns(predictions, metadata)
    if not stages:
        return {"stages": [], "rows": [], "warnings": ["Нет прогнозных колонок для диагностики bias"]}
    levels = ["entity_week", "client_week", "portfolio_week", "portfolio_month"]
    rows: list[dict[str, Any]] = []
    for stage, pred_col in stages:
        if pred_col not in predictions:
            continue
        for level in levels:
            grouped = _aggregate_level(predictions, level, actual_col, pred_col, keys)
            if grouped.empty:
                continue
            by_fold: list[dict[str, Any]] = []
            if "fold" in grouped:
                for fold, part in grouped.groupby("fold", sort=True):
                    actual = part[actual_col].to_numpy(dtype=float)
                    pred = part[pred_col].to_numpy(dtype=float)
                    by_fold.append(
                        {
                            "fold": int(fold),
                            "bias": bias(actual, pred),
                            "wape": wape(actual, pred),
                            "over_share": over_forecast_share(actual, pred),
                            "under_share": under_forecast_share(actual, pred),
                            "actual_sum": float(np.nansum(actual)),
                            "pred_sum": float(np.nansum(pred)),
                        }
                    )
            actual_all = grouped[actual_col].to_numpy(dtype=float)
            pred_all = grouped[pred_col].to_numpy(dtype=float)
            rows.append(
                {
                    "stage": stage,
                    "level": level,
                    "bias_mean": float(np.nanmean([item["bias"] for item in by_fold])) if by_fold else bias(actual_all, pred_all),
                    "wape_mean": float(np.nanmean([item["wape"] for item in by_fold])) if by_fold else wape(actual_all, pred_all),
                    "over_share_mean": float(np.nanmean([item["over_share"] for item in by_fold])) if by_fold else over_forecast_share(actual_all, pred_all),
                    "under_share_mean": float(np.nanmean([item["under_share"] for item in by_fold])) if by_fold else under_forecast_share(actual_all, pred_all),
                    "actual_sum": float(np.nansum(actual_all)),
                    "pred_sum": float(np.nansum(pred_all)),
                    "folds": by_fold,
                }
            )
    warnings: list[str] = []
    if len(stages) == 1 and stages[0][0] == "after_reconcile":
        warnings.append(
            "Стадия raw_model недоступна в сохранённых fold_predictions; " 
            "для полного сравнения до/после reconcile нужен новый ml-train"
        )
    if bool(metadata.get("hierarchical")):
        warnings.append(
            "Для иерархического запуска reconcile в train пропускается; " 
            "raw_model и after_reconcile совпадают на fold-уровне"
        )
    warnings.append(
        "Стадия after_ensemble на fold-уровне недоступна: ETS не сохраняет пофолдовую матрицу прогнозов; " 
        "смотрите production forecast metadata для raw/reconcile/ensemble"
    )
    return {"stages": [name for name, _ in stages], "rows": rows, "warnings": warnings}


def _stage_prediction_columns(predictions: pd.DataFrame, metadata: dict[str, Any]) -> list[tuple[str, str]]:
    """Возвращает доступные стадии прогноза для диагностики bias."""
    nonpromo = str(metadata.get("promo_scenario", "historical")).strip().lower() == "none"
    pred_col = "y_pred_nonpromo" if nonpromo and "y_pred_nonpromo" in predictions else "y_pred"
    raw_col = "y_pred_nonpromo_raw" if nonpromo and "y_pred_nonpromo_raw" in predictions else "y_pred_raw"
    stages: list[tuple[str, str]] = []
    if raw_col in predictions:
        stages.append(("raw_model", raw_col))
    if pred_col in predictions:
        stages.append(("after_reconcile", pred_col))
    if not stages and pred_col in predictions:
        stages.append(("after_reconcile", pred_col))
    # dedupe while preserving order
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for name, col in stages:
        key = f"{name}:{col}"
        if key in seen:
            continue
        seen.add(key)
        out.append((name, col))
    return out


def _aggregate_level(frame: pd.DataFrame, level: str, actual_col: str, pred_col: str, keys: list[str]) -> pd.DataFrame:
    """Агрегирует фактические/прогнозные значения до уровня диагностики."""
    work = frame.copy()
    work[actual_col] = pd.to_numeric(work[actual_col], errors="coerce")
    work[pred_col] = pd.to_numeric(work[pred_col], errors="coerce")
    if level == "entity_week":
        group = [*keys, "Дата", "fold"] if "fold" in work else [*keys, "Дата"]
    elif level == "client_week":
        group = ["Клиент", "Дата", "fold"] if "fold" in work else ["Клиент", "Дата"]
    elif level == "portfolio_week":
        group = ["Дата", "fold"] if "fold" in work else ["Дата"]
    elif level == "portfolio_month":
        work["_month"] = pd.to_datetime(work["Дата"], errors="coerce").dt.to_period("M").astype(str)
        group = ["_month", "fold"] if "fold" in work else ["_month"]
    else:
        raise ValueError(f"Неизвестный уровень диагностики: {level}")
    grouped = work.groupby(group, dropna=False, sort=False)[[actual_col, pred_col]].sum().reset_index()
    return grouped


def _forecast_stage_diagnostics(run_id: str, paths: dict[str, Any]) -> dict[str, Any] | None:
    """Читает production-стадии raw/reconcile/ensemble из метаданных прогноза."""
    candidates = sorted(Path(str(paths.get("forecasts", "data/forecasts"))).glob(f"{run_id}/forecast_*w_metadata.json"))
    if not candidates:
        return None
    meta = read_json(str(candidates[-1]))
    control = meta.get("sum_control", {}) if isinstance(meta.get("sum_control"), dict) else {}
    ensemble = meta.get("ensemble", {}) if isinstance(meta.get("ensemble"), dict) else {}
    raw = float(control.get("total_before", math.nan))
    after_reconcile = float(control.get("total_after", math.nan))
    weekly = ensemble.get("weekly", []) if isinstance(ensemble.get("weekly"), list) else []
    ets = float(np.nansum([_as_float(item.get("ets")) for item in weekly if isinstance(item, dict)])) if weekly else math.nan
    ens = float(np.nansum([_as_float(item.get("ensemble")) for item in weekly if isinstance(item, dict)])) if weekly else math.nan
    lgbm_weekly = float(np.nansum([_as_float(item.get("lgbm")) for item in weekly if isinstance(item, dict)])) if weekly else math.nan
    weight = _as_float(ensemble.get("weight"))
    lgbm_reconciled = math.nan
    if weekly and math.isfinite(weight) and abs(1.0 - weight) > 1e-9 and math.isfinite(ens) and math.isfinite(ets):
        lgbm_reconciled = (ens - weight * ets) / (1.0 - weight)
    return {
        "file": str(candidates[-1]),
        "portfolio_totals": {
            "raw_model": raw,
            "after_reconcile": after_reconcile,
            "after_ensemble": ens,
            "lgbm_weekly_before_ensemble": lgbm_weekly,
            "ets_weekly": ets,
            "implied_lgbm_after_reconcile_before_ensemble": lgbm_reconciled,
        },
        "ensemble_weight": weight,
        "note": "Production forecast totals; fold-level after_ensemble недоступен без пофолдовного ETS.",
    }


def _as_float(value: Any) -> float:
    """Преобразует значение в float или nan."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _bias_diagnostics(predictions: pd.DataFrame, metadata: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    """Считает bias/WAPE/доли пере-недопрогноза по стадиям и уровням."""
    nonpromo = str(metadata.get("promo_scenario", "historical")).strip().lower() == "none"
    actual_col = "y_true_nonpromo" if nonpromo and "y_true_nonpromo" in predictions else "y_true"
    if actual_col not in predictions:
        return {"stages": [], "rows": [], "warnings": ["Нет факта для диагностики bias"]}
    stages = _stage_prediction_columns(predictions, metadata)
    if not stages:
        return {"stages": [], "rows": [], "warnings": ["Нет прогнозных колонок для диагностики bias"]}
    levels = ["entity_week", "client_week", "portfolio_week", "portfolio_month"]
    rows: list[dict[str, Any]] = []
    for stage, pred_col in stages:
        if pred_col not in predictions:
            continue
        for level in levels:
            grouped = _aggregate_level(predictions, level, actual_col, pred_col, keys)
            if grouped.empty:
                continue
            by_fold: list[dict[str, Any]] = []
            if "fold" in grouped:
                for fold, part in grouped.groupby("fold", sort=True):
                    actual = part[actual_col].to_numpy(dtype=float)
                    pred = part[pred_col].to_numpy(dtype=float)
                    by_fold.append(
                        {
                            "fold": int(fold),
                            "bias": bias(actual, pred),
                            "wape": wape(actual, pred),
                            "over_share": over_forecast_share(actual, pred),
                            "under_share": under_forecast_share(actual, pred),
                            "actual_sum": float(np.nansum(actual)),
                            "pred_sum": float(np.nansum(pred)),
                        }
                    )
            actual_all = grouped[actual_col].to_numpy(dtype=float)
            pred_all = grouped[pred_col].to_numpy(dtype=float)
            rows.append(
                {
                    "stage": stage,
                    "level": level,
                    "bias_mean": float(np.nanmean([item["bias"] for item in by_fold])) if by_fold else bias(actual_all, pred_all),
                    "wape_mean": float(np.nanmean([item["wape"] for item in by_fold])) if by_fold else wape(actual_all, pred_all),
                    "over_share_mean": float(np.nanmean([item["over_share"] for item in by_fold])) if by_fold else over_forecast_share(actual_all, pred_all),
                    "under_share_mean": float(np.nanmean([item["under_share"] for item in by_fold])) if by_fold else under_forecast_share(actual_all, pred_all),
                    "actual_sum": float(np.nansum(actual_all)),
                    "pred_sum": float(np.nansum(pred_all)),
                    "folds": by_fold,
                }
            )
    warnings: list[str] = []
    if len(stages) == 1 and stages[0][0] == "after_reconcile":
        warnings.append(
            "Стадия raw_model недоступна в сохранённых fold_predictions; " 
            "для полного сравнения до/после reconcile нужен новый ml-train"
        )
    if bool(metadata.get("hierarchical")):
        warnings.append(
            "Для иерархического запуска reconcile в train пропускается; " 
            "raw_model и after_reconcile совпадают на fold-уровне"
        )
    warnings.append(
        "Стадия after_ensemble на fold-уровне недоступна: ETS не сохраняет пофолдовую матрицу прогнозов; " 
        "смотрите production forecast metadata для raw/reconcile/ensemble"
    )
    return {"stages": [name for name, _ in stages], "rows": rows, "warnings": warnings}


def fill_rate(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Доля покрытия спроса: min(1, Σŷ/Σy)*100%."""
    a = float(np.nansum(np.asarray(actual, dtype=float)))
    p = float(np.nansum(np.asarray(predicted, dtype=float)))
    if a == 0:
        return math.nan
    return min(1.0, p / a) * 100.0


def _metric_set(actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray) -> dict[str, float]:
    """Считает набор метрик."""
    return {
        "wape": wape(actual, predicted),
        "mase": mase(actual, predicted, baseline),
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "bias": bias(actual, predicted),
        "over_share": over_forecast_share(actual, predicted),
        "under_share": under_forecast_share(actual, predicted),
        "fill_rate": fill_rate(actual, predicted),
    }


def _promo_window_metrics(part: pd.DataFrame) -> dict[str, float | int]:
    """Считает ошибку на одном промо-окне по валовой отгрузке."""
    actual = pd.to_numeric(part.get("y_true", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    predicted = pd.to_numeric(part.get("y_pred", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    baseline = pd.to_numeric(part.get("y_baseline", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return {
        "rows": int(len(part)),
        "wape": wape(actual, predicted),
        "mae": mae(actual, predicted),
        "mase": mase(actual, predicted, baseline),
        "actual_sum": float(np.nansum(actual)),
        "pred_sum": float(np.nansum(predicted)),
    }


def _promo_window_evaluation(
    predictions: pd.DataFrame,
    model_config: dict[str, Any],
    scenario: str,
) -> dict[str, Any]:
    """Готовит отдельную оценку WAPE на промо- и непромо-окнах."""
    promo_cfg = model_config.get("features", {}).get("promo", {})
    payload: dict[str, Any] = {
        "promo_scenario": scenario,
        "known_at_planning": bool(promo_cfg.get("known_at_planning", True)),
        "future_fill": int(promo_cfg.get("future_fill", 0)),
        "wape_denominator": "abs_sum_actual",
        "actual_column": "y_true",
        "predicted_column": "y_pred",
        "forbidden_sources": ["Сумма с НДС", "факт возврата"],
        "windows": {},
        "by_category": {},
    }
    if "is_promo" not in predictions.columns:
        payload["warning"] = "В fold_predictions нет is_promo; оценка по окнам недоступна"
        return payload
    mask = pd.to_numeric(predictions["is_promo"], errors="coerce").fillna(0).astype(int).eq(1)
    promo = predictions.loc[mask]
    payload["windows"] = {
        "promo": _promo_window_metrics(promo),
        "nonpromo": _promo_window_metrics(predictions.loc[~mask]),
    }
    for column in ("promo_type", "promo_subgroup", "promo_status", "promo_action_hash"):
        if column not in promo.columns or promo.empty:
            continue
        slices: dict[str, dict[str, float | int]] = {}
        for value, part in promo.groupby(column, dropna=False, sort=False):
            slices[str(value)] = _promo_window_metrics(part)
        payload["by_category"][column] = slices
    if scenario == "none":
        payload["note"] = (
            "Сценарий без промо-плана: WAPE на промо-окнах показывает разрыв "
            "между базовым прогнозом и фактической промо-отгрузкой"
        )
    else:
        payload["note"] = "WAPE на промо-окнах может быть нестабилен при малом знаменателе"
    return payload


def _focus_segments(
    horizons: dict[str, Any],
    model_config: dict[str, Any],
) -> list[tuple[str, str]]:
    """Возвращает колонки и подписи приоритетных срезов WAPE."""
    columns = horizons.get("columns", {})
    configured = {str(value) for value in model_config.get("segments", [])}
    focus: list[tuple[str, str]] = []
    for key, label in FOCUS_SEGMENTS:
        name = str(columns.get(key, label))
        if name in configured or name:
            focus.append((name, label))
    return focus


def _finite(value: Any) -> bool:
    """Проверяет, что значение можно вывести как число."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _format_number(value: Any) -> str:
    """Форматирует метрику для Markdown."""
    return f"{float(value):.4f}" if _finite(value) else "n/a"


def _segment_summary(
    predictions: pd.DataFrame,
    actual_col: str,
    predicted_col: str,
    focus: list[tuple[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Считает WAPE overall и по приоритетным сегментам без усреднения фолдов."""
    actual = pd.to_numeric(predictions[actual_col], errors="coerce").fillna(0.0).to_numpy(float)
    predicted = pd.to_numeric(predictions[predicted_col], errors="coerce").fillna(0.0).to_numpy(float)
    summary: dict[str, Any] = {"rows": int(len(predictions)), "wape": wape(actual, predicted)}
    by_segment: list[dict[str, Any]] = []
    for column, label in focus:
        if column not in predictions.columns:
            continue
        groups: list[dict[str, Any]] = []
        for value, part in predictions.groupby(column, dropna=False, sort=False):
            if len(part) < 5:
                continue
            part_actual = pd.to_numeric(part[actual_col], errors="coerce").fillna(0.0).to_numpy(float)
            part_pred = pd.to_numeric(part[predicted_col], errors="coerce").fillna(0.0).to_numpy(float)
            baseline = (
                wape(part_actual, pd.to_numeric(part["y_baseline"], errors="coerce").fillna(0.0).to_numpy(float))
                if "y_baseline" in part.columns
                else math.nan
            )
            groups.append(
                {
                    "value": str(value),
                    "rows": int(len(part)),
                    "wape": wape(part_actual, part_pred),
                    "baseline_wape": baseline,
                    "delta_vs_baseline": wape(part_actual, part_pred) - baseline,
                }
            )
        by_segment.append(
            {
                "column": column,
                "label": label,
                "groups": sorted(groups, key=lambda item: str(item["value"])),
            }
        )
    return summary, by_segment


def _weight_categories(predictions: pd.DataFrame, horizons: dict[str, Any]) -> list[dict[str, str]]:
    """Находит категории товара, подходящие под сравнение шт и кг."""
    product_levels = list(horizons.get("hierarchy", {}).get("product", []))
    found: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for column in product_levels:
        if column not in predictions.columns:
            continue
        values = predictions[column].dropna().astype(str).str.strip().unique()
        for value in values:
            if not value or not any(hint in value.lower() for hint in WEIGHT_HINTS):
                continue
            key = (str(column), value)
            if key in seen:
                continue
            seen.add(key)
            found.append({"column": str(column), "value": value})
    return found


def _kg_comparison(
    predictions: pd.DataFrame,
    metadata: dict[str, Any],
    paths: dict[str, Any],
    horizons: dict[str, Any],
    model_config: dict[str, Any],
    actual_col: str,
    predicted_col: str,
) -> dict[str, Any]:
    """Сравнивает WAPE шт и кг на том же grain, не меняя таргет обучения."""
    metric = str(metadata.get("metric", "units"))
    if metric not in {"units", "kg"}:
        return {"status": "unavailable", "note": f"сравнение kg недоступно для метрики {metric}"}
    columns = horizons.get("columns", {})
    kg_column = str(model_config.get("metric_columns", {}).get("kg", ""))
    qty_column = str(columns.get("qty", ""))
    date_column = str(columns.get("date", "Дата"))
    keys = [str(value) for value in model_config["validation"]["group_key"]]
    if not kg_column or not qty_column:
        return {"status": "unavailable", "note": "в конфиге нет колонки kg или qty"}
    source = str(metadata.get("data_input") or paths.get("input", ""))
    try:
        fact = read_fact(source, horizons)
    except (OSError, ValueError) as exc:
        return {"status": "unavailable", "note": f"не удалось прочитать {source}: {exc}"}
    needed = [*keys, date_column, kg_column, qty_column]
    absent = [name for name in needed if name not in fact.columns]
    if absent:
        return {
            "status": "unavailable",
            "note": "в факте нет колонок: " + ", ".join(absent),
        }
    fact[date_column] = pd.to_datetime(fact[date_column], errors="coerce").dt.normalize()
    fact = fact[fact[date_column].notna()].copy()
    fact["_kg_value"] = pd.to_numeric(fact[kg_column], errors="coerce").fillna(0.0)
    fact["_qty_value"] = pd.to_numeric(fact[qty_column], errors="coerce").fillna(0.0)
    grouped = (
        fact.groupby([*keys, date_column], sort=False, dropna=False)[["_kg_value", "_qty_value"]]
        .sum()
        .reset_index()
    )
    merged = predictions.merge(grouped, on=[*keys, date_column], how="left", suffixes=("", "_fact"))
    kg = merged["_kg_value"].fillna(0.0).to_numpy(float)
    qty = merged["_qty_value"].fillna(0.0).to_numpy(float)
    predicted_units = pd.to_numeric(merged[predicted_col], errors="coerce").fillna(0.0).to_numpy(float)
    total_kg = float(kg.sum())
    total_qty = float(qty.sum())
    global_ratio = total_kg / total_qty if total_qty > 0 else 0.0
    ratio = np.divide(kg, qty, out=np.full_like(kg, global_ratio), where=qty > 0)
    if metric == "kg":
        predicted_kg = predicted_units
        predicted_units = np.divide(predicted_kg, ratio, out=np.zeros_like(predicted_kg), where=ratio > 0)
    else:
        predicted_kg = predicted_units * ratio
    return {
        "status": "ok",
        "metric": metric,
        "comparison": "kg-equivalent на том же grain через kg_per_unit",
        "units": {
            "wape": wape(qty, predicted_units),
            "actual_column": qty_column,
        },
        "kg": {
            "wape": wape(kg, predicted_kg),
            "actual_column": kg_column,
        },
        "global_kg_per_unit": global_ratio,
        "rows": int(len(merged)),
    }


def _write_metric_choice(
    path: Path,
    run_id: str,
    metric: Any,
    grain: Any,
    summary: dict[str, Any],
    by_segment: list[dict[str, Any]],
    weight_categories: list[dict[str, str]],
    comparison: dict[str, Any],
) -> dict[str, Any]:
    """Сохраняет markdown-решение по метрике шт/кг."""
    if comparison.get("status") == "ok" and weight_categories:
        kg_wape = comparison["kg"]["wape"]
        units_wape = comparison["units"]["wape"]
        choice = "kg" if _finite(kg_wape) and _finite(units_wape) and kg_wape + 0.02 < units_wape else "units"
    else:
        kg_wape = math.nan
        units_wape = summary.get("wape", math.nan)
        choice = "units"
    lines = [
        "# Выбор метрики: шт vs кг",
        "",
        f"- запуск: `{run_id}`",
        f"- метрика обучения: `{metric}`",
        f"- grain: `{grain}`",
        "- адрес доставки: категориальный ключ; числовые суффиксы не используются как признак",
        f"- решение: `{choice}`" + (" для категорий с весовым товаром" if weight_categories else ""),
        "",
        "## WAPE по метрикам",
        "",
        "| метрика | WAPE | примечание |",
        "| --- | --- | --- |",
        f"| шт | {_format_number(units_wape)} | основная метрика запуска |",
        f"| кг | {_format_number(kg_wape)} | {comparison.get('comparison', comparison.get('note', 'нет данных'))} |",
        "",
        "## Приоритетные срезы",
        "",
        "| срез | значение | строк | WAPE |",
        "| --- | --- | --- | --- |",
    ]
    for segment in by_segment:
        for group in segment["groups"]:
            lines.append(
                f"| {segment['label']} | {group['value']} | {group['rows']} | {_format_number(group['wape'])} |"
            )
    lines.extend(["", "## Категории с весовым товаром", ""])
    if weight_categories:
        for item in weight_categories:
            lines.append(f"- {item['column']}: {item['value']}")
    else:
        lines.append("- не обнаружены")
    write_text_atomic(str(path), "\n".join(lines) + "\n")
    return {
        "path": str(path),
        "choice": choice,
        "units_wape": units_wape,
        "kg_wape": kg_wape,
        "weight_categories": weight_categories,
    }


def write_metric_choice_from_runs(
    units_run_id: str,
    kg_run_id: str,
    config_path: str = "configs/model.yaml",
) -> dict[str, Any]:
    """Фиксирует сравнение двух реальных запусков metric=units и metric=kg."""
    model_config = load_yaml_config(config_path, required=("paths",))
    horizons = load_config()
    paths = model_config["paths"]
    units_report = read_json(str(Path(paths["evaluations"]) / f"{units_run_id}.json"))
    kg_report = read_json(str(Path(paths["evaluations"]) / f"{kg_run_id}.json"))
    units_metrics = units_report.get("segment_metrics") or {}
    kg_metrics = kg_report.get("segment_metrics") or {}
    overall = units_metrics.get("overall") or {}
    by_segment = list(units_metrics.get("by_segment") or [])
    weight_categories = list(units_metrics.get("weight_categories") or [])
    units_wape = overall.get("wape", math.nan)
    kg_wape = (kg_metrics.get("overall") or {}).get("wape", math.nan)
    comparison = {
        "status": "ok",
        "comparison": "отдельные запуски metric=units и metric=kg",
        "units": {"wape": units_wape, "run_id": units_run_id},
        "kg": {"wape": kg_wape, "run_id": kg_run_id},
    }
    return _write_metric_choice(
        Path(paths["reports"]) / "metric_choice.md",
        f"{units_run_id} / {kg_run_id}",
        "units + kg",
        units_metrics.get("grain") or model_config.get("target", {}).get("grain"),
        overall,
        by_segment,
        weight_categories,
        comparison,
    )


def _resolve_run_id(run_id: str | None, paths: dict[str, Any]) -> str:
    """Берёт явный run_id или последнюю обученную модель."""
    if run_id:
        return run_id
    try:
        latest = read_json(str(paths["latest_model"]))
    except ValueError:
        latest = {}
    value = latest.get("run_id") if isinstance(latest, dict) else None
    if value:
        return str(value)
    models_dir = Path(resolve_writable(str(paths["models"])))
    candidates = sorted(
        (
            (path.stat().st_mtime, path.parent.name)
            for path in models_dir.glob("*/metadata.json")
            if path.is_file()
        ),
        reverse=True,
    )
    if candidates:
        return candidates[0][1]
    raise ValueError("В latest_model.json нет run_id")


def _metric_payload(actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray | None = None) -> dict[str, float]:
    """Считает компактный набор метрик для monthly backtest."""
    payload = {
        "wape": wape(actual, predicted),
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "bias": bias(actual, predicted),
    }
    if baseline is not None:
        payload["mase"] = mase(actual, predicted, baseline)
    return payload


def _monthly_level_rows(
    predictions: pd.DataFrame,
    actual_col: str,
    pred_col: str,
    level: str,
) -> pd.DataFrame:
    """Агрегирует прогноз до портфеля/категории по календарному месяцу."""
    work = predictions.copy()
    work[actual_col] = pd.to_numeric(work[actual_col], errors="coerce")
    work[pred_col] = pd.to_numeric(work[pred_col], errors="coerce")
    work["Дата"] = pd.to_datetime(work["Дата"], errors="coerce")
    work = work[work["Дата"].notna()].copy()
    work["month"] = work["Дата"].dt.to_period("M").astype(str)
    group = ["month", "fold"] if "fold" in work.columns else ["month"]
    if level == "category_month":
        if "Категория" not in work.columns:
            raise ValueError("Для category_month в прогнозах нет колонки 'Категория'")
        group = ["Категория", *group]
    elif level != "portfolio_month":
        raise ValueError(f"Неизвестный monthly-уровень: {level}")
    return (
        work.groupby(group, dropna=False, sort=False)[[actual_col, pred_col]]
        .sum()
        .reset_index()
    )


def _monthly_level_report(
    predictions: pd.DataFrame,
    actual_col: str,
    pred_col: str,
    level: str,
    acceptance_max: float | None = None,
) -> dict[str, Any]:
    """Считает mean-of-fold и pooled WAPE для monthly-уровня."""
    grouped = _monthly_level_rows(predictions, actual_col, pred_col, level)
    by_fold: list[dict[str, Any]] = []
    if "fold" in grouped.columns:
        for fold, part in grouped.groupby("fold", sort=True):
            actual = part[actual_col].to_numpy(dtype=float)
            pred = part[pred_col].to_numpy(dtype=float)
            by_fold.append(
                {
                    "fold": int(fold),
                    "month": str(part["month"].iloc[0]) if "month" in part.columns and len(part["month"].unique()) == 1 else None,
                    "months": sorted(part["month"].astype(str).unique().tolist()) if "month" in part.columns else [],
                    **_metric_payload(actual, pred),
                    "actual_sum": float(np.nansum(actual)),
                    "pred_sum": float(np.nansum(pred)),
                }
            )
    actual_all = grouped[actual_col].to_numpy(dtype=float)
    pred_all = grouped[pred_col].to_numpy(dtype=float)
    pooled = _metric_payload(actual_all, pred_all)
    mean_wape = float(np.nanmean([item["wape"] for item in by_fold])) if by_fold else pooled["wape"]
    mean_bias = float(np.nanmean([item["bias"] for item in by_fold])) if by_fold else pooled["bias"]
    payload: dict[str, Any] = {
        "level": level,
        "wape_mean": mean_wape,
        "wape_pooled": pooled["wape"],
        "bias_mean": mean_bias,
        "bias_pooled": pooled["bias"],
        "mae_pooled": pooled["mae"],
        "rmse_pooled": pooled["rmse"],
        "folds": by_fold,
        "rows": int(len(grouped)),
    }
    if acceptance_max is not None:
        payload["acceptance_max"] = float(acceptance_max)
        payload["pass_mean"] = bool(math.isfinite(mean_wape) and mean_wape < float(acceptance_max))
        payload["pass_pooled"] = bool(math.isfinite(pooled["wape"]) and pooled["wape"] < float(acceptance_max))
        payload["status"] = "pass" if payload["pass_mean"] and payload["pass_pooled"] else "fail"
    return payload


def evaluate_monthly_backtest(
    run_id: str | None,
    config_path: str = "configs/model_monthly.yaml",
    threshold: float | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Оценивает monthly KPI по сохранённым fold-прогнозам.

    Args:
        run_id: идентификатор запуска.
        config_path: конфигурация monthly-backtest.
        threshold: необязательный порог WAPE для портфеля.
        progress: callback прогресса.

    Returns:
        Отчёт с mean-of-fold/pooled метриками и статусом приёмки.
    """
    report_progress(progress, 0, "Monthly backtest: подготовка")
    model_config = load_yaml_config(config_path, required=("paths", "validation", "acceptance"))
    paths = model_config["paths"]
    selected = _resolve_run_id(run_id, paths)
    metadata = read_json(f"{paths['models']}/{selected}/metadata.json")
    predictions = read_parquet(f"{paths['models']}/{selected}/fold_predictions.parquet")
    validation = model_config.get("validation", {})
    scheme = str(validation.get("scheme", "rolling_origin"))
    run_scheme = str(metadata.get("fold_scheme") or metadata.get("validation_scheme") or "")
    if scheme == "rolling_origin_monthly" and run_scheme and run_scheme != scheme:
        raise ValueError(
            f"[НЕСОВМЕСТИМОСТЬ] запуск сделан со схемой {run_scheme}, "
            f"но monthly backtest требует {scheme}. Переобучите модель "
            "с configs/model_monthly.yaml."
        )
    scenario = str(metadata.get("promo_scenario", "historical")).strip().lower()
    actual_col = "y_true_nonpromo" if scenario == "none" and "y_true_nonpromo" in predictions.columns else "y_true"
    pred_col = "y_pred_nonpromo" if scenario == "none" and "y_pred_nonpromo" in predictions.columns else "y_pred"
    if actual_col not in predictions.columns or pred_col not in predictions.columns:
        raise ValueError("В fold_predictions нет колонок факта/прогноза для monthly backtest")
    acceptance = model_config.get("acceptance", {})
    threshold_value = float(
        threshold
        if threshold is not None
        else acceptance.get("portfolio_month_wape_mean_max", 0.05)
    )
    report_progress(progress, 40, "Monthly backtest: расчёт портфеля")
    portfolio = _monthly_level_report(
        predictions, actual_col, pred_col, "portfolio_month", threshold_value
    )
    portfolio["pooled_acceptance_max"] = float(
        acceptance.get("portfolio_month_wape_pooled_max", threshold_value)
    )
    portfolio["pass_pooled"] = bool(
        math.isfinite(portfolio["wape_pooled"])
        and portfolio["wape_pooled"] < portfolio["pooled_acceptance_max"]
    )
    portfolio["status"] = "pass" if portfolio["pass_mean"] and portfolio["pass_pooled"] else "fail"
    report_progress(progress, 70, "Monthly backtest: расчёт категорий")
    category = None
    if "Категория" in predictions.columns:
        category = _monthly_level_report(predictions, actual_col, pred_col, "category_month", None)
        category["report_only"] = bool(acceptance.get("category_month_wape_report_only", True))
    report = {
        "run_id": selected,
        "config_path": config_path,
        "scheme": scheme,
        "run_scheme": run_scheme or None,
        "metric": metadata.get("metric"),
        "promo_scenario": scenario,
        "acceptance": {
            "portfolio_month_wape_mean_max": threshold_value,
            "portfolio_month_wape_pooled_max": portfolio["pooled_acceptance_max"],
            "category_month_report_only": bool(category and category.get("report_only", True)),
        },
        "portfolio_month": portfolio,
        "category_month": category,
        "note": (
            "Monthly backtest оценивает календарные месяцы. "
            "Для цели <5% используйте rolling_origin_monthly и 6 фолдов."
        ),
    }
    output = Path(paths["evaluations"]) / f"{selected}_monthly.json"
    write_json_atomic(str(output), report)
    report["output"] = str(output)
    report_progress(progress, 100, "Monthly backtest: готово")
    return report



def _num_series(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Возвращает числовой массив колонки с нулями вместо пропусков."""
    return pd.to_numeric(frame.get(column, 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)


def _bucket_wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Считает WAPE бакета; пустой/нулевой знаменатель даёт nan."""
    denom = float(np.abs(actual).sum())
    if denom <= 0:
        return math.nan
    return float(np.abs(actual - predicted).sum() / denom)


def _contribution_rows(
    frame: pd.DataFrame,
    actual_col: str,
    pred_col: str,
    dimension: str,
    bucket_col: str,
    total_abs_actual: float,
    total_wape: float,
    acceptance_wape: float,
) -> list[dict[str, Any]]:
    """Считает вклад бакетов в общий WAPE: contribution = (Σy_bucket/Σy_total)*WAPE_bucket."""
    rows: list[dict[str, Any]] = []
    if bucket_col not in frame.columns:
        return rows
    grouped = frame.groupby(bucket_col, dropna=False, sort=False)
    for raw_value, part in grouped:
        actual = _num_series(part, actual_col)
        pred = _num_series(part, pred_col)
        sum_y = float(np.sum(actual))
        sum_abs_y = float(np.abs(actual).sum())
        sum_abs_err = float(np.abs(actual - pred).sum())
        wape_bucket = _bucket_wape(actual, pred)
        weight = (sum_abs_y / total_abs_actual) if total_abs_actual > 0 else math.nan
        contribution = (weight * wape_bucket) if (_finite(weight) and _finite(wape_bucket)) else math.nan
        # Эквивалентная форма: sum_abs_err / total_abs_actual. Используем её для точности.
        contribution_exact = (sum_abs_err / total_abs_actual) if total_abs_actual > 0 else math.nan
        share_of_error = (contribution_exact / total_wape) if (_finite(contribution_exact) and _finite(total_wape) and total_wape != 0) else math.nan
        needed = math.nan
        if _finite(weight) and weight > 0 and _finite(total_wape) and _finite(contribution_exact):
            needed = (acceptance_wape - total_wape + contribution_exact) / weight
        rows.append(
            {
                "dimension": dimension,
                "bucket": str(raw_value),
                "rows": int(len(part)),
                "sum_y": sum_y,
                "sum_abs_y": sum_abs_y,
                "sum_abs_err": sum_abs_err,
                "weight_share_of_actual": weight,
                "WAPE_bucket": wape_bucket,
                "contribution_to_total_wape": contribution_exact,
                "contribution_pp": contribution_exact * 100.0 if _finite(contribution_exact) else math.nan,
                "share_of_total_error_pct": share_of_error * 100.0 if _finite(share_of_error) else math.nan,
                "WAPE_needed_for_acceptance": needed,
                "WAPE_needed_for_acceptance_pp": needed * 100.0 if _finite(needed) else math.nan,
                "acceptance_wape": acceptance_wape,
            }
        )
    rows.sort(
        key=lambda item: (
            -(item["contribution_to_total_wape"] if _finite(item["contribution_to_total_wape"]) else -1.0),
            item["bucket"],
        )
    )
    for index, row in enumerate(rows, 1):
        row["priority_by_pp"] = index
    return rows


def _relative_horizon_week(frame: pd.DataFrame, date_col: str = "Дата") -> pd.Series:
    """Номер недели горизонта внутри fold (1..N) относительно начала test-окна."""
    if date_col not in frame.columns or "fold" not in frame.columns:
        return pd.Series(["unknown"] * len(frame), index=frame.index)
    dates = pd.to_datetime(frame[date_col], errors="coerce")
    out = pd.Series(["unknown"] * len(frame), index=frame.index, dtype=object)
    for fold, idx in frame.groupby("fold").groups.items():
        fold_dates = dates.loc[idx]
        valid = fold_dates.dropna()
        if valid.empty:
            continue
        start = valid.min().normalize()
        week = ((fold_dates.dt.normalize() - start).dt.days // 7 + 1).astype("Int64")
        out.loc[idx] = week.astype(str)
        out.loc[fold_dates[fold_dates.isna()].index] = "unknown"
    return out


def _error_contribution_report(
    predictions: pd.DataFrame,
    actual_col: str,
    pred_col: str,
    requested_segments: list[str],
    acceptance_wape: float,
    run_id: str,
) -> dict[str, Any]:
    """Строит обязательный разрез вклада бакетов в общий WAPE."""
    frame = predictions.copy()
    frame[actual_col] = pd.to_numeric(frame[actual_col], errors="coerce").fillna(0.0)
    frame[pred_col] = pd.to_numeric(frame[pred_col], errors="coerce").fillna(0.0)
    total_abs_actual = float(np.abs(frame[actual_col].to_numpy(dtype=float)).sum())
    total_abs_err = float(np.abs(frame[actual_col].to_numpy(dtype=float) - frame[pred_col].to_numpy(dtype=float)).sum())
    total_wape = (total_abs_err / total_abs_actual) if total_abs_actual > 0 else math.nan
    # Horizon week bucket (relative to fold test start, 1..N).
    frame["_horizon_week"] = _relative_horizon_week(frame, "Дата")

    dimensions: list[dict[str, Any]] = []
    specs: list[tuple[str, str]] = [("fold", "fold"), ("week", "_horizon_week")]
    seen_cols: set[str] = set()
    for segment in [*requested_segments, "zero_share"]:
        column = "zero_share_bucket" if segment == "zero_share" else segment
        if column in frame.columns and column not in seen_cols:
            specs.append((f"segment:{segment}", column))
            seen_cols.add(column)
    if "is_promo" in frame.columns:
        promo = pd.to_numeric(frame["is_promo"], errors="coerce").fillna(0).astype(int)
        frame["_promo_window"] = np.where(promo.eq(1), "promo", "nonpromo")
        specs.append(("promo_window", "_promo_window"))
        for column in ("promo_type", "promo_subgroup", "promo_status"):
            if column in frame.columns:
                specs.append((f"promo_window:{column}", column))

    for name, column in specs:
        rows = _contribution_rows(frame, actual_col, pred_col, name, column, total_abs_actual, total_wape, acceptance_wape)
        contribution_sum = float(np.nansum([r["contribution_to_total_wape"] for r in rows if _finite(r["contribution_to_total_wape"])]))
        residual = (contribution_sum - total_wape) if _finite(total_wape) else math.nan
        dimensions.append(
            {
                "dimension": name,
                "bucket_column": column,
                "rows": rows,
                "contribution_sum": contribution_sum,
                "contribution_sum_pp": contribution_sum * 100.0,
                "total_wape": total_wape,
                "total_wape_pp": total_wape * 100.0 if _finite(total_wape) else math.nan,
                "residual": residual,
                "residual_pp": residual * 100.0 if _finite(residual) else math.nan,
                "acceptance_wape": acceptance_wape,
            }
        )

    # Global priority ranking across dimensions/buckets by contribution pp.
    ranked: list[dict[str, Any]] = []
    for dim in dimensions:
        rows = dim.get("rows", [])
        # Однобакетные разрезы (весь объём в одном бакете) не дают приоритета.
        if len(rows) <= 1:
            continue
        for row in rows:
            ranked.append(
                {
                    "dimension": dim["dimension"],
                    "bucket": row["bucket"],
                    "contribution_pp": row["contribution_pp"],
                    "share_of_total_error_pct": row["share_of_total_error_pct"],
                    "WAPE_bucket": row["WAPE_bucket"],
                    "WAPE_bucket_pp": (row["WAPE_bucket"] * 100.0) if _finite(row.get("WAPE_bucket")) else math.nan,
                    "WAPE_needed_for_acceptance_pp": row.get("WAPE_needed_for_acceptance_pp"),
                    "rows": row["rows"],
                    "sum_y": row["sum_y"],
                }
            )
    ranked.sort(key=lambda item: (-(item["contribution_pp"] if _finite(item["contribution_pp"]) else -1.0), item["dimension"], item["bucket"]))
    for index, row in enumerate(ranked, 1):
        row["priority_by_pp"] = index

    return {
        "run_id": run_id,
        "actual_column": actual_col,
        "predicted_column": pred_col,
        "formula": "contribution_pp(bucket) = (Σ|y|_bucket / Σ|y|_total) * WAPE_bucket * 100 = (Σ|y-yhat|_bucket / Σ|y|_total) * 100",
        "identity": "sum(contribution_to_total_wape over buckets) == WAPE_total",
        "priority_rule": "Сортировка по contribution_pp (п.п.), не по WAPE бакета.",
        "total_abs_actual": total_abs_actual,
        "total_abs_error": total_abs_err,
        "WAPE_total": total_wape,
        "WAPE_total_pp": total_wape * 100.0 if _finite(total_wape) else math.nan,
        "acceptance_wape": acceptance_wape,
        "acceptance_wape_pp": acceptance_wape * 100.0,
        "dimensions": dimensions,
        "priority_ranking": ranked[:50],
    }


def _write_error_contribution_artifacts(
    report: dict[str, Any],
    paths: dict[str, Any],
    run_id: str,
) -> dict[str, str]:
    """Сохраняет JSON/MD разрез вклада в ошибку."""
    evaluations = Path(paths["evaluations"])
    reports_dir = Path(paths["reports"])
    json_path = evaluations / f"{run_id}_error_contribution.json"
    md_path = reports_dir / f"{run_id}_error_contribution.md"
    write_json_atomic(str(json_path), report)
    lines: list[str] = []
    lines.append(f"# Вклад в ошибку: {run_id}")
    lines.append("")
    lines.append(f"- WAPE_total: {_format_number(report.get('WAPE_total_pp'))} п.п. (Σ|y-yhat|={_format_number(report.get('total_abs_error'))}, Σ|y|={_format_number(report.get('total_abs_actual'))})")
    lines.append(f"- Порог acceptance WAPE: {_format_number(report.get('acceptance_wape_pp'))} п.п.")
    lines.append(f"- Формула: `{report.get('formula')}`")
    lines.append(f"- Приоритет: {report.get('priority_rule')}")
    lines.append("")
    lines.append("## Приоритеты (по п.п. вклада)")
    lines.append("")
    lines.append("| # | Разрез | Бакет | Вклад, п.п. | Доля ошибки, % | WAPE бакета | Нужный WAPE бакета для acceptance | N | Σy |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for row in report.get("priority_ranking", []):
        lines.append(
            "| {priority_by_pp} | {dimension} | {bucket} | {contribution_pp} | {share_of_total_error_pct} | {wape_bucket} | {needed} | {rows} | {sum_y} |".format(
                priority_by_pp=row.get("priority_by_pp"),
                dimension=row.get("dimension"),
                bucket=row.get("bucket"),
                contribution_pp=_format_number(row.get("contribution_pp")),
                share_of_total_error_pct=_format_number(row.get("share_of_total_error_pct")),
                wape_bucket=_format_number((row.get("WAPE_bucket") or math.nan) * 100.0),
                needed=_format_number((row.get("WAPE_needed_for_acceptance") or math.nan) * 100.0),
                rows=row.get("rows"),
                sum_y=_format_number(row.get("sum_y")),
            )
        )
    lines.append("")
    for dim in report.get("dimensions", []):
        lines.append(f"## Разрез: {dim.get('dimension')}")
        lines.append("")
        lines.append(
            f"- сумма вкладов: {_format_number(dim.get('contribution_sum_pp'))} п.п.; WAPE_total: {_format_number(dim.get('total_wape_pp'))} п.п.; невязка: {_format_number(dim.get('residual_pp'))} п.п."
        )
        lines.append("")
        lines.append("| Приоритет | Бакет | N | Σy | Доля факта, % | WAPE бакета, % | Вклад в WAPE_total, п.п. | Доля ошибки, % | Нужный WAPE для acceptance, % |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in dim.get("rows", []):
            lines.append(
                "| {priority_by_pp} | {bucket} | {rows} | {sum_y} | {weight} | {bucket_wape} | {contribution_pp} | {share} | {needed} |".format(
                    priority_by_pp=row.get("priority_by_pp"),
                    bucket=row.get("bucket"),
                    rows=row.get("rows"),
                    sum_y=_format_number(row.get("sum_y")),
                    weight=_format_number((row.get("weight_share_of_actual") or math.nan) * 100.0),
                    bucket_wape=_format_number((row.get("WAPE_bucket") or math.nan) * 100.0),
                    contribution_pp=_format_number(row.get("contribution_pp")),
                    share=_format_number(row.get("share_of_total_error_pct")),
                    needed=_format_number((row.get("WAPE_needed_for_acceptance") or math.nan) * 100.0),
                )
            )
        lines.append("")
    write_text_atomic(str(md_path), "\n".join(lines) + "\n")
    return {"json": str(json_path), "md": str(md_path)}


def evaluate_run(
    run_id: str | None,
    segments: str | list[str],
    config_path: str = "configs/model.yaml",
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Оценивает сохранённые fold-прогнозы и обновляет журнал экспериментов."""
    report_progress(progress, 0, "ML-оценка: подготовка")
    model_config = load_yaml_config(
        config_path,
        required=("metrics", "segments", "paths", "validation"),
    )
    horizons = load_config()
    paths = model_config["paths"]
    selected = _resolve_run_id(run_id, paths)
    run_dir = f"{paths['models']}/{selected}"
    metadata = read_json(f"{run_dir}/metadata.json")
    predictions = read_parquet(f"{run_dir}/fold_predictions.parquet")
    features = read_parquet(f"{run_dir}/features.parquet")
    keys = list(model_config["validation"]["group_key"])
    predictions = _add_zero_share(predictions, features, keys)
    date_column = str(horizons["columns"]["date"])
    lost_relative = str(paths.get("lost_sales", "data/lost_sales.parquet"))
    censored_report_relative = str(
        paths.get("censored_report", "data/censored_report.json")
    )
    censor_warnings: list[str] = []
    if resolve_writable(lost_relative).is_file():
        lost = read_parquet(lost_relative)
        missing_join = [
            name
            for name in [*keys, date_column]
            if name not in predictions.columns or name not in lost.columns
        ]
        if missing_join:
            censor_warnings.append(
                "lost_sales.parquet отсутствуют ключи соединения: "
                + ", ".join(missing_join)
            )
            predictions["is_censored"] = False
        else:
            predictions = attach_censoring_flags(
                predictions, lost, keys, date_column
            )
    else:
        censor_warnings.append("lost_sales.parquet не найден; цензура не учтена")
        predictions["is_censored"] = False
    if "shortfall_qty" not in predictions.columns:
        predictions["shortfall_qty"] = 0.0
    scenario = str(metadata.get("promo_scenario", "historical")).strip().lower()
    nonpromo = scenario == "none"
    required_nonpromo = {"y_true_nonpromo", "y_pred_nonpromo"}
    if nonpromo and not required_nonpromo.issubset(predictions.columns):
        raise ValueError(
            "Для сценария без промо в fold_predictions нет non-promo факта или прогноза"
        )
    report_progress(progress, 10, "ML-оценка: расчёт метрик по фолдам")
    requested = normalize_segments(segments) or [
        item for item in model_config["segments"] if item != "zero_share"
    ]
    iterations = int(model_config["metrics"].get("bootstrap_iterations", 1000))
    seed = int(model_config["metrics"].get("bootstrap_seed", 42))
    rows: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "run_id": selected,
        "seed": metadata.get("seed"),
        "version": metadata.get("library_version"),
        "target": "non-promo" if nonpromo else metadata.get("target_column"),
        "promo_scenario": scenario,
        "return_policy": metadata.get("return_policy", "exclude_gross"),
        "wape_denominator": "abs_sum_actual",
        "segments": requested,
        "splits": [],
        "warnings": list(censor_warnings),
        "promo_windows": {},
    }
    if nonpromo:
        report["warnings"].append(
            "MASE для сценария без промо использует общий lag_7 baseline; "
            "сравнивайте его с осторожностью"
        )
    folds = sorted(predictions["fold"].unique())
    fold_count = max(1, len(folds))
    for fold_index, fold in enumerate(folds, 1):
        report_progress(
            progress,
            10 + 74 * (fold_index - 1) / fold_count,
            f"ML-оценка: fold {fold_index}/{fold_count}",
        )
        frame = predictions[predictions["fold"] == fold].copy()
        actual_col = "y_true_nonpromo" if nonpromo else "y_true"
        predicted_col = "y_pred_nonpromo" if nonpromo else "y_pred"
        lower_col = "y_lower_nonpromo" if nonpromo else "y_lower"
        upper_col = "y_upper_nonpromo" if nonpromo else "y_upper"
        actual = frame[actual_col].to_numpy()
        predicted = frame[predicted_col].to_numpy()
        baseline = frame["y_baseline"].to_numpy()
        metrics = _metric_set(actual, predicted, baseline)
        coverage = (
            interval_coverage(
                actual,
                frame[lower_col].to_numpy(),
                frame[upper_col].to_numpy(),
            )
            if {lower_col, upper_col}.issubset(frame.columns)
            else math.nan
        )
        base_metrics = _metric_set(actual, baseline, baseline)
        delta_low, delta_high = paired_bootstrap_delta(
            actual, predicted, baseline, iterations, seed + int(fold)
        )
        for metric_name in ("wape", "mase", "mae", "rmse"):
            if metric_name == "mase":
                low, high = bootstrap_mase_ci(
                    actual, predicted, baseline, iterations, seed + int(fold)
                )
            elif metric_name == "wape":
                low, high = bootstrap_ci(actual, predicted, wape, iterations, seed + int(fold))
            elif metric_name == "mae":
                low, high = bootstrap_ci(actual, predicted, mae, iterations, seed + int(fold))
            else:
                low, high = bootstrap_ci(actual, predicted, rmse, iterations, seed + int(fold))
            rows.append(
                {
                    "модель": metadata.get("candidate", "lightgbm"),
                    "разбиение": f"fold {fold}",
                    "метрика": metric_name,
                    "значение": metrics[metric_name],
                    "95% низ": low,
                    "95% верх": high,
                    "Δ к baseline": metrics[metric_name] - base_metrics[metric_name],
                    "Δ 95% низ": delta_low if metric_name == "wape" else math.nan,
                    "Δ 95% верх": delta_high if metric_name == "wape" else math.nan,
                    "покрытие 80%": coverage,
                    "время обучения": _fold_time(metadata, int(fold)),
                    "версия": metadata.get("library_version"),
                    "seed": metadata.get("seed"),
                }
            )
        report["splits"].append(
            {
                "fold": int(fold),
                "metrics": metrics,
                "baseline": base_metrics,
                "coverage": coverage,
                "delta_wape_ci": [delta_low, delta_high],
            }
        )
        for segment in requested:
            column = "zero_share_bucket" if segment == "zero_share" else segment
            if column not in frame:
                report["warnings"].append(f"Сегмент отсутствует в прогнозах: {segment}")
                continue
            for value, part in frame.groupby(column, dropna=False):
                if len(part) < 5:
                    continue
                part_actual = part[actual_col].to_numpy()
                part_pred = part[predicted_col].to_numpy()
                part_base = part["y_baseline"].to_numpy()
                part_metrics = _metric_set(part_actual, part_pred, part_base)
                part_base_metrics = _metric_set(part_actual, part_base, part_base)
                rows.append(
                    {
                        "модель": metadata.get("candidate", "lightgbm"),
                        "разбиение": f"fold {fold} / {segment}={value}",
                        "метрика": "wape",
                        "значение": part_metrics["wape"],
                        "95% низ": math.nan,
                        "95% верх": math.nan,
                        "Δ к baseline": part_metrics["wape"] - part_base_metrics["wape"],
                        "Δ 95% низ": math.nan,
                        "Δ 95% верх": math.nan,
                        "покрытие 80%": math.nan,
                        "время обучения": None,
                        "версия": metadata.get("library_version"),
                        "seed": metadata.get("seed"),
                    }
                )
        report_progress(
            progress,
            10 + 74 * fold_index / fold_count,
            f"ML-оценка: fold {fold_index}/{fold_count} завершён",
        )
    report["rows"] = rows
    report["bias_diagnostics"] = _bias_diagnostics(predictions, metadata, keys)
    forecast_stage = _forecast_stage_diagnostics(selected, paths)
    if forecast_stage:
        report["bias_diagnostics"]["forecast_stages"] = forecast_stage
    promo_evaluation = _promo_window_evaluation(predictions, model_config, scenario)
    promo_evaluation["run_id"] = selected
    promo_eval_path = Path(paths["evaluations"]) / f"{selected}_promo_evaluation.json"
    write_json_atomic(str(promo_eval_path), promo_evaluation)
    report["promo_windows"] = promo_evaluation["windows"]
    report["promo_evaluation_path"] = str(promo_eval_path)
    if promo_evaluation.get("warning"):
        report["warnings"].append(promo_evaluation["warning"])

    actual_col = "y_true_nonpromo" if nonpromo else "y_true"
    pred_col = "y_pred_nonpromo" if nonpromo else "y_pred"
    if resolve_writable(lost_relative).is_file():
        censored_report = refresh_censored_report(
            predictions,
            lost_sales_path=lost_relative,
            report_path=censored_report_relative,
            actual_col=actual_col,
            pred_col=pred_col,
            run_id=selected,
        )
        report["censored_diagnostics"] = censored_report.get("diagnostics", {})
        report["censored_report_path"] = censored_report["artifacts"]["censored_report"]
    else:
        report["censored_diagnostics"] = {"status": "missing_artifact"}
        report["censored_report_path"] = str(resolve_writable(censored_report_relative))
    if report["censored_diagnostics"].get("status") != "ok":
        report["warnings"].append(
            "Диагностика нецензурированных строк недоступна: проверьте lost_sales.parquet"
        )

    report_progress(progress, 90, "ML-оценка: запись отчёта")
    handle = _load_experiments(paths["experiments"])
    record = handle.setdefault("runs", {}).setdefault(selected, {})
    previous = int(record.get("test_access_count", 0))
    record["test_access_count"] = previous + 1
    record["last_test_access"] = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    if previous:
        report["warnings"].append(
            "Повторное обращение к тесту: риск переобучения на тестовое окно"
        )
    record["evaluation"] = report
    write_json_atomic(paths["experiments"], handle)
    actual_col = "y_true_nonpromo" if nonpromo else "y_true"
    pred_col = "y_pred_nonpromo" if nonpromo else "y_pred"
    acceptance_wape = float(
        model_config.get("acceptance", {}).get("wape_max", 0.35)
    )
    # Метрики по неделям горизонта (1..N) относительно начала test-окна fold.
    pred_hw = predictions.copy()
    pred_hw["_horizon_week_num"] = _relative_horizon_week(pred_hw, "Дата")
    hw_rows: list[dict[str, Any]] = []
    for hw, part in pred_hw.groupby("_horizon_week_num", dropna=False):
        actual = pd.to_numeric(part[actual_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        predv = pd.to_numeric(part[pred_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        a_sum = float(np.abs(actual).sum())
        p_sum = float(predv.sum())
        hw_rows.append({
            "run_id": selected,
            "horizon_week": str(hw),
            "rows": int(len(part)),
            "sum_actual": float(actual.sum()),
            "sum_pred": p_sum,
            "wape": float(np.abs(actual - predv).sum() / a_sum) if a_sum else math.nan,
            "bias": float((p_sum - float(actual.sum())) / a_sum) if a_sum else math.nan,
            "fill_rate": float(min(1.0, p_sum / a_sum) * 100.0) if a_sum else math.nan,
        })
    hw_rows.sort(key=lambda r: (999 if r["horizon_week"] == "unknown" else int(r["horizon_week"])))
    report["metrics_by_horizon_week"] = hw_rows
    report["validation_schema"] = {
        "schema_id": "validation_schema_v2_horizon_weeks_1_6",
        "test_window_weeks": int(model_config.get("validation", {}).get("test_window_weeks", 1)),
        "horizon_week_definition": "relative to fold test start (1..N)",
        "note": "Схемы с test_window_weeks=1 несравнимы с v2 (horizon 1..6).",
    }
    hw_path = Path(f"{paths['evaluations']}/{selected}_metrics_by_horizon_week.csv")
    write_text_atomic(str(hw_path), pd.DataFrame(hw_rows).to_csv(index=False))
    report["metrics_by_horizon_week_path"] = str(hw_path)

    report_progress(progress, 96, "ML-оценка: вклад в ошибку")
    error_contribution = _error_contribution_report(
        predictions,
        actual_col=actual_col,
        pred_col=pred_col,
        requested_segments=requested,
        acceptance_wape=acceptance_wape,
        run_id=selected,
    )
    error_contribution_paths = _write_error_contribution_artifacts(
        error_contribution, paths, selected
    )
    report["error_contribution"] = error_contribution
    report["error_contribution_paths"] = error_contribution_paths
    # Контроль DoD: сумма вкладов по каждому разрезу должна совпасть с WAPE_total.
    for dim in error_contribution.get("dimensions", []):
        residual = abs(float(dim.get("residual") or 0.0))
        if residual >= 1e-9:
            raise ValueError(
                f"Невязка вклада в ошибку для разреза {dim.get('dimension')}: {residual}"
            )
    write_json_atomic(f"{paths['evaluations']}/{selected}.json", report)
    # Разрезы WAPE по ФорматТТ и Канал продаж (и другим сегментам) для аудита.
    segment_rows = []
    for row in rows:
        if row.get("метрика") == "wape" and " / " in str(row.get("разбиение", "")):
            split, seg = str(row["разбиение"]).split(" / ", 1)
            name, _, value = seg.partition("=")
            segment_rows.append({
                "run_id": selected,
                "fold": split,
                "segment": name,
                "segment_value": value,
                "wape": row.get("значение"),
                "delta_vs_baseline": row.get("Δ к baseline"),
            })
    actual_col = "y_true_nonpromo" if nonpromo else "y_true"
    predicted_col = "y_pred_nonpromo" if nonpromo else "y_pred"
    focus = _focus_segments(horizons, model_config)
    overall, by_segment = _segment_summary(
        predictions, actual_col, predicted_col, focus
    )
    weight_categories = _weight_categories(predictions, horizons)
    comparison = _kg_comparison(
        predictions,
        metadata,
        paths,
        horizons,
        model_config,
        actual_col,
        predicted_col,
    )
    grain = model_config.get("target", {}).get("grain") or metadata.get("grain")
    segment_metrics = {
        "run_id": selected,
        "metric": metadata.get("metric"),
        "segments": segment_rows,
        "focus_segments": [column for column, _ in focus],
        "focus_segments_display": [label for _, label in focus],
        "format_note": "Формат ТТ (РЦ vs розница) — категории, не числа",
        "overall": overall,
        "by_segment": by_segment,
        "weight_categories": weight_categories,
        "grain": grain,
        "grain_source": "target.grain",
        "delivery_address_treatment": "categorical_key_no_numeric_encoding",
    }
    run_segment_path = Path(paths["evaluations"]) / f"{selected}_segment_metrics.json"
    segment_path = Path(paths["evaluations"]) / "segment_metrics.json"
    write_json_atomic(str(run_segment_path), segment_metrics)
    write_json_atomic(str(segment_path), segment_metrics)
    metric_choice_path = Path(paths["reports"]) / "metric_choice.md"
    metric_choice = _write_metric_choice(
        metric_choice_path,
        selected,
        metadata.get("metric"),
        grain,
        overall,
        by_segment,
        weight_categories,
        comparison,
    )
    report["segment_metrics_path"] = str(run_segment_path)
    report["segment_metrics_canonical_path"] = str(segment_path)
    report["segment_metrics"] = segment_metrics
    report["metric_choice_path"] = str(metric_choice_path)
    report["metric_choice"] = metric_choice
    report_progress(progress, 100, "ML-оценка: готово")
    return report


def _load_experiments(relative: str) -> dict[str, Any]:
    """Читает журнал экспериментов или создаёт пустую структуру."""
    try:
        payload = read_json(relative)
    except ValueError:
        return {"runs": {}}
    if not isinstance(payload, dict) or "runs" not in payload:
        return {"runs": {}}
    return payload
