from __future__ import annotations

"""Метрики, сегментные срезы и bootstrap-интервалы ML-модели."""

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ml.progress import ProgressCallback, report_progress
from storage import load_config, load_yaml_config, read_json, read_parquet, write_json_atomic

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
    """Категоризует долю нулей в ряду."""
    if pd.isna(value):
        return "не указано"
    share = float(value)
    if share > 0.6:
        return ">60%"
    if share > 0.3:
        return "30-60%"
    return "<=30%"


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
    }


def _resolve_run_id(run_id: str | None, paths: dict[str, Any]) -> str:
    """Берёт явный run_id или последнюю обученную модель."""
    if run_id:
        return run_id
    latest = read_json(str(paths["latest_model"]))
    value = latest.get("run_id") if isinstance(latest, dict) else None
    if not value:
        raise ValueError("В latest_model.json нет run_id")
    return str(value)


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
    load_config()
    paths = model_config["paths"]
    selected = _resolve_run_id(run_id, paths)
    run_dir = f"{paths['models']}/{selected}"
    metadata = read_json(f"{run_dir}/metadata.json")
    predictions = read_parquet(f"{run_dir}/fold_predictions.parquet")
    features = read_parquet(f"{run_dir}/features.parquet")
    keys = list(model_config["validation"]["group_key"])
    predictions = _add_zero_share(predictions, features, keys)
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
        "segments": requested,
        "splits": [],
        "warnings": [],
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
    write_json_atomic(f"{paths['evaluations']}/{selected}.json", report)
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
