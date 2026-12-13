from __future__ import annotations

"""Метрики, сегментные срезы и bootstrap-интервалы ML-модели."""

import math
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


def _metric_set(actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray) -> dict[str, float]:
    """Считает набор метрик."""
    return {
        "wape": wape(actual, predicted),
        "mase": mase(actual, predicted, baseline),
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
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
