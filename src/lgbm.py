from __future__ import annotations

"""LightGBM-обучение и оценка на единой rolling-origin схеме."""

import math
from typing import Any

import pandas as pd

from ml.evaluate import evaluate_run
from ml.train import train_run
from src.registry import register_run
from storage import load_yaml_config, read_parquet, write_json_atomic

DATE = "Дата"


def _mean_metric(report: dict[str, Any], name: str) -> float:
    """Считает среднее значение метрики по фолдам."""
    values = [
        float(item["metrics"][name])
        for item in report.get("splits", [])
        if name in item.get("metrics", {})
    ]
    return float(sum(values) / len(values)) if values else math.nan


def _history_days(features: pd.DataFrame) -> int:
    """Возвращает длину истории обучающей витрины в днях."""
    dates = pd.to_datetime(features.get(DATE), errors="coerce").dropna()
    if dates.empty:
        return 0
    return int((dates.max().normalize() - dates.min().normalize()).days) + 1


def run_lgbm(
    config_path: str = "configs/model.yaml",
    seed: int | None = None,
    input_path: str | None = None,
    metric: str | None = None,
) -> dict[str, Any]:
    """Обучает LightGBM, считает метрики и сохраняет полный набор артефактов.

    Args:
        config_path: конфигурация с параметрами, grid и validation.
        seed: переопределение seed; по умолчанию берётся из конфигурации.
        input_path: необязательный путь к факту.
        metric: необязательная метрика модели.

    Returns:
        Сводка с run_id, метриками, сэмплированием и путями артефактов.

    Raises:
        ValueError: конфигурация, данные или фолды не позволяют обучить модель.
    """
    config = load_yaml_config(
        config_path,
        required=(
            "data",
            "target",
            "validation",
            "model",
            "features",
            "paths",
            "metrics",
            "segments",
        ),
    )
    chosen_seed = int(seed if seed is not None else config["model"].get("seed", 42))
    trained = train_run(
        config_path=config_path,
        seed=chosen_seed,
        input_path=input_path,
        metric=metric,
    )
    run_id = str(trained["run_id"])
    model_dir = f"{config['paths']['models']}/{run_id}"
    features = read_parquet(f"{model_dir}/features.parquet")
    rows = int(len(features))
    history_days = _history_days(features)
    sampling = trained.get("metadata", {}).get("sampling", {})
    sampling_flag = bool(sampling.get("illustrative", False))
    evaluation = evaluate_run(
        run_id,
        list(config.get("segments", [])),
        config_path=config_path,
    )
    metadata = trained.get("metadata", {})
    grid = config["model"].get("tuning", {}).get("grid", {})
    fold_params = [
        {"fold": item.get("fold"), "params": item.get("params", {})}
        for item in metadata.get("fold_metrics", [])
    ]
    params_payload = {
        "run_id": run_id,
        "candidate": "lightgbm",
        "seed": chosen_seed,
        "metric": metadata.get("metric"),
        "params": metadata.get("params", {}),
        "grid": grid,
        "tuning": config["model"].get("tuning", {}),
        "fold_params": fold_params,
        "num_threads": config["model"].get("num_threads"),
        "deterministic": config["model"].get("deterministic"),
        "rolling_origin": config["validation"],
        "censoring_days": config["target"].get("censoring_days"),
        "training_rows": rows,
        "history_days": history_days,
        "sampling": sampling,
        "sampling_flag": sampling_flag,
        "warnings": list(trained.get("warnings", [])),
    }
    write_json_atomic(f"{model_dir}/params.json", params_payload)
    registry = register_run(run_id, config_path=config_path, status="trained")
    metrics = {
        "wape": _mean_metric(evaluation, "wape"),
        "mase": _mean_metric(evaluation, "mase"),
        "mae": _mean_metric(evaluation, "mae"),
        "rmse": _mean_metric(evaluation, "rmse"),
    }
    warnings = list(trained.get("warnings", [])) + list(evaluation.get("warnings", []))
    notes = [
        f"Строк обучения: {rows}",
        f"Дней истории: {history_days}",
        f"Сэмплирование: {'да' if sampling_flag else 'нет'}",
        f"Bootstrap: {config['metrics'].get('bootstrap_iterations', 1000)} итераций, "
        f"seed {config['metrics'].get('bootstrap_seed', 42)}",
    ]
    summary_rows = [
        {
            "run_id": run_id,
            "метрика": metadata.get("metric"),
            "строк обучения": rows,
            "дней истории": history_days,
            "сэмплирование": "да" if sampling_flag else "нет",
            "WAPE (среднее)": metrics["wape"],
            "MASE (среднее)": metrics["mase"],
            "MAE (среднее)": metrics["mae"],
            "RMSE (среднее)": metrics["rmse"],
            "модель": f"{model_dir}/model.txt",
            "параметры": f"{model_dir}/params.json",
            "оценка": f"{config['paths']['evaluations']}/{run_id}.json",
        }
    ]
    return {
        "title": "LightGBM-обучение и оценка",
        "rows": summary_rows,
        "runs": summary_rows,
        "warnings": warnings,
        "notes": notes,
        "run_id": run_id,
        "registry": registry,
        "metadata": {
            "run_id": run_id,
            "training_rows": rows,
            "history_days": history_days,
            "sampling": sampling,
            "sampling_flag": sampling_flag,
            "metrics": metrics,
            "params": f"{model_dir}/params.json",
            "evaluation": f"{config['paths']['evaluations']}/{run_id}.json",
            "output": f"{model_dir}/fold_predictions.parquet",
            "registry": registry,
        },
        "evaluation": evaluation,
    }
