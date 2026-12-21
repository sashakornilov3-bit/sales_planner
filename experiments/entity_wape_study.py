from __future__ import annotations

"""Честное исследование WAPE на уровне клиент × SKU × неделя.

Не меняет grain, фолды и определение метрики. Каждый вариант обучается
на тех же rolling-origin окнах, что и контрольный P3-запуск.
"""

import argparse
import copy
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ml.evaluate import bias, wape
from storage import (
    load_yaml_config,
    read_json,
    read_parquet,
    write_json_atomic,
    write_text_atomic,
)
from workflow import run_ml_evaluate, run_ml_train

LEVEL_GROUPS = {
    "entity_week": ["Клиент", "Номенклатура", "Дата", "fold"],
    "client_week": ["Клиент", "Дата", "fold"],
    "portfolio_week": ["Дата", "fold"],
}
ACTUAL = "y_true_nonpromo"
PREDICTED = "y_pred_raw"


def _merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Рекурсивно объединяет конфиг, заменяя objective_params целиком."""
    result = copy.deepcopy(base)
    for key, value in patch.items():
        if key == "objective_params" or not isinstance(value, dict):
            result[key] = copy.deepcopy(value)
        elif isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _variant_config(
    base_config: str, name: str, overrides: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Пишет эффективный конфиг варианта и возвращает его путь."""
    config = _merge(load_yaml_config(base_config), overrides)
    relative = f"data/.entity_study_{name}.yaml"
    path = write_text_atomic(
        relative, yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
    )
    return str(path), config


def _level_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    """Считает mean-of-fold WAPE и bias на трёх уровнях агрегации."""
    result: dict[str, Any] = {}
    for level, group in LEVEL_GROUPS.items():
        grouped = predictions.groupby(group, sort=False)[[ACTUAL, PREDICTED]].sum()
        folds: list[dict[str, Any]] = []
        for fold, part in grouped.groupby(level="fold", sort=True):
            actual = part[ACTUAL].to_numpy(dtype=float)
            predicted = part[PREDICTED].to_numpy(dtype=float)
            folds.append(
                {
                    "fold": int(fold),
                    "wape": wape(actual, predicted),
                    "bias": bias(actual, predicted),
                    "actual_sum": float(np.nansum(actual)),
                    "pred_sum": float(np.nansum(predicted)),
                }
            )
        result[level] = {
            "wape_mean": float(np.mean([item["wape"] for item in folds])),
            "bias_mean": float(np.mean([item["bias"] for item in folds])),
            "folds": folds,
        }
    return result


def _bootstrap_ci(
    predictions: pd.DataFrame, iterations: int, seed: int
) -> dict[str, float]:
    """Bootstrap CI для mean-of-fold entity WAPE (ресемплинг строк внутри фолда)."""
    grouped = (
        predictions.groupby(LEVEL_GROUPS["entity_week"], sort=False)[[ACTUAL, PREDICTED]]
        .sum()
        .reset_index()
    )
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(iterations):
        fold_wapes = []
        for _, part in grouped.groupby("fold", sort=True):
            actual = part[ACTUAL].to_numpy(dtype=float)
            predicted = part[PREDICTED].to_numpy(dtype=float)
            picked = rng.integers(0, len(part), len(part))
            fold_wapes.append(wape(actual[picked], predicted[picked]))
        values.append(float(np.mean(fold_wapes)))
    return {
        "low": float(np.percentile(values, 2.5)),
        "high": float(np.percentile(values, 97.5)),
        "iterations": int(iterations),
        "seed": int(seed),
    }


def _allocation_diagnostic(
    run_id: str, predictions: pd.DataFrame, window_weeks: int, prior_weight: float
) -> dict[str, Any]:
    """Проверяет two-stage: итог клиента × обученные доли SKU."""
    folds = read_json(f"data/models/{run_id}/folds.json")["folds"]
    history = read_parquet(f"data/models/{run_id}/features.parquet")
    keys = ["Клиент", "Номенклатура"]
    values: list[float] = []
    for fold in folds:
        start = pd.Timestamp(fold["train_end"]) - pd.Timedelta(weeks=window_weeks)
        past = history[
            (history["Дата"] <= pd.Timestamp(fold["train_end"]))
            & (history["Дата"] > start)
        ]
        entity = past.groupby(keys)["y"].sum().rename("_entity").reset_index()
        sku_category = past[["Номенклатура", "Категория"]].drop_duplicates()
        entity = entity.merge(sku_category, on="Номенклатура", how="left")
        parent = past.groupby("Клиент")["y"].sum().rename("_parent").reset_index()
        shares = entity.merge(parent, on="Клиент", how="left")
        prior = (
            past.groupby(["Клиент", "Категория"])["y"]
            .sum()
            .rename("_category")
            .reset_index()
        )
        category_total = (
            past.groupby("Клиент")["y"].sum().rename("_cat_parent").reset_index()
        )
        prior = prior.merge(category_total, on="Клиент", how="left")
        prior["_prior"] = np.where(
            prior["_cat_parent"] > 0,
            prior["_category"] / prior["_cat_parent"],
            0.0,
        )
        shares = shares.merge(
            prior[["Клиент", "Категория", "_prior"]],
            on=["Клиент", "Категория"],
            how="left",
        )
        shares["_share"] = np.where(
            shares["_parent"] > 0,
            (shares["_entity"] + prior_weight * shares["_prior"])
            / (shares["_parent"] + prior_weight),
            0.0,
        )
        test = predictions[predictions["fold"] == fold["fold"]].copy()
        test = test.merge(shares[keys + ["_share"]], on=keys, how="left")
        test["_share"] = test["_share"].fillna(0.0)
        client_total = test.groupby(["Дата", "Клиент"])[PREDICTED].transform("sum")
        test["_allocated"] = client_total * test["_share"]
        actual = test[ACTUAL].to_numpy(dtype=float)
        values.append(wape(actual, test["_allocated"].to_numpy(dtype=float)))
    return {
        "wape_mean": float(np.mean(values)),
        "folds": [{"fold": i + 1, "wape": float(value)} for i, value in enumerate(values)],
        "note": "Диагностика: итог клиента из модели + обученные доли SKU; не production-прогноз.",
    }


def _run_variant(
    grid: dict[str, Any], variant: dict[str, Any], seed: int
) -> dict[str, Any]:
    """Обучает и оценивает один вариант сетки."""
    name = str(variant["name"])
    path, _ = _variant_config(
        str(grid["base_config"]), name, dict(variant.get("overrides") or {})
    )
    trained = run_ml_train(config_path=path, seed=seed, as_of=grid["as_of"])
    run_id = str(trained["run_id"])
    predictions = read_parquet(f"data/models/{run_id}/fold_predictions.parquet")
    metrics = _level_metrics(predictions)
    return {
        "name": name,
        "seed": int(seed),
        "run_id": run_id,
        "config_path": path,
        "metrics": metrics,
        "bootstrap": _bootstrap_ci(
            predictions,
            int(grid.get("bootstrap_iterations", 1000)),
            int(grid.get("bootstrap_seed", 42)),
        ),
    }


def _verdict(grid: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    """Фиксирует честный стоп-критерий без подгонки метрики."""
    target = float(grid["target_wape"])
    best = min(results, key=lambda item: item["metrics"]["entity_week"]["wape_mean"])
    folds = best["metrics"]["entity_week"]["folds"]
    max_fold = max(float(item["wape"]) for item in folds)
    bias = abs(float(best["metrics"]["client_week"]["bias_mean"]))
    passed = (
        best["metrics"]["entity_week"]["wape_mean"] < target
        and max_fold <= float(grid["max_fold_wape"])
        and bias <= float(grid["bias_limit"])
    )
    reason = (
        "Цель достигнута на честных фолдах"
        if passed
        else "15% на client×SKU×week не достигнуты при сохранённых фолдах и grain"
    )
    return {
        "status": "pass" if passed else "fail",
        "best_variant": best["name"],
        "best_run_id": best["run_id"],
        "entity_wape": best["metrics"]["entity_week"]["wape_mean"],
        "max_fold_wape": max_fold,
        "client_bias": bias,
        "reason": reason,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    """Готовит человекочитаемый отчёт с пофолдовыми значениями."""
    lines = [
        "# WAPE: клиент × SKU × неделя",
        "",
        f"Срез: {report['grid']['as_of']}; grain и фолды не менялись.",
        "",
        "| Вариант | run_id | seed | entity WAPE | client WAPE | portfolio WAPE | bias | CI 95% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["variants"]:
        metrics = item["metrics"]
        lines.append(
            "| {name} | {run} | {seed} | {entity:.4f} | {client:.4f} | {portfolio:.4f} | {bias:+.4f} | [{low:.4f}, {high:.4f}] |".format(
                name=item["name"],
                run=item["run_id"],
                seed=item["seed"],
                entity=metrics["entity_week"]["wape_mean"],
                client=metrics["client_week"]["wape_mean"],
                portfolio=metrics["portfolio_week"]["wape_mean"],
                bias=metrics["client_week"]["bias_mean"],
                low=item["bootstrap"]["low"],
                high=item["bootstrap"]["high"],
            )
        )
    verdict = report["verdict"]
    lines += [
        "",
        f"**Итог: {verdict['status'].upper()}** — {verdict['reason']}.",
        f"Лучший честный результат: {verdict['entity_wape']:.4f} "
        f"({verdict['best_variant']}, {verdict['best_run_id']}).",
        "",
        "## Фолды лучшего варианта",
        "",
        "| Fold | entity WAPE |",
        "|---:|---:|",
    ]
    for item in report["best_folds"]:
        lines.append(f"| {item['fold']} | {item['wape']:.4f} |")
    allocation = report.get("allocation") or {}
    if allocation:
        lines += [
            "",
            "## Диагностика распределения",
            "",
            f"Итог клиента + обученные доли SKU: WAPE {allocation['wape_mean']:.4f} "
            "(не является управленческим прогнозом).",
        ]
    lines.append("")
    return "\n".join(lines)


def run_study(
    config_path: str = "configs/entity_wape_grid.yaml",
    variants: list[str] | None = None,
    skip_seeds: bool = False,
) -> dict[str, Any]:
    """Прогоняет сетку, проверяет лучший конфиг на seeds и пишет отчёты."""
    grid = load_yaml_config(config_path)
    selected = [
        variant
        for variant in grid["variants"]
        if variants is None or str(variant["name"]) in variants
    ]
    if not selected:
        raise ValueError("Не выбрано ни одного варианта сетки")
    results = [
        _run_variant(grid, variant, int(grid["seeds"][0])) for variant in selected
    ]
    best_name = min(
        results, key=lambda item: item["metrics"]["entity_week"]["wape_mean"]
    )["name"]
    best_variant = next(item for item in selected if item["name"] == best_name)
    seed_checks: list[dict[str, Any]] = []
    if not skip_seeds:
        for seed in grid["seeds"][1:]:
            seed_checks.append(_run_variant(grid, best_variant, int(seed)))
    all_results = results + seed_checks
    verdict = _verdict(grid, all_results)
    best = min(
        all_results, key=lambda item: item["metrics"]["entity_week"]["wape_mean"]
    )
    run_ml_evaluate(
        config_path=str(grid["base_config"]), run_id=best["run_id"], segments=[]
    )
    allocation = _allocation_diagnostic(
        best["run_id"],
        read_parquet(f"data/models/{best['run_id']}/fold_predictions.parquet"),
        int(grid.get("allocation_window_weeks", 12)),
        float(grid.get("allocation_prior_weight", 50.0)),
    )
    report = {
        "title": "Исследование WAPE client×SKU×week",
        "grid": grid,
        "variants": all_results,
        "best_folds": best["metrics"]["entity_week"]["folds"],
        "allocation": allocation,
        "verdict": verdict,
    }
    write_json_atomic("experiments/entity_wape_study.json", report)
    write_text_atomic("experiments/entity_wape_study.md", _render_markdown(report))
    return report


def main(argv: list[str] | None = None) -> int:
    """Точка входа: python -m experiments.entity_wape_study."""
    parser = argparse.ArgumentParser(description="Сетка WAPE на client×SKU×week")
    parser.add_argument("--config", default="configs/entity_wape_grid.yaml")
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--skip-seeds", action="store_true")
    args = parser.parse_args(argv)
    report = run_study(args.config, args.variants, args.skip_seeds)
    verdict = report["verdict"]
    print(
        f"{verdict['status'].upper()}: {verdict['reason']}. "
        f"Лучший WAPE={verdict['entity_wape']:.4f} ({verdict['best_run_id']})"
    )
    print("Отчёты: experiments/entity_wape_study.json, experiments/entity_wape_study.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
