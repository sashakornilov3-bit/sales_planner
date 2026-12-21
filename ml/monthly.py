from __future__ import annotations

"""Агрегированный месячный контур: KPI «портфель × месяц» без entity-модели."""

import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from ml.progress import ProgressCallback, report_progress
from storage import (
    load_yaml_config,
    read_parquet,
    resolve_writable,
    write_json_atomic,
)

DATE = "Дата"
DEFAULT_CONFIG = "configs/model_monthly.yaml"


def _full_months(dates: pd.Series) -> pd.PeriodIndex:
    """Возвращает только календарные месяцы, полностью покрытые историей."""
    clean = pd.to_datetime(dates, errors="coerce").dropna()
    if clean.empty:
        raise ValueError("[НЕДОСТАТОЧНО ДАННЫХ] нет валидных дат")
    last = clean.max().normalize().to_period("M")
    if clean.max().normalize().day != clean.max().normalize().days_in_month:
        last -= 1
    return pd.period_range(clean.min().normalize().to_period("M"), last, freq="M")


def _monthly_series(
    frame: pd.DataFrame,
    target_column: str,
    group_column: str | None = None,
) -> pd.DataFrame:
    """Агрегирует факт до полных календарных месяцев."""
    required = [DATE, target_column] + ([group_column] if group_column else [])
    absent = [name for name in required if name not in frame.columns]
    if absent:
        raise ValueError(f"Для месячного контура нет колонок: {', '.join(absent)}")
    work = frame.copy()
    work[DATE] = pd.to_datetime(work[DATE], errors="coerce")
    work[target_column] = pd.to_numeric(work[target_column], errors="coerce").fillna(0.0)
    work = work[work[DATE].notna()]
    if work.empty:
        raise ValueError("[НЕДОСТАТОЧНО ДАННЫХ] после разбора дат нет строк")
    months = _full_months(work[DATE])
    work["month"] = work[DATE].dt.to_period("M")
    work = work[work["month"].isin(months)]
    if work.empty:
        raise ValueError("[НЕДОСТАТОЧНО ДАННЫХ] нет полных календарных месяцев")
    group = ["month"] + ([group_column] if group_column else [])
    result = work.groupby(group, sort=True, dropna=False)[target_column].sum().reset_index()
    if not group_column:
        full_index = pd.DataFrame({"month": months})
        result = full_index.merge(result, on="month", how="left")
        result[target_column] = result[target_column].fillna(0.0)
        if (result[target_column] <= 0).any():
            raise ValueError(
                "[НЕДОСТАТОЧНО ДАННЫХ] в месячном ряде есть нулевые/отрицательные значения; "
                "ETS с мультипликативной сезонностью требует положительных объёмов"
            )
    return result


def _forecast_one(series: np.ndarray, monthly_cfg: dict[str, Any]) -> float:
    """Одномесячный прогноз ETS по истории, доступной на момент среза."""
    method = str(monthly_cfg.get("method", "ets")).strip().lower()
    if method != "ets":
        raise ValueError(f"Неизвестный метод месячного прогноза: {method}")
    trend_raw = str(monthly_cfg.get("trend", "none")).strip().lower()
    trend = {"none": None, "add": "add"}.get(trend_raw)
    if trend is None and trend_raw != "none":
        raise ValueError(f"Неизвестный тип тренда месячного ETS: {trend_raw}")
    seasonal_raw = str(monthly_cfg.get("seasonal", "mul")).strip().lower()
    seasonal = {"none": None, "add": "add", "mul": "mul"}.get(seasonal_raw)
    if seasonal is None and seasonal_raw != "none":
        raise ValueError(f"Неизвестная сезонность месячного ETS: {seasonal_raw}")
    periods = int(monthly_cfg.get("seasonal_periods", 12))
    values = np.asarray(series, dtype=float)
    if not np.isfinite(values).all() or len(values) < periods + 2:
        raise ValueError(
            f"[НЕДОСТАТОЧНО ДАННЫХ] для ETS нужно минимум {periods + 2} месяцев истории"
        )
    with warnings.catch_warnings():
        # Оптимизатор ETS иногда не сходится на коротких/стабильных рядах,
        # но возвращает корректную точку прогноза.
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit = ExponentialSmoothing(
            values,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=periods,
            initialization_method="estimated",
        ).fit(optimized=True)
    return float(np.asarray(fit.forecast(1))[0])


def _backtest_series(
    table: pd.DataFrame,
    target_column: str,
    validation: dict[str, Any],
    monthly_cfg: dict[str, Any],
    group_value: str | None = None,
) -> dict[str, Any]:
    """Прогоняет месячный rolling-origin по одному ряду."""
    n_folds = int(validation.get("n_folds", 6))
    min_train_months = int(validation.get("min_train_months", 18))
    test_months = int(validation.get("test_window_months", 1))
    step_months = int(validation.get("step_months", 1))
    if min(n_folds, min_train_months, test_months, step_months) < 1:
        raise ValueError("Параметры месячного backtest должны быть положительными")
    months = table["month"].tolist()
    if len(months) < min_train_months + test_months:
        raise ValueError(
            "[НЕДОСТАТОЧНО ДАННЫХ] нужно минимум "
            f"{min_train_months} месяцев обучения и {test_months} тестовых; "
            f"доступно {len(months)}"
        )
    last_index = len(months) - test_months
    indexes = [last_index - index * step_months for index in range(n_folds)]
    if indexes[-1] < min_train_months:
        raise ValueError(
            "[НЕДОСТАТОЧНО ДАННЫХ] для всех фолдов нужно минимум "
            f"{min_train_months} месяцев обучения"
        )
    values = table[target_column].to_numpy(dtype=float)
    folds: list[dict[str, Any]] = []
    for fold_number, start in enumerate(sorted(indexes), 1):
        history = values[:start]
        actual = values[start : start + test_months]
        predicted = np.asarray(
            [_forecast_one(history, monthly_cfg) for _ in range(test_months)],
            dtype=float,
        )
        if (actual <= 0).any():
            raise ValueError(
                "[НЕДОСТАТОЧНО ДАННЫХ] тестовый месяц с нулевым объёмом не может быть KPI"
            )
        folds.append(
            {
                "fold": fold_number,
                "months": [str(month) for month in months[start : start + test_months]],
                "actual": float(np.nansum(actual)),
                "predicted": float(np.nansum(predicted)),
                "wape": float(np.abs(actual - predicted).sum() / actual.sum()),
                "bias": float((predicted.sum() - actual.sum()) / actual.sum()),
            }
        )
    actual_all = np.asarray([item["actual"] for item in folds])
    pred_all = np.asarray([item["predicted"] for item in folds])
    payload: dict[str, Any] = {
        "group": group_value,
        "folds": folds,
        "wape_mean": float(np.mean([item["wape"] for item in folds])),
        "wape_pooled": float(np.abs(actual_all - pred_all).sum() / actual_all.sum()),
        "bias_mean": float(np.mean([item["bias"] for item in folds])),
        "bias_pooled": float((pred_all.sum() - actual_all.sum()) / actual_all.sum()),
        "actual_sum": float(actual_all.sum()),
        "predicted_sum": float(pred_all.sum()),
        "rows": int(len(folds) * test_months),
    }
    return payload


def _acceptance(payload: dict[str, Any], acceptance: dict[str, Any]) -> dict[str, Any]:
    """Добавляет порог и статус приёмки по mean-of-fold и pooled."""
    mean_max = float(acceptance.get("portfolio_month_wape_mean_max", 0.05))
    pooled_max = float(acceptance.get("portfolio_month_wape_pooled_max", mean_max))
    payload["acceptance_max"] = mean_max
    payload["pooled_acceptance_max"] = pooled_max
    payload["pass_mean"] = bool(math.isfinite(payload["wape_mean"]) and payload["wape_mean"] < mean_max)
    payload["pass_pooled"] = bool(
        math.isfinite(payload["wape_pooled"]) and payload["wape_pooled"] < pooled_max
    )
    payload["status"] = "pass" if payload["pass_mean"] and payload["pass_pooled"] else "fail"
    return payload


def monthly_backtest_from_frame(
    frame: pd.DataFrame,
    model_config: dict[str, Any],
    group_column: str | None = None,
) -> dict[str, Any]:
    """Считает monthly KPI по уже загруженному факту."""
    validation = dict(model_config["validation"])
    monthly_cfg = dict(model_config.get("monthly") or {})
    acceptance = dict(model_config.get("acceptance") or {})
    metric = str(model_config.get("data", {}).get("metric", "units"))
    target_column = str(
        model_config.get("metric_columns", {}).get(metric, "Отгружено шт")
    )
    portfolio_table = _monthly_series(frame, target_column)
    portfolio = _backtest_series(
        portfolio_table, target_column, validation, monthly_cfg, "портфель"
    )
    _acceptance(portfolio, acceptance)
    category = None
    if group_column and group_column in frame.columns:
        category_table = _monthly_series(frame, target_column, group_column)
        category_rows: list[dict[str, Any]] = []
        for value, part in category_table.groupby(group_column, sort=True):
            try:
                entry = _backtest_series(
                    part.reset_index(drop=True),
                    target_column,
                    validation,
                    monthly_cfg,
                    str(value),
                )
            except ValueError as exc:
                category_rows.append({"group": str(value), "error": str(exc)})
                continue
            category_rows.append(entry)
        if category_rows:
            actual = np.asarray(
                [item["actual_sum"] for item in category_rows if "actual_sum" in item]
            )
            predicted = np.asarray(
                [item["predicted_sum"] for item in category_rows if "predicted_sum" in item]
            )
            category = {
                "level": "category_month",
                "report_only": True,
                "groups": category_rows,
                "wape_mean": float(
                    np.nanmean(
                        [item["wape_mean"] for item in category_rows if "wape_mean" in item]
                    )
                ),
                "wape_pooled": (
                    float(np.abs(actual - predicted).sum() / actual.sum())
                    if len(actual) and actual.sum() > 0
                    else math.nan
                ),
                "bias_mean": float(
                    np.nanmean(
                        [
                            item["bias_mean"]
                            for item in category_rows
                            if "bias_mean" in item
                        ]
                    )
                ),
            }
    return {
        "scheme": "monthly_aggregate_ets",
        "metric": metric,
        "target_column": target_column,
        "months": [str(month) for month in portfolio_table["month"].tolist()],
        "portfolio_month": portfolio,
        "category_month": category,
        "acceptance": {
            "portfolio_month_wape_mean_max": portfolio["acceptance_max"],
            "portfolio_month_wape_pooled_max": portfolio["pooled_acceptance_max"],
            "category_month_report_only": bool(
                acceptance.get("category_month_wape_report_only", True)
            ),
        },
        "note": (
            "Месячный KPI считается по агрегированным календарным месяцам; "
            "ETS обучается только на истории, доступной на начало тестового месяца."
        ),
    }


def run_monthly_backtest(
    config_path: str = DEFAULT_CONFIG,
    run_id: str | None = None,
    input_path: str | None = None,
    threshold: float | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Загружает факт и считает monthly KPI; записывает JSON-отчёт."""
    report_progress(progress, 0, "Monthly backtest: чтение конфигурации")
    model_config = load_yaml_config(
        config_path,
        required=("paths", "validation", "acceptance", "metric_columns"),
    )
    source = input_path or str(
        model_config.get("data", {}).get("input") or model_config["paths"]["input"]
    )
    report_progress(progress, 20, "Monthly backtest: чтение факта")
    frame = read_parquet(source)
    report_progress(progress, 50, "Monthly backtest: расчёт месячных фолдов")
    report = monthly_backtest_from_frame(
        frame,
        model_config,
        "Категория" if model_config.get("monthly", {}).get("category_diagnostic", True) else None,
    )
    if threshold is not None:
        value = float(threshold)
        portfolio = report["portfolio_month"]
        portfolio["acceptance_max"] = value
        portfolio["pooled_acceptance_max"] = value
        portfolio["pass_mean"] = bool(math.isfinite(portfolio["wape_mean"]) and portfolio["wape_mean"] < value)
        portfolio["pass_pooled"] = bool(
            math.isfinite(portfolio["wape_pooled"]) and portfolio["wape_pooled"] < value
        )
        portfolio["status"] = "pass" if portfolio["pass_mean"] and portfolio["pass_pooled"] else "fail"
        report["acceptance"] = {
            "portfolio_month_wape_mean_max": value,
            "portfolio_month_wape_pooled_max": value,
            "category_month_report_only": bool(
                model_config.get("acceptance", {}).get("category_month_wape_report_only", True)
            ),
        }
    report_id = run_id or "monthly_aggregate"
    report["run_id"] = report_id
    output = Path(model_config["paths"]["evaluations"]) / f"{report_id}_monthly.json"
    write_json_atomic(
        str(resolve_writable(str(output))),
        report,
    )
    report["output"] = str(output)
    report_progress(progress, 100, "Monthly backtest: готово")
    return report
