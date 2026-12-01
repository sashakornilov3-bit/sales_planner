from __future__ import annotations

"""Расчёт сезонных индексов и построение недельного прогноза на их основе."""

from datetime import datetime, timezone
from typing import Any

import pandas as pd


def compute_indices(baseline: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Считает индексы методом отношения к скользящему среднему по ISO-неделям.

    Args:
        baseline: результат build_baseline.
        config: конфигурация проекта.

    Returns:
        Словарь с индексами, статусом и предупреждениями.
    """
    rows = baseline.get("rows", [])
    warnings: list[str] = []
    if not rows:
        return {
            "method": config["seasonality"]["method"],
            "period": config["seasonality"]["period"],
            "status": "[НЕДОСТАТОЧНО ДАННЫХ]",
            "indices": {},
            "warnings": ["Базововая линия пуста: сезонные индексы не рассчитаны"],
        }

    window = int(config["seasonality"]["moving_average_days"])
    minimum = int(config["weeks"]["min_history"])
    dates = pd.to_datetime([row["Дата"] for row in rows])
    values = pd.Series([float(row["value"]) for row in rows], index=dates)
    daily = values.groupby(level=0).sum().sort_index()
    # Пропущенные дни означают отсутствие отгрузок, а не потерю данных:
    # заполнение нулями сохраняет длину ряда для скользящего среднего.
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range, fill_value=0.0)
    moving = daily.rolling(window=window, center=True, min_periods=window).mean()
    usable = moving > 0
    ratios = daily[usable] / moving[usable]
    if ratios.empty:
        return {
            "method": config["seasonality"]["method"],
            "period": config["seasonality"]["period"],
            "status": "[НЕДОСТАТОЧНО ДАННЫХ]",
            "indices": {},
            "warnings": ["Скользящее среднее равно нулю: индексы не рассчитаны"],
        }

    week_numbers = pd.Series(ratios.index).dt.isocalendar()["week"].astype(int).to_numpy()
    averages = ratios.groupby(week_numbers).mean()
    mean_value = float(averages.mean())
    if mean_value > 0:
        # Нормализация к единице убирает общий уровень ряда: индекс
        # показывает только форму сезона, а не абсолютный объём.
        averages = averages / mean_value
    indices = {str(int(week)): round(float(value), 6) for week, value in averages.items()}

    observed_weeks = int(pd.Series(daily.index).dt.isocalendar()["week"].nunique())
    if observed_weeks < minimum or len(indices) < minimum:
        warnings.append(
            f"История {observed_weeks} недель (< {minimum}): "
            "[НЕДОСТАТОЧНО ДАННЫХ]"
        )
        status = "[НЕДОСТАТОЧНО ДАННЫХ]"
    else:
        status = "ok"

    return {
        "method": config["seasonality"]["method"],
        "period": config["seasonality"]["period"],
        "status": status,
        "indices": indices,
        "warnings": warnings,
    }


def apply_indices(
    weekly_rows: list[dict[str, Any]],
    indices: dict[str, float],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Применяет сезонные индексы к недельным значениям плана."""
    del config
    adjusted: list[dict[str, Any]] = []
    for row in weekly_rows:
        week = int(pd.Timestamp(row["week_start"]).isocalendar().week)
        factor = float(indices.get(str(week), 1.0))
        updated = dict(row)
        updated["season_index"] = round(factor, 6)
        updated["value"] = round(float(row["value"]) * factor, 6)
        adjusted.append(updated)
    return adjusted


def build_forecast(
    baseline: dict[str, Any],
    seasonality: dict[str, Any],
    config: dict[str, Any],
    horizon: str,
    level: str,
    version_id: str | None = None,
) -> dict[str, Any]:
    """Строит версию плана на заданном горизонте и уровне группировки."""
    weeks_by_horizon = config["horizons"]["weeks"]
    if horizon not in weeks_by_horizon:
        raise ValueError(f"Неподдерживаемый горизонт: {horizon}")
    level_columns: list[str] = []
    for token in level.split(","):
        token = token.strip()
        if token not in config["levels"]:
            raise ValueError(f"Неизвестный уровень группировки: {token}")
        level_columns.append(config["levels"][token])
    if not level_columns:
        raise ValueError("Уровень группировки не задан")

    rows = baseline.get("rows", [])
    warnings: list[str] = list(baseline.get("warnings", []))
    if seasonality.get("status") != "ok":
        warnings.append("Сезонные индексы недостоверны: применён коэффициент 1.0")
    if not rows:
        warnings.append("Базовая линия пуста: прогноз не построен")

    indices = seasonality.get("indices", {})
    weekly_rows: list[dict[str, Any]] = []
    if rows:
        dates = pd.Series(pd.to_datetime([row["Дата"] for row in rows]))
        observed_weeks = int(dates.dt.to_period("W").nunique())
        average_by_group = (
            pd.DataFrame(rows)
            .groupby(level_columns, dropna=False)["value"]
            .sum()
            .div(max(observed_weeks, 1))
        )
        last_date = dates.max().normalize()
        first_day = last_date + pd.Timedelta(days=1)
        start = first_day + pd.Timedelta(days=(7 - first_day.weekday()) % 7)
        for group_key, average in average_by_group.items():
            keys = group_key if isinstance(group_key, tuple) else (group_key,)
            for offset in range(int(weeks_by_horizon[horizon])):
                week_start = start + pd.Timedelta(days=7 * offset)
                weekly_rows.append(
                    {
                        **dict(zip(level_columns, keys)),
                        "week_start": week_start.strftime("%Y-%m-%d"),
                        "value": round(float(average), 6),
                    }
                )

    adjusted = apply_indices(weekly_rows, indices, config)
    return {
        "version_id": version_id or f"plan-{horizon}-{level.replace(',', '-')}",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "horizon": horizon,
        "level": level,
        "status": config["version"]["default_status"],
        "metric": baseline.get("metric"),
        "rows": adjusted,
        "warnings": warnings,
        "row_count": len(adjusted),
    }
