from __future__ import annotations

"""Построение базовой линии: очистка факта и агрегация до дня."""

from typing import Any

import pandas as pd

from storage import datetime_series, numeric_series, resolve_metric


def build_baseline(
    frame: pd.DataFrame,
    config: dict[str, Any],
    metric: str = "units",
    exclude_promo: bool = False,
    weeks: int | None = None,
) -> dict[str, Any]:
    """Строит базовую линию на уровне клиент × номенклатура × адрес × день.

    Args:
        frame: факт отгрузок с каноническими колонками.
        config: конфигурация проекта.
        metric: 'units' или 'amount'.
        exclude_promo: исключать ли строки с непустым промо-оператором.
        weeks: ожидаемое число недель истории для предупреждения.

    Returns:
        Словарь со строками базовой линии и предупреждениями.

    Raises:
        ValueError: некорректные числовые значения или даты.
    """
    columns = config["columns"]
    metric_column = resolve_metric(metric, config)
    warnings: list[str] = []
    work = frame.copy()

    promo_values = work[columns["promo_operation"]].astype(str).str.strip()
    promo_mask = promo_values.ne("")
    if exclude_promo:
        # Промо-строки искажают «естественный» спрос, поэтому при запросе
        # базовой линии они удаляются до любой агрегации.
        removed = int(promo_mask.sum())
        work = work.loc[~promo_mask].copy()
        if removed:
            warnings.append(f"Исключено промо-строк: {removed}")

    values = numeric_series(work[metric_column])
    invalid = int(values.isna().sum())
    if invalid:
        raise ValueError(f"Некорректные числовые значения метрики: {invalid}")
    dates = datetime_series(work[columns["date"]])
    bad_dates = int(dates.isna().sum())
    if bad_dates:
        raise ValueError(f"Некорректные даты во входных данных: {bad_dates}")

    work["_value"] = values.astype(float)
    work["_date"] = dates
    grain = [
        columns["client"],
        columns["sku"],
        columns["delivery_address"],
    ]
    grouped = work.groupby(grain + ["_date"], as_index=False)["_value"].sum()
    grouped["_date"] = grouped["_date"].dt.strftime("%Y-%m-%d")
    rows = grouped.rename(columns={"_date": "Дата", "_value": "value"}).to_dict("records")

    if weeks is not None and rows:
        observed = pd.Series(pd.to_datetime([row["Дата"] for row in rows])).dt.to_period("W").nunique()
        if observed < weeks:
            warnings.append(
                f"Доступно недель истории: {observed} при запросе {weeks}"
            )

    return {
        "metric": metric_column,
        "metric_key": metric,
        "exclude_promo": bool(exclude_promo),
        "grain": grain + ["Дата"],
        "rows": rows,
        "warnings": warnings,
        "row_count": len(rows),
    }
