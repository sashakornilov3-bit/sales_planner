from __future__ import annotations

"""Дезагрегация шестинедельного плана в последовательность трёхнедельных интервалов."""

from datetime import timedelta
from typing import Any

import pandas as pd


def select_group_rows(
    baseline: dict[str, Any], config: dict[str, Any], group_key: tuple[str, ...]
) -> pd.DataFrame:
    """Отбирает строки базовой линии, относящиеся к одной группе плана."""
    rows = baseline.get("rows", [])
    if not rows:
        return pd.DataFrame()
    columns = (config["levels"]["client"], config["levels"]["sku"])
    frame = pd.DataFrame(rows)
    mask = pd.Series(True, index=frame.index)
    for column, value in zip(columns, group_key):
        mask &= frame[column].astype(str).eq(str(value))
    return frame.loc[mask]


def weekday_profile(
    baseline: dict[str, Any], config: dict[str, Any], group_key: tuple[str, ...]
) -> dict[int, float]:
    """Возвращает профиль объёма по дням недели для одной группы факта."""
    selected = select_group_rows(baseline, config, group_key)
    if selected.empty:
        return {}
    dates = pd.to_datetime(selected["Дата"])
    weekdays = dates.dt.day_of_week
    grouped = pd.Series(selected["value"].astype(float).to_numpy(), index=weekdays).groupby(level=0).sum()
    mean = float(grouped.mean())
    if mean <= 0:
        return {}
    return {int(day): float(value) / mean for day, value in grouped.items()}


def date_values(
    baseline: dict[str, Any], config: dict[str, Any], group_key: tuple[str, ...]
) -> dict[str, float]:
    """Возвращает исторический объём по конкретным датам для группы плана."""
    selected = select_group_rows(baseline, config, group_key)
    if selected.empty:
        return {}
    grouped = selected.groupby("Дата")["value"].sum()
    return {str(date): float(value) for date, value in grouped.items()}


def disaggregate(
    plan: dict[str, Any],
    baseline: dict[str, Any],
    config: dict[str, Any],
    from_horizon: str = "6w",
    to_horizon: str = "3w",
    method: str = "proportional",
) -> dict[str, Any]:
    """Разбивает план на интервалы заданной длины с сохранением общей суммы.

    Args:
        plan: прогноз с недельными строками.
        baseline: базовая линия, из которой берётся исторический профиль.
        config: конфигурация горизонтов и допусков.
        from_horizon: исходный горизонт, например '6w'.
        to_horizon: целевой интервал, например '3w'.
        method: 'proportional' или 'uniform'.

    Returns:
        Словарь с ведрами и предупреждениями.

    Raises:
        ValueError: неизвестный горизонт, метод или недели не делятся равномерно.
    """
    weeks = config["horizons"]["weeks"]
    if from_horizon not in weeks or to_horizon not in weeks:
        raise ValueError(f"Неизвестный горизонт: {from_horizon} / {to_horizon}")
    source_weeks = int(weeks[from_horizon])
    target_weeks = int(weeks[to_horizon])
    if source_weeks % target_weeks != 0:
        raise ValueError("Горизонты не делятся равномерно")
    if method not in {"proportional", "uniform"}:
        raise ValueError(f"Неподдерживаемый метод дезагрегации: {method}")
    bucket_count = source_weeks // target_weeks
    warnings: list[str] = list(plan.get("warnings", []))

    rows = plan.get("rows", [])
    if rows:
        starts = pd.to_datetime([row["week_start"] for row in rows])
        # Границы интервала берём из самого плана, а не из системных дат:
        # план может быть построен на любой исторической неделе.
        period_start = starts.min().normalize()
        period_end = starts.max().normalize() + timedelta(days=6)
    else:
        period_start = pd.Timestamp("1970-01-01")
        period_end = period_start + timedelta(days=source_weeks * 7 - 1)

    buckets = [
        (
            period_start + timedelta(days=7 * target_weeks * index),
            period_start + timedelta(days=7 * target_weeks * (index + 1) - 1),
        )
        for index in range(bucket_count)
    ]

    level_columns = [config["levels"]["client"], config["levels"]["sku"]]
    frame = pd.DataFrame(rows, columns=[*level_columns, "week_start", "value"])
    if frame.empty:
        totals: dict[tuple[str, ...], float] = {}
    else:
        frame["value"] = frame["value"].astype(float)
        grouped = frame.groupby(level_columns, dropna=False)["value"].sum()
        totals = {}
        for key, value in grouped.items():
            keys = key if isinstance(key, tuple) else (key,)
            totals[tuple(str(item) for item in keys)] = float(value)

    allocations: dict[tuple[str, ...], tuple[list[float], list[float]]] = {}
    used_fallback = False
    for key, total in totals.items():
        # История по конкретным датам точнее общего профиля дня недели:
        # если она есть, дни без отгрузок получают нулевой вес.
        profile = weekday_profile(baseline, config, key) if method == "proportional" else {}
        exact = date_values(baseline, config, key) if method == "proportional" else {}
        bucket_weights = [
            sum(
                exact.get((start + timedelta(days=offset)).strftime("%Y-%m-%d"), 0.0)
                if exact
                else profile.get((start + timedelta(days=offset)).weekday(), 0.0)
                for offset in range((end - start).days + 1)
            )
            for start, end in buckets
        ]
        weight_sum = sum(bucket_weights)
        if weight_sum <= 0:
            # Если истории по группе нет, честнее явно разделить поровну,
            # чем выдавать искусственный профиль; это фиксируется в warnings.
            used_fallback = True
            shares = [1.0 / bucket_count] * bucket_count
        else:
            # Вес ведра — сумма исторических весов его дней. Так недельный
            # профиль последовательно превращается в веса 3-недельных интервалов.
            shares = [weight / weight_sum for weight in bucket_weights]
        parts = [round(total * share, 2) for share in shares]
        # Округление по ведрам может «съесть» копейки. Остаток переносится
        # в последнее ведро, чтобы сумма плана осталась неизменной.
        residual = round(total - sum(parts), 2)
        parts[-1] = round(parts[-1] + residual, 2)
        allocations[key] = (parts, shares)

    bucket_rows: list[dict[str, Any]] = []
    for number, (start, end) in enumerate(buckets, start=1):
        entries: list[dict[str, Any]] = []
        for key, (parts, shares) in allocations.items():
            entries.append(
                {
                    **dict(zip(level_columns, key)),
                    "value": parts[number - 1],
                    "share": round(shares[number - 1], 6),
                }
            )
        bucket_rows.append(
            {
                "bucket": number,
                "start": start.strftime("%Y-%m-%d"),
                "end": end.strftime("%Y-%m-%d"),
                "rows": entries,
                "total": round(sum(row["value"] for row in entries), 2),
            }
        )

    if used_fallback:
        warnings.append(
            "Часть групп не имеет истории: применена равномерная дезагрегация"
        )
    return {
        "source_horizon": from_horizon,
        "target_horizon": to_horizon,
        "method": method,
        "buckets": bucket_rows,
        "warnings": warnings,
        "total": round(sum(bucket["total"] for bucket in bucket_rows), 2),
    }
