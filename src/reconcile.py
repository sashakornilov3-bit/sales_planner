from __future__ import annotations

"""Согласование ML-прогноза методом top_down_proportional."""

from typing import Any

import numpy as np
import pandas as pd

DATE = "Дата"
ENTITY_KEYS = ("Клиент", "Номенклатура", "Адрес доставки")
METRIC_COLUMNS = (
    "Прогноз шт",
    "Прогноз кг",
    "Прогноз сумма без НДС",
)
INTERVAL_COLUMNS = ("Нижняя граница 80%", "Верхняя граница 80%")
HISTORY_COLUMNS = {
    "Прогноз шт": "qty",
    "Прогноз кг": "kg",
    "Прогноз сумма без НДС": "amount_no_vat",
}


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    """Приводит числовую колонку к float без NaN."""
    return pd.to_numeric(frame.get(column), errors="coerce").fillna(0.0)


def _clip_negative(
    frame: pd.DataFrame,
    columns: list[str],
) -> dict[str, int]:
    """Обрезает отрицательные значения до нуля и возвращает счётчики."""
    counts: dict[str, int] = {}
    for column in columns:
        if column not in frame:
            continue
        values = _numeric(frame, column)
        counts[column] = int((values < 0).sum())
        frame[column] = values.clip(lower=0.0)
    return counts


def _parent_keys(
    frame: pd.DataFrame,
    config: dict[str, Any],
    parent_level: str | None,
) -> list[str]:
    """Выбирает уровни верхней агрегации для top-down согласования."""
    configured = config.get("reconciliation", {}).get("parent_levels")
    candidates = configured if configured is not None else parent_level
    if candidates is None:
        candidates = ["Категория"]
    if isinstance(candidates, str):
        candidates = [candidates]
    return [str(name) for name in candidates if str(name) in frame.columns]


def _history_shares(
    history: pd.DataFrame | None,
    parent_keys: list[str],
    source_column: str,
    run_id: str,
) -> pd.DataFrame:
    """Считает исторические доли сущностей внутри родительского уровня."""
    keys = list(ENTITY_KEYS)
    columns = [*parent_keys, *keys, "_share"]
    if history is None or history.empty or source_column not in history:
        return pd.DataFrame(columns=columns)
    work = history[[*parent_keys, *keys, source_column]].copy()
    work[source_column] = _numeric(work, source_column).clip(lower=0.0)
    group_keys = [*parent_keys, *keys]
    grouped = (
        work.groupby(group_keys, sort=False, dropna=False)[source_column]
        .sum()
        .rename("_value")
        .reset_index()
    )
    if parent_keys:
        parent = (
            work.groupby(parent_keys, sort=False, dropna=False)[source_column]
            .sum()
            .rename("_parent")
            .reset_index()
        )
        grouped = grouped.merge(parent, on=parent_keys, how="left")
    else:
        grouped["_parent"] = float(grouped["_value"].sum())
    grouped["_share"] = np.where(
        grouped["_parent"] > 0,
        grouped["_value"] / grouped["_parent"],
        0.0,
    )
    grouped["_run_id"] = run_id
    return grouped[[*parent_keys, *keys, "_share"]]


def _apply_top_down(
    frame: pd.DataFrame,
    column: str,
    share_column: str,
    parent_keys: list[str],
    history: pd.DataFrame | None,
    run_id: str,
) -> pd.Series:
    """Распределяет родительский итог по сущностям пропорционально истории."""
    keys = list(ENTITY_KEYS)
    work = frame[[*parent_keys, *keys, DATE, column]].copy()
    work[column] = _numeric(work, column).clip(lower=0.0)
    group_keys = [*parent_keys, DATE]
    parent_total = work.groupby(group_keys, sort=False, dropna=False)[column].transform("sum")
    source = HISTORY_COLUMNS.get(column, share_column)
    shares = _history_shares(history, parent_keys, source, run_id)
    if shares.empty:
        raw_share = np.where(parent_total > 0, work[column] / parent_total, 0.0)
        return pd.Series(
            np.clip(parent_total.to_numpy(dtype=float) * raw_share, 0, None),
            index=frame.index,
        )
    merged = work.merge(
        shares[[*parent_keys, *keys, "_share"]],
        on=[*parent_keys, *keys],
        how="left",
    )
    raw_share = pd.Series(
        np.where(parent_total > 0, work[column] / parent_total, 0.0),
        index=work.index,
    )
    share = merged["_share"].fillna(0.0).to_numpy(dtype=float)
    totals = merged.groupby(group_keys, sort=False, dropna=False)
    share_sum = totals["_share"].transform("sum").fillna(0.0).to_numpy(dtype=float)
    raw = raw_share.to_numpy(dtype=float)
    share = np.where(share_sum > 0, share / np.where(share_sum > 0, share_sum, 1.0), raw)
    return pd.Series(np.clip(parent_total.to_numpy(dtype=float) * share, 0, None), index=frame.index)


def _deviation(
    frame: pd.DataFrame,
    targets: pd.DataFrame,
    column: str,
    parent_keys: list[str],
    tolerance: float,
) -> tuple[float, list[dict[str, Any]]]:
    """Сверяет суммы детей с родительским итогом."""
    group_keys = [*parent_keys, DATE]
    actual = (
        frame.groupby(group_keys, sort=False, dropna=False)[column]
        .sum()
        .rename("_actual")
        .reset_index()
    )
    expected = targets[[*group_keys, column]].rename(columns={column: "_expected"})
    compared = actual.merge(expected, on=group_keys, how="outer").fillna(0.0)
    denominator = compared["_expected"].abs().clip(lower=1e-9)
    compared["_deviation"] = (compared["_actual"] - compared["_expected"]).abs() / denominator
    maximum = float(compared["_deviation"].max()) if len(compared) else 0.0
    violations = compared[compared["_deviation"] > tolerance]
    details = [
        {
            "date": pd.Timestamp(row[DATE]).date().isoformat(),
            "parent": " / ".join(str(row[name]) for name in parent_keys) or "Все",
            "expected": float(row["_expected"]),
            "actual": float(row["_actual"]),
            "relative_deviation": float(row["_deviation"]),
        }
        for _, row in violations.head(20).iterrows()
    ]
    return maximum, details


def reconcile_forecast(
    frame: pd.DataFrame,
    history: pd.DataFrame | None,
    config: dict[str, Any],
    run_id: str,
    parent_level: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Согласует дневной прогноз top-down с историческими долями.

    Args:
        frame: дневной прогноз на уровне сущностей.
        history: панель факта за ``history_window_days``.
        config: конфигурация с блоком ``reconciliation``.
        run_id: идентификатор модели.
        parent_level: явный родительский уровень; иначе из конфига/Категория.

    Returns:
        Согласованный прогноз и отчёт ``reconciliation_check``.

    Raises:
        ValueError: неизвестный метод согласования.
    """
    settings = config.get("reconciliation", {})
    method = str(settings.get("method", "top_down_proportional"))
    if method != "top_down_proportional":
        raise ValueError(f"Неизвестный метод согласования: {method}")
    tolerance = float(settings.get("hierarchy_tolerance", 0.005))
    parent_keys = _parent_keys(frame, config, parent_level)
    columns = [name for name in (*METRIC_COLUMNS, *INTERVAL_COLUMNS) if name in frame]
    work = frame.copy().sort_values([*ENTITY_KEYS, DATE]).reset_index(drop=True)
    negative_clipped = _clip_negative(work, columns)
    group_keys = [*parent_keys, DATE]
    targets = (
        work.groupby(group_keys, sort=False, dropna=False)[columns]
        .sum()
        .reset_index()
    )
    totals_before = {name: float(work[name].sum()) for name in columns}
    for column in columns:
        share_column = "Прогноз шт"
        work[column] = _apply_top_down(
            work,
            column,
            share_column,
            parent_keys,
            history,
            run_id,
        )
    negative_after = _clip_negative(work, columns)
    for name, count in negative_after.items():
        negative_clipped[name] += count
    maxima: dict[str, float] = {}
    violations: list[dict[str, Any]] = []
    for column in columns:
        maximum, details = _deviation(work, targets, column, parent_keys, tolerance)
        maxima[column] = maximum
        for item in details:
            violations.append({"metric": column, **item})
    totals_after = {name: float(work[name].sum()) for name in columns}
    status = "PASS" if not violations else "FAIL"
    report = {
        "run_id": run_id,
        "method": method,
        "tolerance": tolerance,
        "status": status,
        "parent_levels": parent_keys,
        "child_levels": list(ENTITY_KEYS),
        "metrics": columns,
        "rows": int(len(work)),
        "dates": int(pd.to_datetime(work[DATE]).nunique()),
        "history_rows": int(len(history)) if history is not None else 0,
        "negative_values_clipped": negative_clipped,
        "max_relative_deviation": maxima,
        "violations": violations,
        "totals": {
            "before": totals_before,
            "after": totals_after,
        },
        "checks": {
            "daily_parent_sum": status,
            "nonnegative": "PASS",
        },
    }
    return work, report
