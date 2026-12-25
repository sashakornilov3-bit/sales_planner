from __future__ import annotations

"""Иерархический недельный прогноз с развёрткой по дням и адресам."""

from typing import Any

import numpy as np
import pandas as pd

from ml.features import DATE, ENTITY_KEYS, panel_frequency, promo_scenario, resolve_metric_column


def hierarchical_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Возвращает настройки иерархического режима."""
    return dict(config.get("forecast", {}).get("hierarchical", {}) or {})


def is_hierarchical(config: dict[str, Any]) -> bool:
    """Проверяет, включён ли недельный иерархический режим."""
    return bool(hierarchical_settings(config).get("enabled", False))


def smooth_nonpromo_demand(config: dict[str, Any]) -> bool:
    """Возвращает, нужно ли сглаживать non-promo спрос в недельной панели."""
    return bool(hierarchical_settings(config).get("smooth_nonpromo_demand", False))


def _columns(horizons: dict[str, Any]) -> dict[str, str]:
    """Возвращает используемые колонки из horizons.yaml."""
    columns = horizons.get("columns", {})
    return {
        "date": str(columns["date"]),
        "qty": str(columns["qty"]),
        "kg": str(columns["kg"]),
        "amount": str(columns["amount_no_vat"]),
        "promo": str(columns["promo_operation"]),
        "promo_type": str(columns["promo_type"]),
        "promo_article": str(columns["promo_article"]),
        "super_category": str(columns["super_category"]),
        "category": str(columns["category"]),
        "group": str(columns["group"]),
        "brand": str(columns["brand"]),
        "channel": str(columns["channel"]),
        "store_format": str(columns["store_format"]),
        "region": str(columns["region"]),
    }


def dimension_columns(horizons: dict[str, Any]) -> list[str]:
    """Возвращает размерные колонки, используемые в прогнозе."""
    columns = _columns(horizons)
    return [
        columns["super_category"],
        columns["category"],
        columns["group"],
        columns["brand"],
        columns["channel"],
        columns["store_format"],
        columns["region"],
    ]


def _promo_mask(values: pd.Series) -> pd.Series:
    """Возвращает маску заполненных промо-строк."""
    text = values.astype("string").str.strip()
    return text.notna() & text.ne("") & text.str.lower().ne("nan")


def aggregate_weekly_frame(
    frame: pd.DataFrame,
    horizons: dict[str, Any],
    config: dict[str, Any],
    metric: str,
    as_of: object,
) -> pd.DataFrame:
    """Агрегирует факт до недельной панели иерархического режима.

    По умолчанию (``aggregation_level=client_sku``) строит ``client×SKU`` с
    адресом ``Все`` — совместимо с P3 baseline. При ``aggregation_level=sku_week``
    агрегирует до ``SKU×неделя`` (клиент и адрес схлопываются в ``Все``), что
    используется для H1-проверки эффекта укрупнения.

    При ``promo_scenario=none`` (по умолчанию) промо-строки исключаются.
    При других сценариях промо-строки сохраняются; группировка разделяет
    promo/non-promo внутри недели, чтобы ``prepare_panel`` корректно посчитал
    ``y_promo``/``y_nonpromo``.
    """
    scenario = promo_scenario(config)
    if panel_frequency(config) != "W":
        raise ValueError("Для иерархического режима нужен data.frequency=W")
    settings = hierarchical_settings(config)
    aggregation_level = str(settings.get("aggregation_level", "client_sku")).strip().lower()
    if aggregation_level not in {"client_sku", "sku_week"}:
        raise ValueError(
            "forecast.hierarchical.aggregation_level должен быть client_sku или sku_week"
        )
    columns = _columns(horizons)
    date_column = columns["date"]
    target_column = resolve_metric_column(metric, config)
    keys = [ENTITY_KEYS[1]] if aggregation_level == "sku_week" else [ENTITY_KEYS[0], ENTITY_KEYS[1]]
    work = frame.copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce")
    cutoff = pd.Timestamp(as_of).normalize()
    work = work[(work[date_column].notna()) & (work[date_column] <= cutoff)].copy()
    if config.get("validation", {}).get("fixed_origin_simulation", False) and not work.empty:
        first = work[date_column].min().normalize()
        first_wednesday = first + pd.Timedelta(days=(2 - first.dayofweek) % 7)
        last_tuesday = cutoff - pd.Timedelta(days=(cutoff.dayofweek - 1) % 7)
        work = work[(work[date_column] >= first_wednesday) & (work[date_column] <= last_tuesday)].copy()
    promo_col = columns["promo"]
    keep_promo = scenario != "none"
    if promo_col in work:
        work["_is_promo_row"] = _promo_mask(work[promo_col])
        if not keep_promo:
            work = work[~work["_is_promo_row"]].copy()
    else:
        work["_is_promo_row"] = False
        if not keep_promo:
            # no promo column means no promo rows to drop
            pass
    if work.empty:
        label = "строк" if keep_promo else "non-promo строк"
        raise ValueError(f"Нет {label} для недельной иерархической панели")
    for name in (target_column, columns["qty"], columns["kg"], columns["amount"]):
        if name not in work:
            raise ValueError(f"Для недельной панели отсутствует колонка: {name}")
        work[name] = pd.to_numeric(work[name], errors="coerce").fillna(0.0)
    work["_week_end"] = (
        work[date_column].dt.to_period("W-TUE").dt.end_time.dt.normalize()
    )
    for name in dimension_columns(horizons):
        if name in work:
            work[name] = work[name].astype("string").fillna("не указано")
    aggregations: dict[str, str | callable] = {
        target_column: "sum",
        columns["qty"]: "sum",
        columns["kg"]: "sum",
        columns["amount"]: "sum",
    }
    for name in dimension_columns(horizons):
        if name in work:
            aggregations[name] = "first"
    # promo attrs: keep first non-empty among rows in group
    promo_keys = ("promo", "promo_type", "promo_article")
    for pkey in promo_keys:
        col = columns.get(pkey)
        if col and col in work and col not in aggregations:
            aggregations[col] = "first"
    # optional promo columns configured in horizons (subgroup/status/action_id)
    promo_cfg = (horizons.get("promo_columns") or {})
    for cfg_key, col in promo_cfg.items():
        name = str(col)
        if name and name in work and name not in aggregations:
            aggregations[name] = "first"
    group_keys = [*keys, "_week_end"]
    if keep_promo:
        group_keys = [*keys, "_week_end", "_is_promo_row"]
    weekly = (
        work.groupby(group_keys, sort=False, dropna=False)
        .agg(aggregations)
        .reset_index()
        .rename(columns={"_week_end": date_column})
    )
    if aggregation_level == "sku_week":
        weekly[ENTITY_KEYS[0]] = "Все"
    weekly[ENTITY_KEYS[2]] = "Все"
    if not keep_promo:
        for pkey in ("promo", "promo_type", "promo_article"):
            col = columns.get(pkey)
            if col and col in weekly.columns:
                weekly[col] = ""
    weekly = weekly.drop(columns=["_is_promo_row"], errors="ignore")
    weekly = weekly.sort_values([*ENTITY_KEYS, date_column]).reset_index(drop=True)
    return weekly


def _allocation_table(
    frame: pd.DataFrame,
    horizons: dict[str, Any],
    config: dict[str, Any],
    metric: str,
    as_of: object,
) -> pd.DataFrame:
    """Строит доли адресов по дню недели на скользящем окне истории."""
    settings = hierarchical_settings(config)
    window_days = int(settings.get("address_share_window_days", 84))
    day_alpha = float(settings.get("day_share_alpha", 0.5))
    columns = _columns(horizons)
    date_column = columns["date"]
    target_column = resolve_metric_column(metric, config)
    keys = [ENTITY_KEYS[0], ENTITY_KEYS[1]]
    zip_keys = list(ENTITY_KEYS)
    cutoff = pd.Timestamp(as_of).normalize()
    history = frame.copy()
    history[date_column] = pd.to_datetime(history[date_column], errors="coerce")
    history = history[
        (history[date_column].notna())
        & (history[date_column] <= cutoff)
        & (history[date_column] > cutoff - pd.Timedelta(days=window_days))
    ].copy()
    if columns["promo"] in history:
        history = history[~_promo_mask(history[columns["promo"]])].copy()
    if history.empty:
        return pd.DataFrame(
            columns=[*ENTITY_KEYS, "dayofweek", "share"]
        )
    history[target_column] = pd.to_numeric(history[target_column], errors="coerce").fillna(0.0)
    history["dayofweek"] = history[date_column].dt.day_of_week.astype("int8")
    cell = (
        history.groupby([*zip_keys, "dayofweek"], sort=False, dropna=False)[target_column]
        .sum()
        .reset_index()
    )
    dims = dimension_columns(horizons)
    addr_dims = (
        history.groupby(list(ENTITY_KEYS), sort=False, dropna=False)[
            [name for name in dims if name in history]
        ]
        .first()
        .reset_index()
    )
    pivot = cell.pivot_table(
        index=zip_keys,
        columns="dayofweek",
        values=target_column,
        aggfunc="sum",
        fill_value=0.0,
    )
    for day in range(7):
        if day not in pivot.columns:
            pivot[day] = 0.0
    pivot = pivot[list(range(7))]
    grouped = pivot.groupby(level=[0, 1])
    denominator = grouped.transform("sum")
    total = grouped.transform("sum").sum(axis=1)
    all_share = pivot.sum(axis=1).divide(total.replace(0.0, np.nan)).fillna(0.0)
    dow_totals = grouped.sum()
    key_total = dow_totals.sum(axis=1)
    dow_share = dow_totals.add(day_alpha).divide(
        (key_total + day_alpha * 7).replace(0.0, np.nan), axis=0
    ).fillna(1.0 / 7.0)
    shares = pivot.divide(denominator.replace(0.0, np.nan))
    for day in range(7):
        shares[day] = shares[day].where(denominator[day].gt(0.0), all_share)
    shares = shares.fillna(0.0).clip(lower=0.0)
    long = (
        shares.reset_index()
        .melt(id_vars=zip_keys, var_name="dayofweek", value_name="share")
    )
    long["dayofweek"] = long["dayofweek"].astype("int8")
    dow_long = (
        dow_share.reset_index()
        .melt(id_vars=keys, var_name="dayofweek", value_name="day_share")
    )
    dow_long["dayofweek"] = dow_long["dayofweek"].astype("int8")
    long = long.merge(dow_long, on=[*keys, "dayofweek"], how="left")
    long["share"] = long["share"] * long["day_share"].fillna(1.0 / 7.0)
    long = long.drop(columns=["day_share"])
    long = long.merge(addr_dims, on=list(ENTITY_KEYS), how="left")
    for name in dims:
        if name not in long:
            long[name] = "не указано"
    return long[
        [*ENTITY_KEYS, "dayofweek", "share", *[name for name in dims if name in long]]
    ]


def disaggregate_forecast(
    forecast: pd.DataFrame,
    frame: pd.DataFrame,
    horizons: dict[str, Any],
    config: dict[str, Any],
    metric: str,
    as_of: object,
) -> pd.DataFrame:
    """Развёртывает недельный прогноз по дням и адресам, сохраняя итоги."""
    settings = hierarchical_settings(config)
    dims = [name for name in dimension_columns(horizons) if name in forecast.columns]
    min_share = float(settings.get("min_address_share", 0.0))
    allocation = _allocation_table(frame, horizons, config, metric, as_of)
    offsets = pd.DataFrame({"_offset": list(range(-6, 1))})
    expanded = forecast.copy().assign(_row_id=range(len(forecast)))
    expanded = expanded.merge(offsets, how="cross")
    expanded[DATE] = expanded[DATE] + pd.to_timedelta(expanded["_offset"], unit="D")
    expanded["dayofweek"] = expanded[DATE].dt.day_of_week.astype("int8")
    weekly_dims = expanded[["_row_id", *dims]].drop_duplicates("_row_id").copy()
    expanded = expanded.drop(columns=[*dims, ENTITY_KEYS[2]])
    if allocation.empty:
        expanded[ENTITY_KEYS[2]] = "Все"
        expanded["share"] = 1.0 / 7.0
        merged = expanded.merge(weekly_dims, on="_row_id", how="left")
    else:
        allocation = allocation[allocation["share"] >= min_share].copy()
        merged = expanded.merge(
            allocation,
            on=[ENTITY_KEYS[0], ENTITY_KEYS[1], "dayofweek"],
            how="left",
        )
        missing = merged["share"].isna()
        if missing.any():
            merged.loc[missing, ENTITY_KEYS[2]] = "Все"
            merged.loc[missing, "share"] = 1.0 / 7.0
            for name in dims:
                merged.loc[missing, name] = "не указано"
        for name in dims:
            if name not in merged:
                merged[name] = "не указано"
        merged = merged.merge(weekly_dims, on="_row_id", how="left", suffixes=("", "_week"))
        for name in dims:
            week_name = f"{name}_week"
            if week_name in merged:
                merged[name] = merged[name].where(
                    merged[name].ne("не указано"), merged[week_name]
                )
                merged = merged.drop(columns=[week_name])
    value_columns = [
        name
        for name in forecast.columns
        if name not in {*ENTITY_KEYS, DATE, *dims, "Версия", "Статус"}
    ]
    share = pd.to_numeric(merged["share"], errors="coerce").fillna(0.0)
    for name in value_columns:
        merged[name] = pd.to_numeric(merged[name], errors="coerce").fillna(0.0) * share
    output = merged[list(forecast.columns)].copy()
    output[DATE] = pd.to_datetime(output[DATE]).dt.normalize()
    output = output.sort_values([*ENTITY_KEYS, DATE]).reset_index(drop=True)
    return output
