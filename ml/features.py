from __future__ import annotations

"""Point-in-time признаки для прогноза отгрузок.

Все временные признаки строятся только по данным до даты прогноза. Целевая
переменная — валовая отгрузка; возвраты и недогрузы не вычитаются.
"""

from typing import Any

import numpy as np
import pandas as pd

from ml.progress import ProgressCallback, report_progress
from storage import (
    datetime_series,
    load_config,
    load_yaml_config,
    numeric_series,
    read_fact,
    write_json_atomic,
    write_parquet_atomic,
)

ENTITY_KEYS = ("Клиент", "Номенклатура", "Адрес доставки")
DATE = "Дата"
TARGET = "y"
CONTEXT_CATEGORICAL_FEATURES = (
    "delivery_point",
    "store_format",
    "store_format_group",
    "channel",
    "region",
    "city",
    "legal_entity",
)
FOCUS_SEGMENT_COLUMNS = ("store_format", "channel")
PROMO_CATEGORICAL_COLUMNS = (
    "promo_type",
    "promo_subgroup",
    "promo_status",
    "promo_action_hash",
    "promo_article",
    "promo_plan_label",
)
PROMO_TIMING_COLUMNS = (
    "promo_duration_days",
    "promo_days_since_start",
    "promo_days_to_end",
    "promo_is_active",
    "promo_plan_known",
)
PROMO_ARTIFACT_COLUMNS = (*PROMO_CATEGORICAL_COLUMNS, *PROMO_TIMING_COLUMNS, "is_promo")


def promo_artifact_columns(frame: pd.DataFrame) -> list[str]:
    """Возвращает доступные промо-колонки для артефакта promo_features."""
    return [name for name in PROMO_ARTIFACT_COLUMNS if name in frame.columns]


def parse_as_of(value: object) -> pd.Timestamp:
    """Приводит дату среза к нормализованному Timestamp без timezone."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp.normalize()


def resolve_metric_column(metric: str, model_config: dict[str, Any]) -> str:
    """Возвращает каноническую колонку выбранной метрики."""
    columns = model_config.get("metric_columns", {})
    if metric not in columns:
        raise ValueError(f"Неизвестная метрика ML: {metric}")
    return str(columns[metric])


def return_policy(config: dict[str, Any]) -> str:
    """Возвращает политику учёта возвратов."""
    policy = str(config.get("target", {}).get("return_policy", "exclude_gross")).strip().lower()
    if policy not in {"exclude_gross", "net", "separate"}:
        raise ValueError(f"Неизвестная политика возвратов target.return_policy: {policy}")
    return policy


def primary_target_name(config: dict[str, Any]) -> str:
    """Возвращает основной target для тренировки/прогноза."""
    policy = return_policy(config)
    if policy == "net":
        return "y_net"
    if policy == "separate":
        return "y_gross"
    return TARGET


def read_ml_fact(
    input_path: str,
    horizons: dict[str, Any],
    model_config: dict[str, Any],
    metric: str | None = None,
) -> pd.DataFrame:
    """Читает CSV/XLSX/Parquet и приводит дату и целевую колонку к типам."""
    frame = read_fact(input_path, horizons)
    date_column = horizons["columns"]["date"]
    target = resolve_metric_column(
        metric or str(model_config.get("data", {}).get("metric", "units")), model_config
    )
    if date_column not in frame.columns or target not in frame.columns:
        missing = [name for name in (date_column, target) if name not in frame.columns]
        raise ValueError(f"Для ML отсутствуют колонки: {', '.join(missing)}")
    frame[date_column] = datetime_series(frame[date_column])
    frame = frame[frame[date_column].notna()].copy()
    frame[target] = numeric_series(frame[target]).fillna(0.0)
    if frame.empty:
        raise ValueError("После разбора дат не осталось строк для ML")
    return frame


def _column(horizons: dict[str, Any], key: str) -> str:
    """Возвращает каноническую колонку из конфигурации горизонтов."""
    columns = horizons.get("columns", {})
    if key not in columns:
        raise ValueError(f"В horizons.yaml нет колонки: {key}")
    return str(columns[key])


def _optional_column(horizons: dict[str, Any], key: str) -> str | None:
    """Возвращает колонку из конфигурации, если она объявлена."""
    promo_keys = {
        "promo_subgroup": "subgroup",
        "promo_status": "status",
        "promo_action_id": "action_id",
    }
    if key in promo_keys:
        promo_columns = horizons.get("promo_columns", {})
        if promo_keys[key] in promo_columns:
            return str(promo_columns[promo_keys[key]])
    columns = horizons.get("columns", {})
    return str(columns[key]) if key in columns else None


def _nonempty_text(values: pd.Series) -> pd.Series:
    """Возвращает булеву маску непустых текстовых значений."""
    text = values.astype("string").str.strip()
    return text.notna() & text.ne("") & text.str.lower().ne("nan")


def _promo_text(series: pd.Series, *, default: str = "none") -> pd.Series:
    """Нормализует промо-поля: пустые/прочерки -> default."""
    text = series.astype("string").fillna("").str.strip()
    bad = text.eq("") | text.str.lower().isin({"nan", "none", "nat", "<na>", "-", "—"})
    return text.where(~bad, default).astype(str)


def resolve_grain(horizons: dict[str, Any], model_config: dict[str, Any]) -> list[str]:
    """Фиксирует grain панели и сверяет его с target.grain."""
    expected = [*ENTITY_KEYS, _column(horizons, "date")]
    configured = model_config.get("target", {}).get("grain")
    if configured is None:
        return expected
    configured = [str(value) for value in configured]
    if configured != expected:
        raise ValueError(
            "target.grain должен быть "
            + ", ".join(expected)
            + "; получено: "
            + ", ".join(configured)
        )
    return expected


def _one_to_one(left: pd.Series, right: pd.Series) -> bool:
    """Проверяет взаимно-однозначное соответствие двух категориальных колонок."""
    data = pd.DataFrame(
        {
            "left": _promo_text(left, default=""),
            "right": _promo_text(right, default=""),
        }
    )
    data = data[(data["left"] != "") & (data["right"] != "")]
    if data.empty:
        return False
    per_left = data.groupby("left", sort=False)["right"].nunique()
    per_right = data.groupby("right", sort=False)["left"].nunique()
    return bool((per_left <= 1).all() and (per_right <= 1).all())


def _store_format_group(values: pd.Series) -> pd.Series:
    """Сводит формат ТТ к категориям РЦ и Розница без числового кодирования."""
    text = _promo_text(values, default="не указано")
    lowered = text.str.lower()
    distribution = lowered.str.contains("рц|распределительн|distribution|dc", regex=True)
    retail = lowered.str.contains("розниц|магазин|тт|retail|store", regex=True)
    return pd.Series(
        np.where(distribution, "РЦ", np.where(retail, "Розница", text)),
        index=values.index,
        dtype=str,
    )


def _hash_promo_action(value: str, buckets: int = 1024) -> str:
    """Хеширует high-cardinality код акции в стабильный bucket."""
    text = str(value).strip()
    if text.lower() in {"", "none", "nan", "-", "—", "<na>", "nat"}:
        return "none"
    # Простой стабильный хеш без внешних зависимостей.
    acc = 2166136261
    for ch in text.encode("utf-8", errors="ignore"):
        acc ^= ch
        acc = (acc * 16777619) & 0xFFFFFFFF
    return f"promo_{acc % max(8, buckets)}"


def _grouped_shift(frame: pd.DataFrame, keys: list[str], column: str, periods: int) -> pd.Series:
    """Сдвигает колонку внутри группы по календарным строкам панели."""
    return frame.groupby(keys, sort=False, dropna=False)[column].shift(periods)


def _grouped_rolling(
    frame: pd.DataFrame,
    keys: list[str],
    column: str,
    window: int,
    how: str,
) -> pd.Series:
    """Считает rolling-статистику строго по прошлым строкам группы."""
    shifted = _grouped_shift(frame, keys, column, 1)
    helper = frame[keys].copy()
    helper["_value"] = shifted
    rolling = helper.groupby(keys, sort=False, dropna=False)["_value"].rolling(
        window, min_periods=max(2, window // 2)
    )
    if how == "mean":
        result = rolling.mean()
    elif how == "median":
        result = rolling.median()
    elif how == "std":
        result = rolling.std()
    elif how == "max":
        result = rolling.max()
    elif how == "q90":
        result = rolling.quantile(0.9)
    else:
        raise ValueError(f"Неизвестная rolling-статистика: {how}")
    result.index = result.index.droplevel(list(range(len(keys))))
    return result.reindex(frame.index)


def _grouped_positive_count(
    frame: pd.DataFrame, keys: list[str], column: str, window: int
) -> pd.Series:
    """Считает число прошлых ненулевых строк группы в окне."""
    shifted = _grouped_shift(frame, keys, column, 1).gt(0).astype(float)
    helper = frame[keys].copy()
    helper["_value"] = shifted
    rolling = helper.groupby(keys, sort=False, dropna=False)["_value"].rolling(
        window, min_periods=max(2, window // 2)
    )
    result = rolling.sum()
    result.index = result.index.droplevel(list(range(len(keys))))
    return result.reindex(frame.index)


def _grouped_croston(
    frame: pd.DataFrame,
    keys: list[str],
    date_column: str,
    column: str,
    alpha: float,
) -> pd.Series:
    """Считает Croston-оценку строго по прошлым значениям группы."""
    values = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    result = pd.Series(float("nan"), index=frame.index, dtype=float)
    for _, positions in frame.groupby(keys, sort=False, dropna=False).groups.items():
        ordered = sorted(positions, key=lambda idx: (frame.at[idx, date_column], idx))
        level = None
        interval = None
        gap = 0
        for offset, index in enumerate(ordered):
            if offset:
                gap += 1
                previous = float(values.at[ordered[offset - 1]])
                if previous > 0:
                    level = previous if level is None else alpha * previous + (1 - alpha) * level
                    interval = float(gap) if interval is None else alpha * gap + (1 - alpha) * interval
                    gap = 0
            if level is not None and interval and interval > 0:
                result.at[index] = level / interval
    return result


def panel_frequency(model_config: dict[str, Any]) -> str:
    """Возвращает шаг панели: ``D`` для дня или ``W`` для недели."""
    raw = str(model_config.get("data", {}).get("frequency", "D")).strip().upper()
    if raw in {"D", "DAY", "DAILY"}:
        return "D"
    if raw in {"W", "WEEK", "WEEKLY", "W-TUE"}:
        return "W"
    raise ValueError(f"Неизвестная частота панели data.frequency: {raw}")


def panel_step_days(model_config: dict[str, Any]) -> int:
    """Возвращает длину шага панели в днях."""
    return 7 if panel_frequency(model_config) == "W" else 1


def prepare_panel(
    frame: pd.DataFrame,
    horizons: dict[str, Any],
    model_config: dict[str, Any],
    metric: str,
    as_of: object,
    *,
    allow_empty_tail: bool = False,
) -> pd.DataFrame:
    """Агрегирует факт до дневной панели и заполняет пропущенные дни нулями."""
    cutoff = parse_as_of(as_of)
    resolve_grain(horizons, model_config)
    date_column = _column(horizons, "date")
    if date_column in frame.columns:
        known = pd.to_datetime(frame[date_column], errors="coerce").dropna()
        if not allow_empty_tail and not known.empty and cutoff > known.max().normalize():
            raise ValueError(
                f"Дата среза {cutoff.date()} позже последней даты данных "
                f"{known.max().normalize().date()}"
            )
    target_column = resolve_metric_column(metric, model_config)
    qty_column = _column(horizons, "qty")
    kg_column = _column(horizons, "kg")
    amount_column = _column(horizons, "amount_no_vat")
    promo_column = _column(horizons, "promo_operation")
    promo_type_column = _column(horizons, "promo_type")
    promo_article_column = _column(horizons, "promo_article")
    dimensions = [
        _column(horizons, "super_category"),
        _column(horizons, "category"),
        _column(horizons, "group"),
        _column(horizons, "brand"),
        _column(horizons, "channel"),
        _column(horizons, "store_format"),
        _column(horizons, "region"),
    ]
    for key in ("city", "legal_entity"):
        optional = _optional_column(horizons, key)
        if optional and optional in frame.columns and optional not in dimensions:
            dimensions.append(optional)
    required = [*ENTITY_KEYS, date_column, target_column, qty_column, amount_column]
    absent = [name for name in required if name not in frame.columns]
    if absent:
        raise ValueError(f"Для панели отсутствуют колонки: {', '.join(absent)}")

    work = frame.copy()
    work[date_column] = datetime_series(work[date_column])
    work = work[work[date_column].notna() & (work[date_column] <= cutoff)].copy()
    work[target_column] = numeric_series(work[target_column]).fillna(0.0)
    work[qty_column] = numeric_series(work[qty_column]).fillna(0.0)
    work[amount_column] = numeric_series(work[amount_column]).fillna(0.0)
    work["_target_value"] = work[target_column]
    work["_qty_value"] = work[qty_column]
    work["_kg_value"] = (
        numeric_series(work[kg_column]).fillna(0.0)
        if kg_column in work
        else 0.0
    )
    work["_amount_value"] = work[amount_column]
    work["_is_promo"] = _nonempty_text(work[promo_column]) if promo_column in work else False
    work["_promo_type"] = (
        work[promo_type_column].astype("string").fillna("none") if promo_type_column in work else "none"
    )
    work["_promo_article"] = (
        work[promo_article_column].astype("string").fillna("none")
        if promo_article_column in work
        else "none"
    )
    promo_subgroup_col = _optional_column(horizons, "promo_subgroup")
    promo_status_col = _optional_column(horizons, "promo_status") or _optional_column(
        horizons, "promo_operation"
    )
    promo_action_col = _optional_column(horizons, "promo_action_id") or _optional_column(
        horizons, "promo_article"
    )
    work["_promo_subgroup"] = (
        _promo_text(work[promo_subgroup_col]) if promo_subgroup_col and promo_subgroup_col in work else "none"
    )
    work["_promo_status"] = (
        _promo_text(work[promo_status_col]) if promo_status_col and promo_status_col in work else "none"
    )
    # Код/исходная акция: используем колонку статьи/кода акции как идентификатор кампании.
    raw_action = (
        work[promo_action_col].astype("string") if promo_action_col and promo_action_col in work else pd.Series("none", index=work.index, dtype="string")
    )
    work["_promo_action_id"] = _promo_text(raw_action)
    buckets = int(model_config.get("features", {}).get("promo", {}).get("action_hash_buckets", 1024))
    work["_promo_action_hash"] = work["_promo_action_id"].map(lambda v: _hash_promo_action(v, buckets=buckets))
    for dim in dimensions:
        if dim in work:
            work[dim] = work[dim].astype("string").fillna("не указано")
        else:
            work[dim] = "не указано"

    post_hoc = model_config.get("features", {}).get("post_hoc", {})
    shelf_life = post_hoc.get("shelf_life")
    return_amount = post_hoc.get("return_amount")
    shortfall = post_hoc.get("shortfall_qty")
    extras: list[str] = []
    for name in (shelf_life, return_amount, shortfall):
        if name and name in work.columns:
            work[name] = numeric_series(work[name]).fillna(0.0)
            extras.append(str(name))

    work["_target_promo"] = work["_target_value"].where(work["_is_promo"], 0.0)
    work["_target_nonpromo"] = work["_target_value"].where(~work["_is_promo"], 0.0)
    aggregations: dict[str, str] = {
        "_target_value": "sum",
        "_target_promo": "sum",
        "_target_nonpromo": "sum",
        "_qty_value": "sum",
        "_kg_value": "sum",
        "_amount_value": "sum",
        "_is_promo": "max",
        "_promo_type": "first",
        "_promo_article": "first",
        "_promo_subgroup": "first",
        "_promo_status": "first",
        "_promo_action_id": "first",
    }
    for dim in dimensions:
        aggregations[dim] = "first"
    if shelf_life and shelf_life in work:
        aggregations[str(shelf_life)] = "mean"
    if return_amount and return_amount in work:
        aggregations[str(return_amount)] = "sum"
    if shortfall and shortfall in work:
        aggregations[str(shortfall)] = "sum"

    work = work.dropna(subset=[*ENTITY_KEYS, date_column])
    grouped = (
        work.groupby([*ENTITY_KEYS, date_column], sort=False, dropna=False)
        .agg(aggregations)
        .reset_index()
        .rename(
            columns={
                "_target_value": TARGET,
                "_target_promo": "y_promo",
                "_target_nonpromo": "y_nonpromo",
                "_qty_value": "qty",
                "_kg_value": "kg",
                "_amount_value": "amount_no_vat",
            }
        )
    )
    grouped["unit_price"] = (
        grouped["amount_no_vat"].divide(grouped["qty"].where(grouped["qty"] > 0))
    )
    grouped["is_promo"] = grouped["_is_promo"].fillna(False).astype(int)
    grouped["promo_type"] = _promo_text(grouped["_promo_type"], default="none")
    grouped["promo_article"] = _promo_text(grouped["_promo_article"], default="none")
    grouped["promo_subgroup"] = _promo_text(grouped.get("_promo_subgroup", "none"), default="none")
    grouped["promo_status"] = _promo_text(grouped.get("_promo_status", "none"), default="none")
    grouped["promo_action_hash"] = grouped.get("_promo_action_id", "none").map(lambda v: _hash_promo_action(v, buckets=int(model_config.get("features", {}).get("promo", {}).get("action_hash_buckets", 1024))))
    grouped = grouped.drop(columns=["_is_promo", "_promo_type", "_promo_article", "_promo_subgroup", "_promo_status", "_promo_action_id"], errors="ignore")
    if shelf_life and shelf_life in grouped:
        grouped = grouped.rename(columns={str(shelf_life): "shelf_life"})
    if return_amount and return_amount in grouped:
        grouped = grouped.rename(columns={str(return_amount): "return_amount"})
    if shortfall and shortfall in grouped:
        grouped = grouped.rename(columns={str(shortfall): "shortfall_qty"})

    first_dates = grouped.groupby(list(ENTITY_KEYS), dropna=False)[date_column].min().reset_index()
    first_dates = first_dates.rename(columns={date_column: "_first_date"})
    entities = grouped[list(ENTITY_KEYS)].drop_duplicates()
    frequency = panel_frequency(model_config)
    calendar_dates = (
        pd.date_range(grouped[date_column].min(), cutoff, freq="W-TUE")
        if frequency == "W"
        else pd.date_range(grouped[date_column].min(), cutoff)
    )
    calendar = pd.DataFrame({date_column: calendar_dates})
    grid = entities.merge(calendar, how="cross").merge(first_dates, on=list(ENTITY_KEYS))
    grid = grid[grid[date_column] >= grid["_first_date"]].drop(columns=["_first_date"])
    panel = grid.merge(grouped, on=[*ENTITY_KEYS, date_column], how="left")
    panel = panel.sort_values([*ENTITY_KEYS, date_column]).reset_index(drop=True)

    keep_forward = [
        *dimensions,
        "unit_price", "shelf_life", "return_amount", "shortfall_qty",
        "promo_type", "promo_subgroup", "promo_status", "promo_action_hash", "promo_article",
        "store_format", "channel", "region", "city", "legal_entity",
    ]
    for name in keep_forward:
        if name in panel:
            panel[name] = panel.groupby(list(ENTITY_KEYS), sort=False, dropna=False)[name].ffill()
    # Категориальные контекстные поля: пустые значения не превращаем в числа.
    for name in ("store_format", "channel", "region", "city", "legal_entity", "promo_article"):
        if name in panel:
            panel[name] = _promo_text(panel[name], default="не указано")
    panel[TARGET] = panel[TARGET].fillna(0.0)
    panel["y_promo"] = panel.get("y_promo", 0.0)
    panel["y_nonpromo"] = panel.get("y_nonpromo", 0.0)
    panel["y_promo"] = pd.to_numeric(panel["y_promo"], errors="coerce").fillna(0.0)
    panel["y_nonpromo"] = pd.to_numeric(panel["y_nonpromo"], errors="coerce").fillna(0.0)
    panel["y_gross"] = pd.to_numeric(panel.get("y_gross", panel[TARGET]), errors="coerce").fillna(0.0)
    _yr = panel.get("y_return")
    if _yr is None:
        _yr = pd.Series(0.0, index=panel.index)
    panel["y_return"] = pd.to_numeric(_yr, errors="coerce").fillna(0.0)
    panel["y_net"] = pd.to_numeric(panel.get("y_net", panel["y_gross"] - panel["y_return"]), errors="coerce").fillna(0.0)
    policy = return_policy(model_config)
    target_name = primary_target_name(model_config)
    if target_name in panel:
        panel[TARGET] = pd.to_numeric(panel[target_name], errors="coerce").fillna(0.0)
    for name in (TARGET, "y_promo", "y_nonpromo", "y_gross", "y_return"):
        if name not in panel:
            continue
        values = pd.to_numeric(panel[name], errors="coerce")
        negative = values < 0
        if negative.any():
            allow_negative = policy == "net" and name in {TARGET, "y_net"}
            if allow_negative:
                continue
            count = int(negative.sum())
            minimum = float(values[negative].min())
            raise ValueError(
                f"Целевая переменная {name} содержит отрицательные значения "
                f"({count} шт., min={minimum:.6g}) после подготовки панели. "
                "Проверьте ML-файл/ingest: для возвратов используйте target.return_policy=net|separate."
            )
    panel["censored"] = panel[date_column] > (
        cutoff - pd.Timedelta(days=int(model_config["target"].get("censoring_days", 7)))
    )
    panel["is_censored"] = panel["censored"].fillna(False).astype(bool)
    panel["is_promo"] = panel["is_promo"].fillna(0).astype(int)
    for name in PROMO_CATEGORICAL_COLUMNS:
        default = "прогноз без промо-плана" if name == "promo_plan_label" else "none"
        values = panel[name] if name in panel else pd.Series(default, index=panel.index)
        panel[name] = _promo_text(values, default=default)
    # legacy/совместимость: старое поле хранит тот же хеш акции.
    panel["promo_article"] = panel["promo_action_hash"]
    promo_cfg = model_config.get("features", {}).get("promo", {})
    known_at_planning = bool(promo_cfg.get("known_at_planning", True))
    future_fill = int(promo_cfg.get("future_fill", 0))
    promo_columns = [
        promo_column,
        promo_type_column,
        promo_subgroup_col,
        promo_status_col,
        promo_action_col,
    ]
    plan_columns_present = any(
        name is not None and name in frame.columns for name in promo_columns
    )
    unknown_plan = panel["censored"].fillna(False) if "censored" in panel.columns else pd.Series(False, index=panel.index)
    unknown_plan = unknown_plan.astype(bool) if not known_at_planning else pd.Series(False, index=panel.index)
    if not plan_columns_present:
        unknown_plan = pd.Series(True, index=panel.index)
    if bool(unknown_plan.any()) and future_fill != 0:
        raise ValueError(
            "future_fill должен быть 0, если промо-план неизвестен на дату планирования"
        )
    panel["promo_plan_known"] = (~unknown_plan).astype(int)
    panel["promo_plan_label"] = np.where(
        unknown_plan, "прогноз без промо-плана", "promo_plan_known"
    )
    for name in PROMO_CATEGORICAL_COLUMNS:
        if name == "promo_plan_label":
            continue
        panel.loc[unknown_plan, name] = "none"
    panel.loc[unknown_plan, "is_promo"] = future_fill
    # Длительность/дни до-после акции восстанавливаются только из id акции и дат.
    panel = _add_promo_timing_features(panel)
    for name in ("qty", "kg", "amount_no_vat", "shelf_life", "return_amount", "shortfall_qty"):
        if name in panel:
            panel[name] = panel[name].fillna(0.0)
    panel["unit_price"] = panel["unit_price"].fillna(0.0)
    panel = add_promo_profile(panel, model_config, reference_date=as_of)
    return panel


def limit_entities(
    frame: pd.DataFrame,
    model_config: dict[str, Any],
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ограничивает панель по числу сущностей до оценки размера сетки.

    Сэмплирование выполняется по сущностям, а не по строкам, чтобы не разрывать
    временные ряды. При срабатывании результат помечается как иллюстративный.
    """
    max_rows = int(model_config.get("data", {}).get("max_rows_in_memory", 2_000_000))
    if max_rows <= 0 or DATE not in frame.columns:
        return frame, {"fraction": 1.0, "illustrative": False}
    dates = pd.to_datetime(frame[DATE], errors="coerce").dropna()
    if dates.empty:
        return frame, {"fraction": 1.0, "illustrative": False}
    entities = frame[list(ENTITY_KEYS)].drop_duplicates()
    days = int((dates.max().normalize() - dates.min().normalize()).days) + 1
    estimated = len(entities) * max((days + panel_step_days(model_config) - 1) // panel_step_days(model_config), 1)
    if estimated <= max_rows or len(entities) <= 1:
        return frame, {
            "fraction": 1.0,
            "illustrative": False,
            "estimated_panel_rows": int(estimated),
        }
    fraction = max(0.01, min(1.0, max_rows / estimated))
    by = next(
        (name for name in ("Категория", "Группа", "Супер Категория") if name in frame.columns),
        None,
    )
    selected_entities = entities.copy()
    if by:
        selected_entities = frame[[*ENTITY_KEYS, by]].drop_duplicates(
            subset=list(ENTITY_KEYS)
        )
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    if by:
        groups = selected_entities.groupby(by, sort=False, dropna=False)
    else:
        groups = [(None, selected_entities)]
    for _, group in groups:
        take = max(1, int(round(len(group) * fraction)))
        state = int(rng.integers(0, 1_000_000))
        parts.append(group.sample(n=min(take, len(group)), random_state=state))
    chosen = pd.concat(parts, ignore_index=True)[list(ENTITY_KEYS)].drop_duplicates()
    sampled = frame.merge(chosen, on=list(ENTITY_KEYS), how="inner")
    return sampled, {
        "fraction": fraction,
        "illustrative": True,
        "estimated_panel_rows": int(estimated),
        "entities_before": int(len(entities)),
        "entities_after": int(len(chosen)),
        "stratify_by": by or "без стратификации",
    }


def _calendar_features(frame: pd.DataFrame, date_column: str, country: str) -> None:
    """Добавляет календарные признаки и праздники РФ."""
    dates = frame[date_column]
    frame["dayofweek"] = dates.dt.day_of_week.astype("int16")
    frame["weekofyear"] = dates.dt.isocalendar().week.astype("int16")
    frame["month"] = dates.dt.month.astype("int8")
    frame["day"] = dates.dt.day.astype("int8")
    frame["is_weekend"] = dates.dt.day_of_week.ge(5).astype("int8")
    try:
        import holidays
    except ImportError as exc:
        raise ValueError("Для календарных признаков требуется пакет holidays") from exc
    years = sorted({int(year) for year in dates.dt.year.dropna().unique()})
    holiday_dates = holidays.country_holidays(country, years=years)
    frame["is_holiday"] = dates.dt.normalize().isin(holiday_dates).astype("int8")


def promo_mode(config: dict[str, Any]) -> str:
    """Возвращает режим учёта промо в ML-прогнозе."""
    mode = str(config.get("model", {}).get("promo_mode", "legacy")).strip().lower()
    if mode not in {"legacy", "separate_models"}:
        raise ValueError(f"Неизвестный режим промо: {mode}")
    return mode


def promo_scenario(config: dict[str, Any]) -> str:
    """Возвращает сценарий промо: ``none`` или ``historical``.

    Если ключ не задан, сохраняется прежнее поведение для D1-конфигов:
    отдельные модели с историческим профилем считаются сценарием historical.
    """
    raw = config.get("forecast", {}).get("promo_scenario")
    if raw is None or str(raw).strip() == "":
        source = str(
            config.get("model", {}).get("promo_profile", {}).get("source", "historical")
        ).strip().lower()
        return "historical" if promo_mode(config) == "separate_models" and source == "historical" else "none"
    scenario = str(raw).strip().lower()
    if scenario not in {"none", "historical"}:
        raise ValueError(f"Неизвестный сценарий промо: {scenario}")
    return scenario


def promo_future_source(config: dict[str, Any]) -> str:
    """Возвращает источник будущего промо-флага для панели."""
    raw = config.get("features", {}).get("promo", {}).get("future_source")
    if raw is None or str(raw).strip() == "":
        return "historical" if promo_scenario(config) == "historical" else "none"
    source = str(raw).strip().lower()
    if source not in {"none", "historical"}:
        raise ValueError(f"Неизвестный источник будущего промо: {source}")
    return source


def _promo_profile_config(config: dict[str, Any]) -> dict[str, Any]:
    """Возвращает настройки исторического промо-профиля."""
    raw = config.get("model", {}).get("promo_profile", {})
    return raw if isinstance(raw, dict) else {}


def _safe_rate(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Считает долю с защитой от деления на ноль."""
    num = pd.to_numeric(numerator, errors="coerce").fillna(0.0)
    den = pd.to_numeric(denominator, errors="coerce").fillna(0.0)
    return pd.Series(np.where(den > 0, num / den, 0.0), index=num.index, dtype=float)


def _add_promo_timing_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Добавляет длительность акции и дни до/после по action hash + датам."""
    result = frame.copy()
    action = _promo_text(result.get("promo_action_hash", "none"), default="none")
    is_promo = pd.to_numeric(result.get("is_promo", 0), errors="coerce").fillna(0).astype(int).eq(1)
    active = is_promo & action.ne("none")
    result["promo_duration_days"] = 0
    result["promo_days_since_start"] = 0
    result["promo_days_to_end"] = 0
    result["promo_is_active"] = active.astype(int)
    if not active.any():
        return result
    # считаем по каждой сущности+акции
    keys = [*ENTITY_KEYS]
    tmp = result.loc[active, [*keys, DATE, "promo_action_hash"]].copy()
    tmp[DATE] = pd.to_datetime(tmp[DATE], errors="coerce")
    grp = tmp.groupby([*keys, "promo_action_hash"], dropna=False)[DATE]
    stats = grp.agg(["min", "max"]).rename(columns={"min": "_start", "max": "_end"})
    tmp = tmp.join(stats, on=[*keys, "promo_action_hash"])
    tmp["promo_duration_days"] = ((tmp["_end"] - tmp["_start"]).dt.days + 1).clip(lower=0)
    tmp["promo_days_since_start"] = ((tmp[DATE] - tmp["_start"]).dt.days).clip(lower=0)
    tmp["promo_days_to_end"] = ((tmp["_end"] - tmp[DATE]).dt.days).clip(lower=0)
    cols = ["promo_duration_days", "promo_days_since_start", "promo_days_to_end"]
    result.loc[tmp.index, cols] = tmp[cols].astype(int)
    # для строк без активной акции оставляем 0
    for col in cols:
        result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0).astype(int)
    return result


def _historical_promo_profile(panel: pd.DataFrame, config: dict[str, Any], reference_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Строит исторический промо-профиль без утечки будущего.

    Профиль считается только по строкам с известным фактом (`y` не NaN) и по
    датам до reference_date/as_of. Для будущих дат берётся наиболее специфичный доступный
    уровень: категория+день недели+месяц, затем категория+месяц, затем категория.
    """
    profile_cfg = _promo_profile_config(config)
    window_days = max(7, int(profile_cfg.get("window_days", 56)))
    min_history_days = max(1, int(profile_cfg.get("min_history_days", 28)))
    source = panel.copy()
    source[DATE] = pd.to_datetime(source[DATE], errors="coerce")
    source = source[source[DATE].notna()].copy()
    known = source[source[TARGET].notna()].copy()
    known = known.sort_values(DATE)
    if known.empty:
        out = source[[*ENTITY_KEYS, DATE]].copy()
        out["promo_rate_hist"] = 0.0
        out["promo_share_hist"] = 0.0
        return out
    if reference_date is not None:
        max_date = pd.Timestamp(reference_date).normalize()
        known = known[known[DATE] <= max_date].copy()
        if known.empty:
            out = source[[*ENTITY_KEYS, DATE]].copy()
            out["promo_rate_hist"] = 0.0
            out["promo_share_hist"] = 0.0
            return out
    else:
        max_date = known[DATE].max().normalize()
    history_start = max_date - pd.Timedelta(days=window_days - 1)
    hist = known[known[DATE] >= history_start].copy()
    if hist.empty or hist[DATE].nunique() < min_history_days:
        hist = known.copy()

    hist["_dow"] = hist[DATE].dt.day_of_week.astype("int16")
    hist["_month"] = hist[DATE].dt.month.astype("int16")
    hist["_promo_qty"] = pd.to_numeric(hist.get("y_promo", 0.0), errors="coerce").fillna(0.0)
    hist["_total_qty"] = pd.to_numeric(hist.get(TARGET, 0.0), errors="coerce").fillna(0.0)
    hist["_promo_flag"] = (hist["_promo_qty"] > 0).astype(float)

    base = source[[*ENTITY_KEYS, DATE] + (["Категория"] if "Категория" in source.columns else [])].copy()
    base["_dow"] = base[DATE].dt.day_of_week.astype("int16")
    base["_month"] = base[DATE].dt.month.astype("int16")
    if "Категория" not in base.columns:
        base["Категория"] = "не указано"

    def agg(keys: list[str], suffix: str) -> pd.DataFrame:
        grouped = hist.groupby(keys, dropna=False).agg(
            _promo_days=("_promo_flag", "sum"),
            _days=("_promo_flag", "size"),
            _promo_qty=("_promo_qty", "sum"),
            _total_qty=("_total_qty", "sum"),
        ).reset_index()
        grouped[f"rate_{suffix}"] = _safe_rate(grouped["_promo_days"], grouped["_days"])
        grouped[f"share_{suffix}"] = _safe_rate(grouped["_promo_qty"], grouped["_total_qty"])
        return grouped[[*keys, f"rate_{suffix}", f"share_{suffix}"]]

    cat_dow_month = agg(["Категория", "_dow", "_month"], "cdm")
    cat_month = agg(["Категория", "_month"], "cm")
    cat = agg(["Категория"], "c")
    global_rate = float((hist["_promo_flag"] > 0).mean())
    global_share = float(_safe_rate(hist["_promo_qty"], hist["_total_qty"]).mean())

    merged = base.merge(cat_dow_month, on=["Категория", "_dow", "_month"], how="left")
    merged = merged.merge(cat_month, on=["Категория", "_month"], how="left")
    merged = merged.merge(cat, on=["Категория"], how="left")
    merged["promo_rate_hist"] = (
        merged["rate_cdm"].fillna(merged["rate_cm"]).fillna(merged["rate_c"]).fillna(global_rate)
    )
    merged["promo_share_hist"] = (
        merged["share_cdm"].fillna(merged["share_cm"]).fillna(merged["share_c"]).fillna(global_share)
    )
    return merged[[*ENTITY_KEYS, DATE, "promo_rate_hist", "promo_share_hist"]]


def add_promo_profile(panel: pd.DataFrame, config: dict[str, Any], reference_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Добавляет исторический промо-профиль к панели."""
    if (
        "promo_rate_hist" in panel.columns
        and "promo_share_hist" in panel.columns
        and panel["promo_rate_hist"].notna().all()
        and panel["promo_share_hist"].notna().all()
    ):
        return panel
    profile_cfg = _promo_profile_config(config)
    source = str(profile_cfg.get("source", "historical")).strip().lower()
    if source in {"none", "off", "disabled", "zero"}:
        result = panel.copy()
        result["promo_rate_hist"] = 0.0
        result["promo_share_hist"] = 0.0
        return result
    if source != "historical":
        raise ValueError(f"Неизвестный источник промо-профиля: {source}")
    profile = _historical_promo_profile(panel, config, reference_date=reference_date)
    merged = panel.merge(profile, on=[*ENTITY_KEYS, DATE], how="left")
    merged["promo_rate_hist"] = pd.to_numeric(merged["promo_rate_hist"], errors="coerce").fillna(0.0)
    merged["promo_share_hist"] = pd.to_numeric(merged["promo_share_hist"], errors="coerce").fillna(0.0)
    return merged


def _registry_entry(
    feature: str,
    source: str,
    max_lag_days: int,
    risk: str,
    available_at: str,
    scope: str = "temporal",
    window_days: int | None = None,
) -> dict[str, Any]:
    """Формирует JSON-совместимую запись реестра признака."""
    return {
        "feature": feature,
        "source": source,
        "max_source_lag_days": max_lag_days,
        "risk": risk,
        "available_at": available_at,
        "scope": scope,
        "window_days": window_days,
    }


def build_features(
    panel: pd.DataFrame,
    horizons: dict[str, Any],
    model_config: dict[str, Any],
    metric: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Строит point-in-time признаки и реестр их доступности."""
    date_column = _column(horizons, "date")
    target_column = resolve_metric_column(metric, model_config)
    config = model_config.get("features", {})
    slugs = list(config.get("lags", [7, 14, 21, 28, 35, 42]))
    windows = list(config.get("rolling_windows", [7, 14, 28, 56]))
    keys = [name for name in resolve_grain(horizons, model_config) if name != date_column]
    frame = panel.sort_values([*keys, date_column]).reset_index(drop=True).copy()
    registry: list[dict[str, Any]] = []

    for lag in slugs:
        name = f"lag_{lag}"
        frame[name] = _grouped_shift(frame, keys, TARGET, int(lag))
        registry.append(_registry_entry(name, target_column, int(lag), "low", "before_prediction"))

    for window in windows:
        for how in ("mean", "median", "std"):
            name = f"roll_{how}_{window}"
            frame[name] = _grouped_rolling(frame, keys, TARGET, int(window), how)
            registry.append(
                _registry_entry(
                    name,
                    target_column,
                    int(window),
                    "low",
                    "before_prediction",
                    window_days=int(window),
                )
            )

    intermittency = config.get("intermittency", {})
    if bool(intermittency.get("enabled", False)):
        intermittent_windows = [int(value) for value in intermittency.get("windows", windows)]
        alpha = float(intermittency.get("alpha", 0.2))
        if not 0.0 < alpha < 1.0:
            raise ValueError("features.intermittency.alpha должен быть в интервале (0, 1)")
        sale_date = pd.to_datetime(frame[DATE]).where(
            pd.to_numeric(frame[TARGET], errors="coerce").fillna(0.0) > 0
        )
        last_sale = frame.assign(_sale_date=sale_date).groupby(keys, sort=False)["_sale_date"].ffill()
        last_sale_prev = frame.assign(_last_sale=last_sale).groupby(keys, sort=False)["_last_sale"].shift(1)
        frame["days_since_last_sale"] = (
            pd.to_datetime(frame[DATE]) - pd.to_datetime(last_sale_prev)
        ).dt.days
        frame["days_since_last_sale"] = pd.to_numeric(frame["days_since_last_sale"], errors="coerce")
        registry.append(
            _registry_entry(
                "days_since_last_sale",
                target_column,
                0,
                "medium",
                "before_prediction",
                scope="past_target",
            )
        )
        for window in intermittent_windows:
            nonzero = _grouped_positive_count(frame, keys, TARGET, window)
            share = (nonzero / float(window)).clip(lower=0.0, upper=1.0).fillna(0.0)
            share_name = f"intermittent_nz_share_{window}"
            frame[share_name] = share
            registry.append(
                _registry_entry(
                    share_name,
                    target_column,
                    int(window),
                    "medium",
                    "before_prediction",
                    scope="past_target",
                    window_days=int(window),
                )
            )
            gap_name = f"mean_inter_sale_days_{window}"
            frame[gap_name] = float(window) / nonzero.clip(lower=1.0)
            registry.append(
                _registry_entry(
                    gap_name,
                    target_column,
                    int(window),
                    "medium",
                    "before_prediction",
                    scope="past_target",
                    window_days=int(window),
                )
            )
        croston_name = "intermittent_croston"
        frame[croston_name] = _grouped_croston(frame, keys, date_column, TARGET, alpha).fillna(0.0)
        registry.append(
            _registry_entry(
                croston_name,
                target_column,
                0,
                "medium",
                "before_prediction",
                scope="past_target",
            )
        )

    entity_ids = [str(name) for name in config.get("entity_ids", [])]
    unknown = sorted(set(entity_ids) - set(ENTITY_KEYS))
    if unknown:
        raise ValueError(
            "features.entity_ids содержит неизвестные сущности: "
            + ", ".join(unknown)
        )
    for name in entity_ids:
        if name not in frame:
            raise ValueError(f"features.entity_ids: в панели нет колонки {name}")
        frame[name] = frame[name].astype("string").fillna("не указано")
        registry.append(
            _registry_entry(
                name,
                "entity",
                0,
                "low",
                "known_in_advance",
                scope="entity",
            )
        )

    spike_config = config.get("spike", {})
    if spike_config.get("enabled", False):
        spike_windows = [int(value) for value in spike_config.get("windows", windows)]
        spike_keys = entity_ids or keys
        for window in spike_windows:
            specs = (
                (f"key_max_{window}", "max"),
                (f"key_q90_{window}", "q90"),
            )
            for name, how in specs:
                frame[name] = _grouped_rolling(frame, spike_keys, TARGET, window, how)
                registry.append(
                    _registry_entry(
                        name,
                        target_column,
                        int(window),
                        "medium",
                        "before_prediction",
                        scope="past_target",
                        window_days=int(window),
                    )
                )
            name = f"key_nz_count_{window}"
            frame[name] = _grouped_positive_count(frame, spike_keys, TARGET, window)
            registry.append(
                _registry_entry(
                    name,
                    target_column,
                    int(window),
                    "medium",
                    "before_prediction",
                    scope="past_target",
                    window_days=int(window),
                )
            )

    if config.get("calendar", True):
        _calendar_features(frame, date_column, str(config.get("holidays_country", "RU")))
        for name, source in (
            ("dayofweek", "calendar"),
            ("weekofyear", "calendar"),
            ("month", "calendar"),
            ("day", "calendar"),
            ("is_weekend", "calendar"),
            ("is_holiday", "calendar"),
        ):
            registry.append(_registry_entry(name, source, 0, "none", "known_in_advance"))

    promo_config = config.get("promo", {})
    if promo_config.get("enabled", True):
        known_at_planning = bool(promo_config.get("known_at_planning", True))
        available_at = "known_in_advance" if known_at_planning else "planning_assumption"
        for name in PROMO_CATEGORICAL_COLUMNS:
            default = "прогноз без промо-плана" if name == "promo_plan_label" else "none"
            if name not in frame:
                frame[name] = pd.Series(default, index=frame.index)
            frame[name] = _promo_text(frame[name], default=default)
            registry.append(
                _registry_entry(
                    name,
                    "promo",
                    0,
                    "low" if name == "promo_plan_label" else "medium",
                    available_at,
                    scope="same_row",
                )
            )
        frame["promo_article"] = frame["promo_action_hash"]
        for name in PROMO_TIMING_COLUMNS:
            if name in frame.columns:
                frame[name] = pd.to_numeric(frame[name], errors="coerce").fillna(0).astype(int)
                registry.append(
                    _registry_entry(
                        name,
                        "promo_calendar",
                        0,
                        "low",
                        available_at,
                        scope="same_row",
                    )
                )
        # Бинарный флаг остаётся только в панели и артефакте, не в матрице LightGBM.
        if "is_promo" in frame:
            frame["is_promo"] = pd.to_numeric(frame["is_promo"], errors="coerce").fillna(0).astype(int)

    profile_cfg = _promo_profile_config(model_config)
    if promo_mode(model_config) == "separate_models" and str(profile_cfg.get("source", "historical")).lower() == "historical":
        if "promo_rate_hist" not in frame:
            frame = add_promo_profile(frame, model_config, reference_date=pd.to_datetime(frame[date_column], errors='coerce').max())
        if "promo_share_hist" not in frame:
            frame["promo_share_hist"] = 0.0
        for name in ("promo_rate_hist", "promo_share_hist"):
            frame[name] = pd.to_numeric(frame[name], errors="coerce").fillna(0.0)
            registry.append(
                _registry_entry(
                    name,
                    "historical_promo_profile",
                    0,
                    "medium",
                    "known_in_advance",
                    scope="historical_profile",
                )
            )

    post_hoc = config.get("post_hoc", {})
    post_hoc_columns = {
        "posthoc_shelf_life": ("shelf_life", "medium"),
        "posthoc_return_amount": ("return_amount", "high"),
        "posthoc_shortfall": ("shortfall_qty", "high"),
    }
    for feature, (source_column, risk) in post_hoc_columns.items():
        if source_column in frame and post_hoc.get("enabled", True):
            frame[feature] = _grouped_shift(frame, keys, source_column, 1)
            registry.append(
                _registry_entry(
                    feature,
                    str(post_hoc.get(source_column, source_column)),
                    1,
                    risk,
                    "observed_after_shipment",
                    scope="post_hoc",
                )
            )
    if (
        post_hoc.get("unit_price", True)
        and "unit_price" in frame
        and target_column != _column(horizons, "amount_no_vat")
    ):
        frame["posthoc_unit_price"] = _grouped_shift(frame, keys, "unit_price", 1)
        registry.append(
            _registry_entry(
                "posthoc_unit_price",
                "Сумма без НДС / Отгружено шт",
                1,
                "medium",
                "observed_after_shipment",
                scope="post_hoc",
            )
        )

    for level in config.get("hierarchy_levels", []):
        if level not in frame:
            continue
        aggregate = (
            frame.groupby([level, date_column], sort=False, dropna=False)[TARGET]
            .sum()
            .reset_index()
            .sort_values([level, date_column])
        )
        feature = f"hier_mean_28_{level}"
        aggregate[feature] = _grouped_rolling(aggregate, [level], TARGET, 28, "mean")
        frame = frame.merge(aggregate[[level, date_column, feature]], on=[level, date_column], how="left")
        registry.append(
            _registry_entry(feature, target_column, 1, "medium", "before_prediction", window_days=28)
        )

    address_column = _column(horizons, "delivery_address")
    if address_column in frame.columns:
        frame["delivery_point"] = _promo_text(
            frame[address_column], default="не указано"
        )
        registry.append(
            _registry_entry(
                "delivery_point",
                address_column,
                0,
                "low",
                "known_in_advance",
                scope="entity",
            )
        )

    context_sources = {
        "store_format": ("store_format", "low"),
        "channel": ("channel", "low"),
        "region": ("region", "low"),
        "city": ("city", "low"),
        "legal_entity": ("legal_entity", "medium"),
    }
    client_column = _column(horizons, "client")
    for feature, (source_key, risk) in context_sources.items():
        source = _optional_column(horizons, source_key)
        if not source or source not in frame.columns:
            continue
        if feature == "store_format":
            frame[feature] = _promo_text(frame[source], default="не указано")
            frame["store_format_group"] = _store_format_group(frame[feature])
            registry.append(
                _registry_entry(
                    feature,
                    source,
                    0,
                    risk,
                    "known_in_advance",
                    scope="context",
                )
            )
            registry.append(
                _registry_entry(
                    "store_format_group",
                    f"{source} -> РЦ/Розница",
                    0,
                    risk,
                    "known_in_advance",
                    scope="context",
                )
            )
            continue
        if (
            feature == "legal_entity"
            and client_column in frame.columns
            and _one_to_one(frame[client_column], frame[source])
        ):
            frame.drop(columns=[feature], errors="ignore")
            registry.append(
                _registry_entry(
                    feature,
                    f"{source} (дублирует {client_column} 1:1)",
                    0,
                    "duplicate",
                    "excluded",
                    scope="excluded_duplicate",
                )
            )
            continue
        frame[feature] = _promo_text(frame[source], default="не указано")
        registry.append(
            _registry_entry(
                feature,
                source,
                0,
                risk,
                "known_in_advance",
                scope="context",
            )
        )

    return frame, registry


def feature_columns(
    frame: pd.DataFrame,
    registry: list[dict[str, Any]],
) -> list[str]:
    """Возвращает признаки в устойчивом порядке реестра."""
    return [item["feature"] for item in registry if item["feature"] in frame.columns]


def categorical_columns(registry: list[dict[str, Any]]) -> list[str]:
    """Возвращает категориальные признаки."""
    allowed = {
        "promo_type",
        "promo_article",
        "promo_subgroup",
        "promo_status",
        "promo_action_hash",
        "promo_plan_label",
        "delivery_point",
        "store_format",
        "store_format_group",
        "channel",
        "region",
        "city",
        "legal_entity",
    }
    return [
        item["feature"]
        for item in registry
        if not str(item.get("scope", "")).startswith("excluded")
        and (item["feature"] in allowed or item.get("scope") in {"entity", "context"})
    ]


def prepare_training_data(
    frame: pd.DataFrame,
    horizons: dict[str, Any],
    model_config: dict[str, Any],
    metric: str,
    as_of: object,
    target_name: str = TARGET,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str], list[str]]:
    """Готовит обучающую таблицу, реестр и списки признаков."""
    panel = prepare_panel(frame, horizons, model_config, metric, as_of)
    features, registry = build_features(panel, horizons, model_config, metric)
    date_column = _column(horizons, "date")
    cutoff = parse_as_of(as_of) - pd.Timedelta(
        days=int(model_config["target"].get("censoring_days", 7))
    )
    lags = list(model_config.get("features", {}).get("lags", [7]))
    minimal_lag = max(int(lag) for lag in lags) if lags else 1
    ready_column = f"lag_{minimal_lag}"
    training = features[features[date_column] <= cutoff].copy()
    if ready_column in training:
        training = training[training[ready_column].notna()].copy()
    if target_name not in training.columns:
        training[target_name] = 0.0
    training = training[training[target_name].notna()].reset_index(drop=True)
    columns = feature_columns(training, registry)
    categorical = categorical_columns(registry)
    return training, registry, columns, categorical


def make_feature_matrix(
    frame: pd.DataFrame,
    columns: list[str],
    categorical: list[str],
    categories: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Формирует матрицу признаков без масштабирования и target encoding."""
    matrix = pd.DataFrame(index=frame.index)
    for name in columns:
        if name not in frame:
            if name in categorical:
                matrix[name] = pd.Categorical(["не указано"] * len(frame), categories=["не указано"])
            else:
                matrix[name] = np.nan
            continue
        if name in categorical:
            values = frame[name].astype("string").fillna("не указано").astype(str)
            known = categories.get(name) if categories else None
            levels = sorted(set(known or values.unique()) | {"не указано"})
            if known:
                values = values.where(values.isin(levels), "не указано")
            matrix[name] = pd.Categorical(values, categories=levels)
        else:
            matrix[name] = pd.to_numeric(frame[name], errors="coerce")
    # safety: ensure no object dtypes remain
    for name in matrix.columns:
        if matrix[name].dtype == object:
            matrix[name] = pd.to_numeric(matrix[name], errors="coerce")
    return matrix


def category_levels(
    frame: pd.DataFrame,
    categorical: list[str],
) -> dict[str, list[str]]:
    """Фиксирует уровни категорий для воспроизводимого инференса."""
    return {
        name: sorted(
            set(frame[name].astype("string").fillna("не указано").astype(str).unique())
            | {"не указано"}
        )
        for name in categorical
        if name in frame
    }


def _future_nonpromo_value(
    panel: pd.DataFrame,
    column: str,
    cutoff: pd.Timestamp,
    default: str,
) -> str:
    """Возвращает типичное non-promo значение категории из истории до среза."""
    if column not in panel:
        return default
    history = panel[(panel[DATE] <= cutoff) & (panel["is_promo"] == 0)]
    values = history[column].dropna().astype(str)
    values = values[values.str.strip().ne("")]
    if values.empty:
        return default
    return str(values.mode().iloc[0])


def extend_future_panel(
    panel: pd.DataFrame,
    as_of: object,
    days: int,
    horizons: dict[str, Any],
    model_config: dict[str, Any],
) -> pd.DataFrame:
    """Добавляет будущие дни с неизвестной целью для рекурсивного прогноза."""
    date_column = _column(horizons, "date")
    cutoff = parse_as_of(as_of)
    last = (
        panel.sort_values([*ENTITY_KEYS, date_column])
        .groupby(list(ENTITY_KEYS), sort=False, dropna=False)
        .tail(1)
        .copy()
    )
    step_days = panel_step_days(model_config)
    future_dates = pd.date_range(
        cutoff + pd.Timedelta(days=step_days), periods=days, freq=f"{step_days}D"
    )
    chunks: list[pd.DataFrame] = []
    profile_cfg = _promo_profile_config(model_config)
    future_source = promo_future_source(model_config)
    use_profile = (
        future_source == "historical"
        and promo_mode(model_config) == "separate_models"
        and str(profile_cfg.get("source", "historical")).lower() == "historical"
    )
    promo_cfg = model_config.get("features", {}).get("promo", {})
    future_fill = int(promo_cfg.get("future_fill", 0))
    known_at_planning = bool(promo_cfg.get("known_at_planning", True))
    if not known_at_planning and future_fill != 0:
        raise ValueError(
            "future_fill должен быть 0, если промо-план неизвестен на дату планирования"
        )
    use_profile = known_at_planning and use_profile
    future_values = {
        "promo_type": _future_nonpromo_value(
            panel, "promo_type", cutoff, str(promo_cfg.get("future_type", "none"))
        ),
        "promo_subgroup": _future_nonpromo_value(panel, "promo_subgroup", cutoff, "none"),
        "promo_status": _future_nonpromo_value(panel, "promo_status", cutoff, "none"),
        "promo_action_hash": _future_nonpromo_value(panel, "promo_action_hash", cutoff, "none"),
        "promo_article": _future_nonpromo_value(
            panel, "promo_article", cutoff, str(promo_cfg.get("future_article", "none"))
        ),
    }
    if not known_at_planning:
        future_values = {name: "none" for name in future_values}
    for future_date in future_dates:
        chunk = last.copy()
        chunk[date_column] = future_date
        chunk[TARGET] = pd.NA
        chunk["y_promo"] = 0.0
        chunk["y_nonpromo"] = 0.0
        for name, value in future_values.items():
            chunk[name] = value
        chunk["censored"] = False
        chunk["is_promo"] = future_fill
        chunk["promo_plan_known"] = int(known_at_planning)
        chunk["promo_plan_label"] = (
            "promo_plan_known" if known_at_planning else "прогноз без промо-плана"
        )
        chunks.append(chunk)
    future = pd.concat(chunks, ignore_index=True)
    result = pd.concat([panel, future], ignore_index=True, sort=False)
    if use_profile:
        # Профиль считаем только по фактической истории (известная цель).
        history = result[result[TARGET].notna()].copy()
        if history.empty:
            history = result[result[date_column] <= cutoff].copy()
        profile_source = pd.concat([history, result[result[TARGET].isna()].copy()], ignore_index=True, sort=False)
        profile_source = profile_source.drop(columns=["promo_rate_hist", "promo_share_hist"], errors="ignore")
        result = add_promo_profile(profile_source, model_config, reference_date=cutoff)
        future_mask = result[TARGET].isna()
        rate = pd.to_numeric(result.loc[future_mask, "promo_rate_hist"], errors="coerce").fillna(0.0)
        share = pd.to_numeric(result.loc[future_mask, "promo_share_hist"], errors="coerce").fillna(0.0)
        result.loc[future_mask, "is_promo"] = ((rate >= 0.2) | (share >= 0.2)).astype(int).to_numpy()
    return _add_promo_timing_features(result)




def add_nonpromo_demand(
    panel: pd.DataFrame,
    model_config: dict[str, Any] | None = None,
) -> pd.Series:
    """Строит point-in-time non-promo спрос без нулей промо-дней.

    На non-promo днях берётся rolling-среднее фактических non-promo продаж за
    окно; на промо-днях значение переносится вперёд с последнего non-promo дня.
    Нули промо-дней не попадают в лаги и rolling-признаки.
    """
    config = (model_config or {}).get("features", {}).get("promo", {})
    window = int(config.get("nonpromo_impute_window_days", 28))
    if "y_nonpromo" not in panel:
        return pd.to_numeric(panel.get(TARGET, 0.0), errors="coerce").fillna(0.0)
    keys = list(ENTITY_KEYS)

    def _entity(group: pd.DataFrame) -> pd.Series:
        dates = pd.DatetimeIndex(group[DATE])
        values = pd.Series(
            pd.to_numeric(group["y_nonpromo"], errors="coerce").fillna(0.0).to_numpy(),
            index=dates,
        )
        if "is_promo" in group:
            known_mask = pd.to_numeric(group["is_promo"], errors="coerce").fillna(0).eq(0).to_numpy()
        else:
            known_mask = np.ones(len(group), dtype=bool)
        known = values[known_mask]
        if known.empty:
            return pd.Series(0.0, index=group.index)
        rolled = known.rolling(f"{window}D", min_periods=1).mean()
        aligned = rolled.reindex(dates).ffill().fillna(0.0)
        return pd.Series(aligned.to_numpy(), index=group.index)

    parts = [_entity(group) for _, group in panel.groupby(keys, sort=False)]
    demand = pd.concat(parts) if parts else pd.Series(dtype=float)
    demand = demand[~demand.index.duplicated(keep="first")]
    return pd.to_numeric(demand.reindex(panel.index), errors="coerce").fillna(0.0)


def feature_dataset_run(
    config_path: str = "configs/model.yaml",
    input_path: str | None = None,
    as_of: str | None = None,
    metric: str | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Строит и сохраняет point-in-time обучающий набор признаков."""
    report_progress(progress, 0, "ML-признаки: подготовка")
    horizons = load_config()
    config = load_yaml_config(
        config_path,
        required=("data", "paths", "target", "features"),
    )
    chosen_metric = metric or str(config["data"].get("metric", "units"))
    source = input_path or str(config["data"].get("input", config["paths"]["input"]))
    report_progress(progress, 8, "ML-признаки: чтение факта")
    frame = read_ml_fact(source, horizons, config, chosen_metric)
    frame, sampling = limit_entities(frame, config, int(config.get("model", {}).get("seed", 42)))
    report_progress(progress, 20, "ML-признаки: подготовка point-in-time признаков")
    requested = as_of or config["data"].get("as_of")
    cutoff = (
        parse_as_of(requested)
        if requested
        else frame[DATE].max().normalize()
    )
    training, registry, columns, categorical = prepare_training_data(
        frame, horizons, config, chosen_metric, cutoff
    )
    report_progress(progress, 74, "ML-признаки: запись Parquet")
    features_dir = str(config["paths"]["features"])
    write_parquet_atomic(f"{features_dir}/features.parquet", training)
    promo_columns = promo_artifact_columns(training)
    promo_frame = training[[*ENTITY_KEYS, DATE, *promo_columns]].copy()
    promo_path = write_parquet_atomic(f"{features_dir}/promo_features.parquet", promo_frame)
    report_progress(progress, 88, "ML-признаки: запись метаданных")
    write_json_atomic(
        f"{features_dir}/feature_registry.json",
        {
            "as_of": cutoff.strftime("%Y-%m-%d"),
            "metric": chosen_metric,
            "source": source,
            "features": registry,
            "feature_columns": columns,
            "categorical": categorical,
        },
    )
    posthoc = [
        item["feature"]
        for item in registry
        if item.get("scope") == "post_hoc" and item["feature"] in columns
    ]
    warnings = []
    if sampling.get("illustrative"):
        warnings.append(
            "Панель ограничена стратифицированной выборкой [ИЛЛЮСТРАТИВНО]: "
            f"{sampling['entities_after']} из {sampling['entities_before']} сущностей"
        )
    if posthoc:
        warnings.append(
            "Post-hoc признаки требуют аудита: " + ", ".join(posthoc)
        )
    if not bool(config.get("features", {}).get("promo", {}).get("known_at_planning", True)):
        warnings.append(
            "Промо-план на дату планирования неизвестен: future_fill=0, "
            "метка 'прогноз без промо-плана'"
        )
    metadata = {
        "as_of": cutoff.strftime("%Y-%m-%d"),
        "metric": chosen_metric,
        "rows": int(len(training)),
        "features": len(columns),
        "categorical": categorical,
        "post_hoc": posthoc,
        "sampling": sampling,
        "warnings": warnings,
        "output": f"{features_dir}/features.parquet",
        "promo_features": f"{features_dir}/promo_features.parquet",
    }
    write_json_atomic(f"{features_dir}/metadata.json", metadata)
    report_progress(progress, 97, "ML-признаки: подготовка сводки")
    rows = [
        {
            "as_of": metadata["as_of"],
            "метрика": chosen_metric,
            "строк": metadata["rows"],
            "признаков": metadata["features"],
            "файл": metadata["output"],
        }
    ]
    report_progress(progress, 100, "ML-признаки: готово")
    return {
        "title": "ML-признаки",
        "rows": rows,
        "warnings": warnings,
        "metadata": metadata,
    }
