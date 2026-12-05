from __future__ import annotations

"""Рекурсивный прогноз на 6 недель и запись Parquet-витрины."""

import math
from typing import Any

import numpy as np
import pandas as pd

from ml.progress import ProgressCallback, report_progress
from ml.features import (
    DATE,
    ENTITY_KEYS,
    TARGET,
    build_features,
    extend_future_panel,
    limit_entities,
    make_feature_matrix,
    parse_as_of,
    prepare_panel,
    read_ml_fact,
)
from storage import (
    load_config,
    load_yaml_config,
    read_json,
    resolve_writable,
    write_json_atomic,
    write_parquet_atomic,
    write_text_atomic,
)

LEVEL_ALIASES = {
    "client": "Клиент",
    "sku": "Номенклатура",
    "delivery_point": "Адрес доставки",
    "category": "Категория",
    "super_category": "Супер Категория",
    "region": "Область",
    "channel": "Канал продаж",
    "format": "ФорматТТ",
    "brand": "Торговая марка",
    "group": "Группа",
}


def parse_horizon_days(value: str | int | None, default_weeks: int = 6) -> int:
    """Приводит горизонт ``6w``/``42d`` к числу дней."""
    if value is None:
        return default_weeks * 7
    text = str(value).strip().lower()
    if text.endswith("w"):
        days = int(float(text[:-1]) * 7)
    elif text.endswith("d"):
        days = int(float(text[:-1]))
    else:
        days = int(float(text))
    if days < 1 or days > 84:
        raise ValueError("Горизонт должен быть от 1 до 84 дней")
    return days


def _resolve_run_id(run_id: str | None, paths: dict[str, Any]) -> str:
    """Берёт явный run_id или последнюю обученную модель."""
    if run_id:
        return run_id
    try:
        latest = read_json(str(paths["latest_model"]))
    except ValueError as exc:
        raise ValueError("Нет обученной модели: сначала выполните ml-train") from exc
    value = latest.get("run_id") if isinstance(latest, dict) else None
    if not value:
        raise ValueError("В latest_model.json нет run_id")
    return str(value)


def _normalize_levels(values: str | list[str] | None, config: dict[str, Any]) -> list[str]:
    """Приводит уровни прогноза к каноническим колонкам."""
    source = values if values is not None else config.get("forecast", {}).get(
        "levels", ["sku", "client", "delivery_point"]
    )
    items = source.split(",") if isinstance(source, str) else list(source)
    levels: list[str] = []
    for item in items:
        name = item.strip()
        if not name:
            continue
        canonical = LEVEL_ALIASES.get(name.lower(), name)
        if canonical not in levels:
            levels.append(canonical)
    return levels or list(ENTITY_KEYS)


def _ratio_table(history: pd.DataFrame) -> pd.DataFrame:
    """Считает исторические коэффициенты пересчёта шт/кг/сумма."""
    keys = list(ENTITY_KEYS)
    qty = pd.to_numeric(history.get("qty", 0), errors="coerce").fillna(0)
    kg = pd.to_numeric(history.get("kg", 0), errors="coerce").fillna(0)
    amount = pd.to_numeric(history.get("amount_no_vat", 0), errors="coerce").fillna(0)
    temp = history[keys].copy()
    temp["_qty"] = qty
    temp["_kg"] = kg
    temp["_amount"] = amount
    grouped = temp.groupby(keys, sort=False, dropna=False)[["_qty", "_kg", "_amount"]].sum().reset_index()
    global_qty = float(grouped["_qty"].sum())
    global_kg = float(grouped["_kg"].sum())
    global_amount = float(grouped["_amount"].sum())
    grouped["kg_per_unit"] = np.where(
        grouped["_qty"] > 0,
        grouped["_kg"] / grouped["_qty"],
        global_kg / global_qty if global_qty else 0.0,
    )
    grouped["amount_per_unit"] = np.where(
        grouped["_qty"] > 0,
        grouped["_amount"] / grouped["_qty"],
        global_amount / global_qty if global_qty else 0.0,
    )
    grouped["amount_per_kg"] = np.where(
        grouped["_kg"] > 0,
        grouped["_amount"] / grouped["_kg"],
        global_amount / global_kg if global_kg else 0.0,
    )
    return grouped[[*keys, "kg_per_unit", "amount_per_unit", "amount_per_kg"]]


def _predict_component(
    booster: Any,
    frame: pd.DataFrame,
    columns: list[str],
    categorical: list[str],
    levels: dict[str, list[str]],
) -> np.ndarray:
    """Предсказывает компонент прогноза и обрезает отрицательные значения."""
    if booster is None or frame.empty:
        return np.zeros(len(frame), dtype=float)
    matrix = make_feature_matrix(frame, columns, categorical, categories=levels)
    return np.clip(np.asarray(booster.predict(matrix), dtype=float), 0, None)


def _convert_primary(primary: np.ndarray, metric: str, ratios: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Пересчитывает прогноз выбранной метрики в шт, кг и сумму без НДС."""
    values = np.clip(np.asarray(primary, dtype=float), 0, None)
    kg_per_unit = pd.to_numeric(ratios.get("kg_per_unit", 0), errors="coerce").fillna(0).to_numpy()
    amount_per_unit = pd.to_numeric(ratios.get("amount_per_unit", 0), errors="coerce").fillna(0).to_numpy()
    amount_per_kg = pd.to_numeric(ratios.get("amount_per_kg", 0), errors="coerce").fillna(0).to_numpy()
    if metric == "units":
        units = values
        kg = units * kg_per_unit
        amount = units * amount_per_unit
    elif metric == "kg":
        kg = values
        units = np.divide(kg, kg_per_unit, out=np.zeros_like(kg), where=kg_per_unit > 0)
        amount = kg * amount_per_kg
    elif metric == "amount":
        amount = values
        units = np.divide(amount, amount_per_unit, out=np.zeros_like(amount), where=amount_per_unit > 0)
        kg = units * kg_per_unit
    else:
        raise ValueError(f"Неизвестная метрика модели: {metric}")
    return np.clip(units, 0, None), np.clip(kg, 0, None), np.clip(amount, 0, None)


def _future_one_day(
    working: pd.DataFrame,
    horizons: dict[str, Any],
    config: dict[str, Any],
    metric: str,
    columns: list[str],
    categorical: list[str],
    levels: dict[str, list[str]],
    booster: Any,
    promo_booster: Any | None,
    residual_low: float,
    residual_high: float,
    dimensions: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Добавляет один будущий день и возвращает обновлённую панель и прогноз."""
    working = extend_future_panel(working, working[DATE].max(), 1, horizons, config)
    future_date = working[DATE].max()
    features, _ = build_features(working, horizons, config, metric)
    current = features[features[DATE] == future_date].copy().reset_index(drop=True)
    if promo_booster is None:
        primary = _predict_component(booster, current, columns, categorical, levels)
        primary_nonpromo = primary
        promo_component = np.zeros(len(current), dtype=float)
    else:
        primary_nonpromo = _predict_component(booster, current, columns, categorical, levels)
        promo_component = _predict_component(promo_booster, current, columns, categorical, levels)
        primary = np.clip(primary_nonpromo + promo_component, 0, None)
    promo_rate = pd.to_numeric(current.get("promo_rate_hist", 0.0), errors="coerce").fillna(0.0).to_numpy()
    promo_share = pd.to_numeric(current.get("promo_share_hist", 0.0), errors="coerce").fillna(0.0).to_numpy()
    promo_factor = np.clip(np.maximum(promo_rate, promo_share), 0.0, 1.0)
    prediction = current[[*ENTITY_KEYS, DATE, *dimensions]].copy()
    prediction["_primary"] = primary
    prediction["_nonpromo"] = primary_nonpromo
    prediction["_promo"] = np.clip(promo_component, 0, None)
    prediction["_promo_rate"] = promo_factor
    prediction["_lower"] = np.clip(primary + residual_low, 0, None)
    prediction["_upper"] = np.clip(primary + residual_high, 0, None)
    working = working.merge(
        prediction[[*ENTITY_KEYS, DATE, "_primary", "_promo"]],
        on=[*ENTITY_KEYS, DATE],
        how="left",
    )
    mask = working[DATE] == future_date
    working.loc[mask, TARGET] = working.loc[mask, "_primary"].fillna(0)
    working.loc[mask, "y_promo"] = working.loc[mask, "_promo"].fillna(0)
    working.loc[mask, "y_nonpromo"] = (
        working.loc[mask, "_primary"].fillna(0) - working.loc[mask, "_promo"].fillna(0)
    ).clip(lower=0)
    working = working.drop(columns=["_primary", "_promo"])
    return working, prediction


def predict_run(
    run_id: str | None = None,
    horizon: str | int | None = None,
    level: str | list[str] | None = None,
    config_path: str = "configs/model.yaml",
    input_path: str | None = None,
    as_of: str | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Строит рекурсивный прогноз и сохраняет forecast_<N>w.parquet."""
    report_progress(progress, 0, "ML-прогноз: подготовка")
    horizons = load_config()
    config = load_yaml_config(
        config_path,
        required=("data", "forecast", "paths", "target", "features"),
    )
    if as_of is not None and str(as_of).strip():
        config["data"]["as_of"] = str(as_of).strip()
    paths = config["paths"]
    selected_run = _resolve_run_id(run_id, paths)
    metadata = read_json(f"{paths['models']}/{selected_run}/metadata.json")
    metric = str(metadata.get("metric", config["data"].get("metric", "units")))
    source = input_path or str(metadata.get("data_input") or config["data"]["input"])
    report_progress(progress, 8, "ML-прогноз: чтение факта")
    frame = read_ml_fact(source, horizons, config, metric)
    frame, entity_sampling = limit_entities(
        frame, config, int(metadata.get("seed", config.get("model", {}).get("seed", 42)))
    )
    requested_as_of = config["data"].get("as_of")
    as_of = (
        parse_as_of(requested_as_of)
        if requested_as_of
        else frame[DATE].max().normalize()
    )
    max_date = frame[DATE].max().normalize()
    if as_of > max_date:
        raise ValueError(
            f"Дата среза {as_of.date()} позже последней даты данных {max_date.date()}"
        )
    report_progress(progress, 18, "ML-прогноз: подготовка панели")
    slice_warnings: list[str] = []
    trained_as_of = str(metadata.get("as_of") or "").strip()
    if trained_as_of and as_of.strftime("%Y-%m-%d") != trained_as_of:
        slice_warnings.append(
            f"Дата среза {as_of.date()} отличается от даты обучения {trained_as_of}"
        )
    panel = prepare_panel(frame, horizons, config, metric, as_of)
    days = parse_horizon_days(horizon, int(config["forecast"].get("default_horizon_weeks", 6)))
    levels = _normalize_levels(level, config)
    dimensions = [
        name
        for name in (
            "Супер Категория",
            "Категория",
            "Группа",
            "Торговая марка",
            "Канал продаж",
            "ФорматТТ",
            "Область",
        )
        if name in panel
    ]
    import lightgbm as lgb

    model_path = resolve_writable(f"{paths['models']}/{selected_run}/model.txt")
    if not model_path.is_file():
        raise ValueError(f"Файл модели не найден: {model_path}")
    report_progress(progress, 22, "ML-прогноз: загрузка модели")
    booster = lgb.Booster(model_file=str(model_path))
    promo_booster = None
    promo_model_path = resolve_writable(f"{paths['models']}/{selected_run}/model_promo.txt")
    if promo_model_path.is_file():
        promo_booster = lgb.Booster(model_file=str(promo_model_path))
    columns = list(metadata["feature_columns"])
    categorical = list(metadata.get("categorical_features", []))
    levels_map = dict(metadata.get("category_levels", {}))
    residual_low, residual_high = metadata.get("interval_residuals", [-1.0, 1.0])
    working = panel.copy()
    future_parts: list[pd.DataFrame] = []
    day_count = max(1, days)
    for day_index in range(days):
        working, prediction = _future_one_day(
            working,
            horizons,
            config,
            metric,
            columns,
            categorical,
            levels_map,
            booster,
            promo_booster,
            float(residual_low),
            float(residual_high),
            dimensions,
        )
        future_parts.append(prediction)
        report_progress(
            progress,
            22 + 63 * (day_index + 1) / day_count,
            f"ML-прогноз: день {day_index + 1}/{days}",
        )
    future = pd.concat(future_parts, ignore_index=True)
    report_progress(progress, 87, "ML-прогноз: агрегация результата")
    history = panel[panel[DATE] > as_of - pd.Timedelta(days=28)]
    ratios = _ratio_table(history)
    future = future.merge(ratios, on=list(ENTITY_KEYS), how="left")
    for name in ("kg_per_unit", "amount_per_unit", "amount_per_kg"):
        future[name] = pd.to_numeric(future[name], errors="coerce").fillna(0.0)
    units, kg, amount = _convert_primary(
        future["_primary"].to_numpy(), metric, future
    )
    promo_units, promo_kg, promo_amount = _convert_primary(
        future.get("_promo", pd.Series(0.0, index=future.index)).to_numpy(), metric, future
    )
    nonpromo_units, nonpromo_kg, nonpromo_amount = _convert_primary(
        future.get("_nonpromo", future["_primary"]).to_numpy(), metric, future
    )
    lower_units, _, _ = _convert_primary(future["_lower"].to_numpy(), metric, future)
    upper_units, _, _ = _convert_primary(future["_upper"].to_numpy(), metric, future)
    future["Прогноз шт"] = units
    future["Прогноз кг"] = kg
    future["Прогноз сумма без НДС"] = amount
    future["Прогноз promo шт"] = promo_units
    future["Прогноз promo кг"] = promo_kg
    future["Прогноз promo сумма без НДС"] = promo_amount
    future["Прогноз non-promo шт"] = nonpromo_units
    future["Прогноз non-promo кг"] = nonpromo_kg
    future["Прогноз non-promo сумма без НДС"] = nonpromo_amount
    future["Профиль промо"] = pd.to_numeric(future.get("_promo_rate", 0.0), errors="coerce").fillna(0.0)
    future["Нижняя граница 80%"] = lower_units
    future["Верхняя граница 80%"] = upper_units
    future["Версия"] = selected_run
    illustrative = bool(metadata.get("sampling", {}).get("illustrative")) or bool(
        entity_sampling.get("illustrative")
    )
    status = "иллюстративно" if illustrative else "требует валидации"
    future["Статус"] = status
    columns_out = [
        *ENTITY_KEYS,
        DATE,
        "Прогноз шт",
        "Прогноз кг",
        "Прогноз сумма без НДС",
        "Прогноз promo шт",
        "Прогноз promo кг",
        "Прогноз promo сумма без НДС",
        "Прогноз non-promo шт",
        "Прогноз non-promo кг",
        "Прогноз non-promo сумма без НДС",
        "Профиль промо",
        "Нижняя граница 80%",
        "Верхняя граница 80%",
        "Версия",
        "Статус",
    ]
    output = future[[*columns_out, *dimensions]].copy()
    if set(levels) != set(ENTITY_KEYS):
        valid_levels = [name for name in levels if name in output]
        if valid_levels:
            numeric = [
                "Прогноз шт", "Прогноз кг", "Прогноз сумма без НДС",
                "Прогноз promo шт", "Прогноз promo кг", "Прогноз promo сумма без НДС",
                "Прогноз non-promo шт", "Прогноз non-promo кг", "Прогноз non-promo сумма без НДС",
                "Нижняя граница 80%", "Верхняя граница 80%",
            ]
            output = (
                output.groupby([*valid_levels, DATE], dropna=False)[numeric]
                .sum()
                .reset_index()
            )
            for name in ENTITY_KEYS:
                if name not in output:
                    output[name] = "Все"
            output["Профиль промо"] = 0.0
            output["Версия"] = selected_run
            output["Статус"] = status
            output = output[columns_out]
    output = output.sort_values([*ENTITY_KEYS, DATE]).reset_index(drop=True)
    output[DATE] = pd.to_datetime(output[DATE]).dt.normalize()
    weeks = max(1, math.ceil(days / 7))
    relative = f"{paths['forecasts']}/{selected_run}/forecast_{weeks}w.parquet"
    report_progress(progress, 93, "ML-прогноз: запись Parquet")
    write_parquet_atomic(relative, output)
    summary = (
        output.assign(_week=((output[DATE] - as_of).dt.days + 6) // 7)
        .groupby("_week", dropna=False)[["Прогноз шт", "Прогноз кг", "Прогноз сумма без НДС"]]
        .sum()
        .reset_index()
        .rename(columns={"_week": "Неделя"})
    )
    write_text_atomic(
        f"{paths['forecasts']}/{selected_run}/forecast_{weeks}w_summary.csv",
        summary.to_csv(index=False),
    )
    write_json_atomic(
        f"{paths['forecasts']}/{selected_run}/forecast_{weeks}w_metadata.json",
        {
            "run_id": selected_run,
            "as_of": as_of.strftime("%Y-%m-%d"),
            "horizon_days": days,
            "levels": levels,
            "rows": int(len(output)),
            "status": status,
            "metric": metric,
            "file": relative,
            "warnings": [
                "Прогноз является черновиком и требует валидации на отложенном периоде"
            ]
            + (
                ["Выборка иллюстративная: результаты не для управленческих решений"]
                if status == "иллюстративно"
                else []
            )
            + slice_warnings,
            "sampling": entity_sampling,
        },
    )
    summary["Неделя"] = summary["Неделя"].astype(int)
    for name in ("Прогноз шт", "Прогноз кг", "Прогноз сумма без НДС"):
        summary[name] = summary[name].astype(float).round(3)
    rows = summary.to_dict(orient="records")
    report_progress(progress, 100, "ML-прогноз: готово")
    return {
        "title": "ML-прогноз",
        "rows": rows,
        "output": relative,
        "warnings": [
            "Прогноз не является планом продаж; решение принимает владелец процесса"
        ]
        + (
            ["Панель прогноза ограничена стратифицированной выборкой [ИЛЛЮСТРАТИВНО]"]
            if entity_sampling.get("illustrative")
            else []
        )
        + slice_warnings,
        "forecast": output,
        "metadata": {
            "run_id": selected_run,
            "as_of": as_of.strftime("%Y-%m-%d"),
            "rows": int(len(output)),
            "levels": levels,
        },
    }
