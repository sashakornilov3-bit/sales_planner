from __future__ import annotations

"""Рекурсивный прогноз на 6 недель и запись Parquet-витрины."""

import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.ensemble import (
    blend_forecast,
    is_ensemble_enabled,
    read_ets_forecast,
    select_weight,
)
from ml.hierarchical import (
    aggregate_weekly_frame,
    disaggregate_forecast,
    is_hierarchical,
    smooth_nonpromo_demand,
)
from ml.recovery import PROTOCOL, config_hash, validate_recovery_config
from ml.progress import ProgressCallback, report_progress
from ml.features import (
    DATE,
    ENTITY_KEYS,
    TARGET,
    add_nonpromo_demand,
    build_features,
    extend_future_panel,
    limit_entities,
    make_feature_matrix,
    panel_step_days,
    parse_as_of,
    prepare_panel,
    primary_target_name,
    promo_scenario,
    read_ml_fact,
    return_policy as config_return_policy,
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
    *,
    clip_negative: bool = True,
) -> np.ndarray:
    """Предсказывает компонент прогноза."""
    if booster is None or frame.empty:
        return np.zeros(len(frame), dtype=float)
    matrix = make_feature_matrix(frame, columns, categorical, categories=levels)
    values = np.asarray(booster.predict(matrix), dtype=float)
    return np.clip(values, 0, None) if clip_negative else values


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


def _daily_nonpromo_total(panel: pd.DataFrame, step_days: int = 1) -> pd.Series:
    """Возвращает non-promo итог панели с шагом день или неделя."""
    if "y_nonpromo" not in panel:
        return pd.Series(dtype=float)
    values = panel.groupby(DATE)["y_nonpromo"].sum()
    values.index = pd.to_datetime(values.index)
    frequency = "D" if step_days <= 1 else f"{int(step_days)}D"
    return values.sort_index().asfreq(frequency).fillna(0.0)


def _dow_reference(
    history: pd.Series,
    future_dates: pd.DatetimeIndex,
    window_days: int,
) -> pd.Series:
    """Строит reference по среднему итогу для каждого дня недели."""
    recent = history.tail(max(1, window_days))
    if recent.empty:
        return pd.Series(0.0, index=future_dates)
    by_dow = recent.groupby(recent.index.day_of_week).mean()
    fallback = float(recent.mean())
    values = [float(by_dow.get(date.day_of_week, fallback)) for date in future_dates]
    return pd.Series(values, index=future_dates)


def _reference_totals(
    panel: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    config: dict[str, Any],
) -> tuple[pd.Series, str, list[str]]:
    """Считает стабильный non-promo reference для контроля дневного итога."""
    control = config.get("forecast", {}).get("sum_control", {})
    if not bool(control.get("enabled", False)):
        return pd.Series(np.nan, index=future_dates), "off", []
    history = _daily_nonpromo_total(panel, panel_step_days(config))
    if history.empty:
        return (
            pd.Series(0.0, index=future_dates),
            "none",
            ["Контроль суммы: нет non-promo истории, reference равен нулю"],
        )
    method = str(control.get("method", "ets")).strip().lower()
    step_days = panel_step_days(config)
    weekly = step_days > 1
    min_periods = int(
        control.get("min_history_weeks", 52)
        if weekly
        else control.get("min_history_days", 56)
    )
    history_periods = int(
        control.get("history_weeks", 104)
        if weekly
        else control.get("history_days", 365)
    )
    fallback_periods = int(
        control.get("fallback_window_weeks", 26)
        if weekly
        else control.get("fallback_window_days", 56)
    )
    candidates = [52, 26, 13, 4] if weekly else [7, 4]
    seasonal_periods = next(
        (value for value in candidates if len(history) >= value * 2), None
    )
    recent = history.tail(max(min_periods, history_periods))
    if method == "ets" and len(recent) >= min_periods:
        try:
            from statsmodels.tsa.exponential_smoothing.ets import ETSModel

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ETSModel(
                    recent.to_numpy(dtype=float),
                    error="add",
                    trend="add",
                    damped_trend=True,
                    seasonal="add" if seasonal_periods else None,
                    seasonal_periods=seasonal_periods or 1,
                    initialization_method="estimated",
                )
                fitted = model.fit(disp=False, maxiter=1000)
                values = np.clip(
                    np.nan_to_num(fitted.forecast(len(future_dates)), nan=0.0),
                    0.0,
                    None,
                )
            return pd.Series(values, index=future_dates), "ets", []
        except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
            pass
    message = "Контроль суммы: ETS недоступен, использован сезонный fallback"
    return _dow_reference(history, future_dates, fallback_periods), "dow", [message]


def _apply_sum_control(
    prediction: pd.DataFrame,
    reference_total: float | None,
    max_ratio: float,
    mode: str = "cap",
) -> pd.DataFrame:
    """Сверяет дневной итог с reference и масштабирует компоненты."""
    result = prediction.copy()
    result["_control_applied"] = False
    raw_total = float(pd.to_numeric(result["_primary"], errors="coerce").fillna(0.0).sum())
    if (
        reference_total is None
        or not np.isfinite(reference_total)
        or reference_total <= 0
        or raw_total <= 0
        or (mode != "reconcile" and max_ratio <= 0)
    ):
        return result
    if mode == "reconcile":
        target_total = float(reference_total)
    else:
        target_total = min(raw_total, float(reference_total) * float(max_ratio))
    if abs(target_total - raw_total) <= 1e-9:
        return result
    factor = target_total / raw_total
    for name in ("_primary", "_nonpromo", "_lower", "_upper"):
        values = pd.to_numeric(result.get(name, 0.0), errors="coerce").fillna(0.0)
        result[name] = values * factor
    result["_control_applied"] = True
    return result


def _bias_correction_config(config: dict[str, Any]) -> dict[str, Any]:
    """Возвращает нормализованные настройки bias-коррекции прогноза."""
    raw = (config.get("forecast") or {}).get("bias_correction") or {}
    if not isinstance(raw, dict):
        raw = {}
    return {
        "enabled": bool(raw.get("enabled", False)),
        "mode": str(raw.get("mode", "global_multiplicative")),
        "source": str(raw.get("source", "validation_folds")),
        "folds": max(0, int(raw.get("folds", 2))),
        "clip_min": float(raw.get("clip_min", 0.7)),
        "clip_max": float(raw.get("clip_max", 1.3)),
        "min_actual": float(raw.get("min_actual", 1.0)),
    }


def _load_bias_correction(
    selected_run: str,
    paths: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Считает коэффициент смещения по validation-fold predictions."""
    settings = _bias_correction_config(config)
    result = {
        "enabled": settings["enabled"],
        "applied": False,
        "factor": 1.0,
        "mode": settings["mode"],
        "source": settings["source"],
        "folds_used": 0,
        "reason": "",
    }
    if not settings["enabled"]:
        result["reason"] = "disabled"
        return result
    if settings["mode"] != "global_multiplicative":
        result["reason"] = f"unsupported_mode:{settings['mode']}"
        return result
    pred_path = resolve_writable(f"{paths['models']}/{selected_run}/fold_predictions.parquet")
    if not pred_path.is_file():
        result["reason"] = "fold_predictions_missing"
        return result
    frame = pd.read_parquet(pred_path)
    if frame.empty or "y_true" not in frame.columns or "y_pred" not in frame.columns:
        result["reason"] = "fold_predictions_invalid"
        return result
    work = frame.copy()
    if "fold" in work.columns and settings["folds"] > 0:
        fold_ids = sorted(pd.to_numeric(work["fold"], errors="coerce").dropna().unique().tolist())
        selected_folds = set(fold_ids[-settings["folds"] :])
        work = work[pd.to_numeric(work["fold"], errors="coerce").isin(selected_folds)]
    actual = float(pd.to_numeric(work["y_true"], errors="coerce").fillna(0.0).sum())
    pred = float(pd.to_numeric(work["y_pred"], errors="coerce").fillna(0.0).sum())
    result["folds_used"] = int(pd.to_numeric(work.get("fold"), errors="coerce").dropna().nunique()) if "fold" in work.columns else 0
    result["actual_sum"] = actual
    result["pred_sum"] = pred
    if actual < settings["min_actual"] or pred <= 0:
        result["reason"] = "insufficient_totals"
        return result
    raw_factor = actual / pred
    factor = min(settings["clip_max"], max(settings["clip_min"], raw_factor))
    result["factor_raw"] = float(raw_factor)
    result["factor"] = float(factor)
    result["applied"] = True
    result["reason"] = "ok"
    return result


def _apply_bias_correction(output: pd.DataFrame, correction: dict[str, Any]) -> pd.DataFrame:
    """Применяет мультипликативную коррекцию смещения к прогнозным колонкам."""
    if not correction.get("applied"):
        return output
    factor = float(correction.get("factor", 1.0))
    if not np.isfinite(factor) or factor <= 0 or abs(factor - 1.0) <= 1e-9:
        return output
    result = output.copy()
    for name in (
        "Прогноз шт",
        "Прогноз кг",
        "Прогноз сумма без НДС",
        "Прогноз promo шт",
        "Прогноз promo кг",
        "Прогноз promo сумма без НДС",
        "Прогноз non-promo шт",
        "Прогноз non-promo кг",
        "Прогноз non-promo сумма без НДС",
        "Нижняя граница 80%",
        "Верхняя граница 80%",
    ):
        if name in result.columns:
            result[name] = pd.to_numeric(result[name], errors="coerce").fillna(0.0) * factor
    return result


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
    scenario: str,
    reference_total: float | None,
    max_ratio: float,
    control_mode: str = "cap",
    *,
    clip_negative: bool = True,
    return_booster: Any | None = None,
    return_policy: str = "exclude_gross",
    hurdle_booster: Any | None = None,
    hurdle_tau: float = 0.35,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Добавляет один будущий день и возвращает обновлённую панель и прогноз."""
    working = extend_future_panel(working, working[DATE].max(), 1, horizons, config)
    future_date = working[DATE].max()
    features, _ = build_features(working, horizons, config, metric)
    current = features[features[DATE] == future_date].copy().reset_index(drop=True)
    pred_gross = pred_return = None
    if return_policy == "separate":
        pred_gross = _predict_component(booster, current, columns, categorical, levels, clip_negative=True)
        pred_return = _predict_component(return_booster, current, columns, categorical, levels, clip_negative=True)
        primary = pred_gross - pred_return
        primary_nonpromo = primary
        promo_component = np.zeros(len(current), dtype=float)
    elif scenario == "none" or promo_booster is None:
        primary = _predict_component(booster, current, columns, categorical, levels, clip_negative=clip_negative)
        primary_nonpromo = primary
        promo_component = np.zeros(len(current), dtype=float)
    else:
        primary_nonpromo = _predict_component(booster, current, columns, categorical, levels, clip_negative=clip_negative)
        promo_component = _predict_component(promo_booster, current, columns, categorical, levels, clip_negative=True)
        primary = primary_nonpromo + promo_component
        if clip_negative:
            primary = np.clip(primary, 0, None)
    if hurdle_booster is not None and return_policy != "separate":
        matrix = make_feature_matrix(current, columns, categorical, categories=levels)
        prob = np.clip(np.asarray(hurdle_booster.predict(matrix), dtype=float), 0.0, 1.0)
        active = prob >= float(hurdle_tau)
        primary = np.where(active, primary, 0.0)
        primary_nonpromo = np.where(active, primary_nonpromo, 0.0)
        promo_component = np.where(active, promo_component, 0.0)
    promo_rate = pd.to_numeric(current.get("promo_rate_hist", 0.0), errors="coerce").fillna(0.0).to_numpy()
    promo_share = pd.to_numeric(current.get("promo_share_hist", 0.0), errors="coerce").fillna(0.0).to_numpy()
    promo_factor = np.clip(np.maximum(promo_rate, promo_share), 0.0, 1.0)
    prediction = current[[*ENTITY_KEYS, DATE, *dimensions]].copy()
    prediction["_primary"] = primary
    prediction["_primary_raw"] = primary
    prediction["_nonpromo"] = primary_nonpromo
    prediction["_promo"] = np.clip(promo_component, 0, None)
    if pred_gross is not None:
        prediction["_gross"] = pred_gross
    if pred_return is not None:
        prediction["_return"] = pred_return
    prediction["_promo_rate"] = 0.0 if scenario == "none" else promo_factor
    lower = primary + residual_low
    upper = primary + residual_high
    prediction["_lower"] = np.clip(lower, 0, None) if clip_negative else lower
    prediction["_upper"] = np.clip(upper, 0, None) if clip_negative else upper
    if scenario == "none" and return_policy != "separate":
        prediction = _apply_sum_control(
            prediction, reference_total, max_ratio, mode=control_mode
        )
    else:
        prediction["_control_applied"] = False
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
    )
    if clip_negative:
        working.loc[mask, "y_nonpromo"] = working.loc[mask, "y_nonpromo"].clip(lower=0)
    working = working.drop(columns=["_primary", "_promo"])
    return working, prediction


def _recovery_recursive(
    history: pd.DataFrame,
    dates: pd.DatetimeIndex,
    horizons: dict[str, Any],
    config: dict[str, Any],
    metric: str,
    columns: list[str],
    categorical: list[str],
    levels: dict[str, list[str]],
    booster: Any,
    residual_low: float = -1.0,
    residual_high: float = 1.0,
    dimensions: list[str] | None = None,
    progress: ProgressCallback | None = None,
) -> pd.DataFrame:
    """Shared CV/serve kernel; simulate embargo steps before requested dates."""
    if history.empty or len(dates) == 0:
        raise ValueError("Recovery: пустая история или горизонт")
    step = pd.Timedelta(days=panel_step_days(config))
    cutoff = pd.Timestamp(history[DATE].max())
    dates = pd.DatetimeIndex(dates).sort_values().unique()
    calendar = pd.date_range(cutoff + step, dates[-1], freq=step)
    if not dates.isin(calendar).all():
        raise ValueError("Recovery: даты горизонта не совпадают с календарём панели")
    working = history.copy()
    parts = []
    for index, date in enumerate(calendar):
        working, prediction = _future_one_day(
            working, horizons, config, metric, columns, categorical,
            levels, booster, None, residual_low, residual_high,
            dimensions or [], "none", None, 2.5,
        )
        if not prediction[DATE].eq(date).all() or prediction.empty:
            raise ValueError("Recovery: шаг прогноза не совпадает с календарём")
        if date in dates:
            parts.append(prediction)
        report_progress(progress, 22 + 63 * (index + 1) / len(calendar),
                        f"ML-прогноз: шаг {index + 1}/{len(calendar)}")
    return pd.concat(parts, ignore_index=True)


def _simulate_fixed_fold(
    panel: pd.DataFrame, evaluation: pd.DataFrame, available_through: object,
    horizons: dict[str, Any], config: dict[str, Any], metric: str,
    columns: list[str], categorical: list[str], levels: dict[str, list[str]],
    booster: Any,
) -> tuple[np.ndarray, int]:
    """Freeze available history, then forecast and key-align the whole evaluation panel."""
    from ml.recovery import align_predictions

    history = panel.loc[panel[DATE] <= pd.Timestamp(available_through)].copy()
    dates = pd.DatetimeIndex(evaluation[DATE].unique())
    forecast = _recovery_recursive(
        history, dates, horizons, config, metric, columns, categorical, levels, booster,
    )
    return align_predictions(evaluation, forecast)


def _load_run_config(paths: dict[str, Any], run_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Resolve the immutable run config, not the current GUI preset."""
    import yaml

    path = resolve_writable(f"{paths['models']}/{run_id}/resolved_config.yaml")
    if not path.is_file():
        path = resolve_writable(f"{paths['models']}/{run_id}/config_snapshot.yaml")
    if not path.is_file():
        raise ValueError("Recovery: отсутствует сохранённый конфиг запуска; переобучите модель")
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or config_hash(config) != metadata.get("config_hash"):
        raise ValueError("Recovery: хеш сохранённой конфигурации не совпадает с metadata")
    if config["paths"]["models"] != paths["models"]:
        raise ValueError("Recovery: каталог модели не соответствует сохранённому конфигу")
    return config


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
    if not run_id or not str(run_id).strip():
        raise ValueError("Recovery: укажите явный run_id, автоматический выбор модели отключён")
    paths = config["paths"]
    selected_run = _resolve_run_id(run_id, paths)
    metadata = read_json(f"{paths['models']}/{selected_run}/metadata.json")
    if metadata.get("run_id") != selected_run:
        raise ValueError("Recovery: run_id в metadata не совпадает")
    requested_config_hash = config_hash(config)
    config = _load_run_config(paths, selected_run, metadata)
    config_changed = requested_config_hash != metadata["config_hash"]
    fixed_origin = validate_recovery_config(config)
    if fixed_origin and metadata.get("validation_protocol") != PROTOCOL:
        raise ValueError("Recovery: этот run создан до исправления fixed-origin; переобучите модель")
    config["data"]["as_of"] = str(as_of).strip() if as_of is not None and str(as_of).strip() else metadata.get("as_of")
    paths = config["paths"]
    scenario = promo_scenario(config)
    if scenario == "none" and str(metadata.get("promo_mode", "")).lower() != "separate_models":
        raise ValueError(
            "Сценарий без промо требует модели separate_models: "
            "переобучите запуск с promo_mode=separate_models"
        )
    metric = str(metadata.get("metric", config["data"].get("metric", "units")))
    source = input_path or str(metadata.get("data_input") or config["data"]["input"])
    report_progress(progress, 8, "ML-прогноз: чтение факта")
    requested_as_of = config["data"].get("as_of")
    ingest_summary = None
    source_path = Path(str(source))
    cleaned_name = Path(str(config["paths"].get("cleaned_fact", "data/cleaned_fact.parquet"))).name
    if source_path.suffix.lower() in {".xlsx", ".xls"} and source_path.name != cleaned_name:
        from src.ingest import prepare_fact

        ingest_summary = prepare_fact(source, requested_as_of or "auto")
        source = str(resolve_writable(str(config["paths"].get("cleaned_fact", "data/cleaned_fact.parquet"))))
    frame = read_ml_fact(source, horizons, config, metric)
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
    hierarchical = is_hierarchical(config)
    forecast_origin = as_of
    if fixed_origin:
        if metadata.get("as_of") and forecast_origin < parse_as_of(metadata["as_of"]):
            raise ValueError("Recovery: origin раньше даты обучения; это утечка будущего")
        if forecast_origin.dayofweek != 1:
            raise ValueError("Recovery: для недельного прогноза дата origin должна быть вторником (W-TUE)")
        available = forecast_origin - pd.Timedelta(days=int(config["target"].get("censoring_days", 7)))
        available = available - pd.Timedelta(days=(available.dayofweek - 1) % 7)
        frame = frame[frame[DATE] <= available].copy()
        if frame.empty:
            raise ValueError("Recovery: нет доступной истории до цензурирования")
    else:
        available = as_of
    raw_frame = frame
    if hierarchical:
        frame = aggregate_weekly_frame(frame, horizons, config, metric, available)
    frame, entity_sampling = limit_entities(
        frame, config, int(metadata.get("seed", config.get("model", {}).get("seed", 42)))
    )
    report_progress(progress, 18, "ML-прогноз: подготовка панели")
    slice_warnings: list[str] = []
    if config_changed:
        slice_warnings.append("Использован сохранённый конфиг run_id, а не текущий пресет GUI/CLI")
    if fixed_origin:
        slice_warnings.append(f"Recovery: origin={forecast_origin.date()}, доступная история по {available.date()}; статус HOLD")
    if ingest_summary and ingest_summary.get("rows_excluded") is not None:
        exclusions = ingest_summary.get("exclusions", {})
        slice_warnings.append(
            "Перед прогнозом выполнен ingest: "
            f"kept={ingest_summary.get('rows_kept')}, excluded={ingest_summary.get('rows_excluded')}, "
            f"returns={exclusions.get('returns_rows', 0)}"
        )
    if hierarchical:
        slice_warnings.append(
            "Иерархический режим: недельный прогноз развёрнут по дням и адресам"
        )
    trained_as_of = str(metadata.get("as_of") or "").strip()
    if trained_as_of and as_of.strftime("%Y-%m-%d") != trained_as_of:
        slice_warnings.append(
            f"Дата среза {as_of.date()} отличается от даты обучения {trained_as_of}"
        )
    panel = prepare_panel(frame, horizons, config, metric, available, allow_empty_tail=fixed_origin)
    if scenario == "none" and not (
        hierarchical and not smooth_nonpromo_demand(config)
    ):
        panel[TARGET] = add_nonpromo_demand(panel, config)
    days = parse_horizon_days(horizon, int(config["forecast"].get("default_horizon_weeks", 6)))
    step_days = panel_step_days(config)
    if fixed_origin and (days % 7 or days > 42 or metric != "units"):
        raise ValueError("Recovery: поддерживаются полные 1–6 недель, метрика units")
    periods = max(1, math.ceil(days / step_days))
    future_dates = pd.date_range(
        as_of + pd.Timedelta(days=step_days), periods=periods, freq=f"{step_days}D"
    )
    control_cfg = config.get("forecast", {}).get("sum_control", {})
    ensemble_ctx: dict[str, Any] | None = None
    if is_ensemble_enabled(config):
        if scenario != "none":
            raise ValueError(
                "Ансамбль ETS и LightGBM поддерживает только forecast.promo_scenario=none"
            )
        if step_days <= 1:
            raise ValueError(
                "Ансамбль ETS и LightGBM требует недельного шага панели: "
                "используйте иерархический конфиг"
            )
        weight, weight_mode, weight_warnings = select_weight(
            config, selected_run, paths, metric, as_of, days
        )
        ets_frame = read_ets_forecast(
            selected_run, paths, metric, as_of, days
        )
        ensemble_ctx = {
            "weight": weight,
            "weight_mode": weight_mode,
            "ets_frame": ets_frame,
            "warnings": weight_warnings,
        }
    max_ratio = float(control_cfg.get("max_ratio", 2.5))
    control_mode = str(control_cfg.get("mode", "cap")).strip().lower()
    if control_mode not in {"cap", "reconcile"}:
        raise ValueError(f"Неизвестный forecast.sum_control.mode: {control_mode}")
    if scenario == "none":
        reference, reference_method, control_warnings = _reference_totals(
            panel, future_dates, config
        )
    else:
        reference = pd.Series(np.nan, index=future_dates)
        reference_method = "off"
        control_warnings = [
            "Контроль суммы доступен только для сценария без промо и пропущен"
        ] if bool(control_cfg.get("enabled", False)) else []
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

    policy = str(metadata.get("return_policy") or config_return_policy(config)).strip().lower()
    clip_negative = policy != "net"
    if policy == "net":
        slice_warnings.append("return_policy=net: прогноз может быть отрицательным; clipping отключён")
    model_path = resolve_writable(f"{paths['models']}/{selected_run}/model.txt")
    if not model_path.is_file():
        raise ValueError(f"Файл модели не найден: {model_path}")
    report_progress(progress, 22, "ML-прогноз: загрузка модели")
    booster = lgb.Booster(model_file=str(model_path))
    promo_booster = None
    promo_model_path = resolve_writable(f"{paths['models']}/{selected_run}/model_promo.txt")
    if scenario != "none" and promo_model_path.is_file():
        promo_booster = lgb.Booster(model_file=str(promo_model_path))
    hurdle_booster = None
    hurdle_cfg = dict(metadata.get("hurdle") or {})
    cfg_hurdle = (config.get("model") or {}).get("hurdle") or {}
    hurdle_enabled = bool(hurdle_cfg.get("enabled", False)) or bool(cfg_hurdle.get("enabled", False))
    hurdle_tau = float(cfg_hurdle.get("tau", hurdle_cfg.get("tau", 0.35)))
    if not math.isfinite(hurdle_tau) or hurdle_tau < 0.0 or hurdle_tau > 1.0:
        raise ValueError("model.hurdle.tau должен быть в [0, 1]")
    hurdle_model_name = str(hurdle_cfg.get("model_file") or "model_hurdle.txt")
    hurdle_model_path = resolve_writable(f"{paths['models']}/{selected_run}/{hurdle_model_name}")
    if hurdle_enabled and hurdle_model_path.is_file():
        hurdle_booster = lgb.Booster(model_file=str(hurdle_model_path))
        slice_warnings.append(f"Hurdle-фильтр включён: tau={hurdle_tau:.2f}")
    elif hurdle_enabled:
        slice_warnings.append("Hurdle-фильтр включён, но model_hurdle.txt не найден; фильтр пропущен")
    return_booster = None
    if policy == "separate":
        return_model_path = resolve_writable(f"{paths['models']}/{selected_run}/model_return.txt")
        gross_path = resolve_writable(f"{paths['models']}/{selected_run}/gross/model.txt")
        return_dir_path = resolve_writable(f"{paths['models']}/{selected_run}/return/model.txt")
        if gross_path.is_file():
            booster = lgb.Booster(model_file=str(gross_path))
        if return_dir_path.is_file():
            return_model_path = return_dir_path
        if not return_model_path.is_file():
            raise ValueError(f"Файл модели возвратов не найден: {return_model_path}")
        return_booster = lgb.Booster(model_file=str(return_model_path))
    columns = list(metadata["feature_columns"])
    categorical = list(metadata.get("categorical_features", []))
    levels_map = dict(metadata.get("category_levels", {}))
    residual_low, residual_high = metadata.get("interval_residuals", [-1.0, 1.0])
    working = panel.copy()
    future_parts: list[pd.DataFrame] = []
    day_count = max(1, periods)
    for day_index in range(0 if fixed_origin else periods):
        reference_value = reference.iloc[day_index]
        reference_total = (
            float(reference_value)
            if scenario == "none" and pd.notna(reference_value)
            else None
        )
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
            scenario,
            reference_total,
            max_ratio,
            control_mode,
            clip_negative=clip_negative,
            return_booster=return_booster,
            return_policy=policy,
            hurdle_booster=hurdle_booster,
            hurdle_tau=hurdle_tau,
        )
        future_parts.append(prediction)
        report_progress(
            progress,
            22 + 63 * (day_index + 1) / day_count,
            f"ML-прогноз: шаг {day_index + 1}/{periods}",
        )
    if fixed_origin:
        future = _recovery_recursive(
            panel, future_dates, horizons, config, metric, columns, categorical,
            levels_map, booster, float(residual_low), float(residual_high), dimensions, progress,
        )
    else:
        future = pd.concat(future_parts, ignore_index=True)
    ensemble_warnings: list[str] = []
    if ensemble_ctx is not None:
        raw_weekly = future.groupby(DATE)["_primary"].sum()
        ets_weekly = ensemble_ctx["ets_frame"].groupby(DATE)["_ets_primary"].sum()
        future, blend_warnings = blend_forecast(
            future, ensemble_ctx["ets_frame"], float(ensemble_ctx["weight"])
        )
        blended_weekly = future.groupby(DATE)["_primary"].sum()
        ensemble_ctx["weekly"] = [
            {
                "week_end": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "lgbm": float(raw_weekly.get(pd.Timestamp(date), 0.0)),
                "ets": float(ets_weekly.get(pd.Timestamp(date), 0.0)),
                "ensemble": float(blended_weekly.get(pd.Timestamp(date), 0.0)),
            }
            for date in future_dates
        ]
        ensemble_warnings.extend(ensemble_ctx["warnings"])
        ensemble_warnings.extend(blend_warnings)
    controlled = future.get("_control_applied", pd.Series(False, index=future.index))
    controlled = controlled.fillna(False).astype(bool)
    dates_controlled = int(future.loc[controlled, DATE].nunique())
    total_before = float(
        pd.to_numeric(future.get("_primary_raw", future["_primary"]), errors="coerce")
        .fillna(0.0)
        .sum()
    )
    total_after = float(
        pd.to_numeric(future["_primary"], errors="coerce").fillna(0.0).sum()
    )
    if dates_controlled:
        action = "сверен с reference" if control_mode == "reconcile" else "ограничен"
        control_warnings.append(
            f"Контроль суммы {action} "
            f"для {dates_controlled} из {periods} шагов: "
            f"{total_before:.0f} → {total_after:.0f} ({metric})"
        )
    report_progress(progress, 87, "ML-прогноз: агрегация результата")
    history = panel[panel[DATE] > available - pd.Timedelta(days=28)]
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
    if scenario == "none":
        future["Профиль промо"] = 0.0
    else:
        future["Профиль промо"] = pd.to_numeric(
            future.get("_promo_rate", 0.0), errors="coerce"
        ).fillna(0.0)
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
    if hierarchical:
        output = disaggregate_forecast(
            output, raw_frame, horizons, config, metric, available
        )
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
    bias_correction = _load_bias_correction(selected_run, paths, config)
    output = _apply_bias_correction(output, bias_correction)
    bias_warnings: list[str] = []
    if bias_correction.get("applied"):
        bias_warnings.append(
            "Применена bias-коррекция по validation: "
            f"factor={float(bias_correction['factor']):.4f} "
            f"(raw={float(bias_correction.get('factor_raw', 1.0)):.4f}, "
            f"folds={int(bias_correction.get('folds_used', 0))})"
        )
    elif bias_correction.get("enabled"):
        bias_warnings.append(
            f"Bias-коррекция включена, но не применена: {bias_correction.get('reason')}"
        )
    hurdle_meta = {
        "enabled": bool(hurdle_booster is not None),
        "tau": float(hurdle_tau),
        "model_file": hurdle_model_name,
    }
    weeks = max(1, math.ceil(days / 7))
    relative = f"{paths['forecasts']}/{selected_run}/forecast_{weeks}w.parquet"
    report_progress(progress, 93, "ML-прогноз: запись Parquet")
    if fixed_origin and resolve_writable(relative).exists():
        raise ValueError(f"Recovery: прогноз {relative} уже существует; перенесите его в архив перед повторным запуском")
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
    sum_control_meta = {
        "enabled": bool(control_cfg.get("enabled", False)),
        "mode": control_mode,
        "reference": reference_method,
        "max_ratio": max_ratio,
        "dates_controlled": dates_controlled,
        "total_before": total_before,
        "total_after": total_after,
    }
    ensemble_meta: dict[str, Any] = {"enabled": False}
    if ensemble_ctx is not None:
        ensemble_meta = {
            "enabled": True,
            "weight": float(ensemble_ctx["weight"]),
            "weight_mode": str(ensemble_ctx["weight_mode"]),
            "source": f"{paths['evaluations']}/{selected_run}_ets.json",
            "weekly": ensemble_ctx.get("weekly", []),
        }
    write_json_atomic(
        f"{paths['forecasts']}/{selected_run}/forecast_{weeks}w_metadata.json",
        {
            "run_id": selected_run,
            "config_hash": metadata["config_hash"],
            "validation_protocol": metadata.get("validation_protocol", "legacy_one_step_diagnostic"),
            "promotion_status": "HOLD",
            "available_through": available.strftime("%Y-%m-%d"),
            "as_of": as_of.strftime("%Y-%m-%d"),
            "horizon_days": days,
            "levels": levels,
            "rows": int(len(output)),
            "status": status,
            "metric": metric,
            "file": relative,
            "promo_scenario": scenario,
            "sum_control": sum_control_meta,
            "ensemble": ensemble_meta,
            "bias_correction": bias_correction,
            "hurdle": hurdle_meta,
            "hierarchical": bool(hierarchical),
            "warnings": [
                "Прогноз является черновиком и требует валидации на отложенном периоде"
            ]
            + (
                ["Выборка иллюстративная: результаты не для управленческих решений"]
                if status == "иллюстративно"
                else []
            )
            + slice_warnings
            + control_warnings
            + ensemble_warnings
            + bias_warnings,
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
        + slice_warnings
        + control_warnings
        + ensemble_warnings
        + bias_warnings,
        "forecast": output,
        "metadata": {
            "run_id": selected_run,
            "config_hash": metadata["config_hash"],
            "validation_protocol": metadata.get("validation_protocol", "legacy_one_step_diagnostic"),
            "promotion_status": "HOLD",
            "available_through": available.strftime("%Y-%m-%d"),
            "as_of": as_of.strftime("%Y-%m-%d"),
            "rows": int(len(output)),
            "levels": levels,
            "promo_scenario": scenario,
            "sum_control": sum_control_meta,
            "ensemble": ensemble_meta,
            "bias_correction": bias_correction,
            "hurdle": hurdle_meta,
            "hierarchical": bool(hierarchical),
        },
    }
