from __future__ import annotations

"""Ансамбль недельного прогноза LightGBM и ETS."""

import math
from typing import Any

import numpy as np
import pandas as pd

from ml.features import DATE, ENTITY_KEYS
from storage import read_json


def ensemble_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Возвращает настройки ансамбля из конфигурации прогноза."""
    settings = config.get("forecast", {}).get("ensemble", {})
    return dict(settings) if isinstance(settings, dict) else {}


def is_ensemble_enabled(config: dict[str, Any]) -> bool:
    """Проверяет, включён ли ансамбль LightGBM и ETS."""
    return bool(ensemble_settings(config).get("enabled", False))


def _as_of_text(value: Any) -> str:
    """Приводит дату среза к формату ETS-отчёта."""
    if value is None:
        return ""
    if hasattr(value, "strftime"):
        return str(value.strftime("%Y-%m-%d"))
    return str(value).strip()[:10]


def _finite_float(value: Any) -> float:
    """Возвращает конечное число или ``nan``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _read_report(path: str, hint: str) -> Any:
    """Читает JSON-отчёт и добавляет понятную подсказку при отсутствии файла."""
    try:
        return read_json(path)
    except ValueError as exc:
        raise ValueError(f"{hint}: {exc}") from exc


def _fold_wape(rows: Any, model: str) -> float:
    """Считает средний WAPE по fold-строкам evaluation-отчёта."""
    values: list[float] = []
    if not isinstance(rows, list):
        return math.nan
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("модель", "")).strip().lower() != model:
            continue
        if str(row.get("метрика", "")).strip().lower() != "wape":
            continue
        split = str(row.get("разбиение", "")).strip().lower()
        if not split.startswith("fold ") or " / " in split:
            continue
        value = _finite_float(row.get("значение"))
        if math.isfinite(value):
            values.append(value)
    if not values:
        return math.nan
    return float(np.mean(values))


def _weight_bounds(settings: dict[str, Any]) -> tuple[float, float]:
    """Проверяет и возвращает границы веса ETS."""
    lower = _finite_float(settings.get("min_weight", 0.0))
    upper = _finite_float(settings.get("max_weight", 0.8))
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError("Веса ансамбля должны быть конечными числами")
    if lower < 0.0 or upper > 1.0 or lower > upper:
        raise ValueError("Диапазон веса ансамбля должен быть в [0, 1]")
    return lower, upper


def select_weight(
    config: dict[str, Any],
    run_id: str,
    paths: dict[str, Any],
    metric: str,
    as_of: Any,
    horizon_days: int,
) -> tuple[float, str, list[str]]:
    """Выбирает вес ETS из конфига или метрик rolling-origin."""
    settings = ensemble_settings(config)
    mode = str(settings.get("weight_mode", "fixed")).strip().lower()
    lower, upper = _weight_bounds(settings)
    warnings_list: list[str] = []
    if mode == "fixed":
        weight = _finite_float(settings.get("fixed_weight", 0.35))
    elif mode == "validation":
        evaluation = _read_report(
            f"{paths['evaluations']}/{run_id}.json",
            "Нет evaluation-отчёта LightGBM для выбора веса ансамбля",
        )
        ets_report = _read_report(
            f"{paths['evaluations']}/{run_id}_ets.json",
            "Нет ETS-отчёта для выбора веса ансамбля; сначала выполните ml-ets",
        )
        if str(ets_report.get("metric", "")) != str(metric):
            raise ValueError(
                "Метрика ETS-отчёта отличается от метрики модели: "
                f"{ets_report.get('metric')} != {metric}"
            )
        if _as_of_text(ets_report.get("as_of")) != _as_of_text(as_of):
            raise ValueError(
                "Дата среза ETS-отчёта отличается от даты прогноза: "
                f"{ets_report.get('as_of')} != {_as_of_text(as_of)}"
            )
        horizon_weeks = _finite_float(ets_report.get("horizon_weeks"))
        if horizon_weeks * 7 < horizon_days:
            raise ValueError(
                "Горизонт ETS-отчёта короче прогноза: "
                f"{horizon_weeks:g} недель < {horizon_days} дней"
            )
        lgbm_wape = _fold_wape(evaluation.get("rows"), "lightgbm")
        ets_wape = _finite_float(ets_report.get("metrics", {}).get("wape"))
        if (
            not math.isfinite(lgbm_wape)
            or lgbm_wape <= 0.0
            or not math.isfinite(ets_wape)
            or ets_wape <= 0.0
        ):
            raise ValueError(
                "Недостаточно метрик rolling-origin для выбора веса ансамбля"
            )
        weight = lgbm_wape / (lgbm_wape + ets_wape)
        warnings_list.append(
            f"Ансамбль: вес ETS {weight:.3f} выбран по среднему WAPE фолдов "
            f"LightGBM {lgbm_wape:.3f} и ETS {ets_wape:.3f}"
        )
    else:
        raise ValueError(f"Неизвестный forecast.ensemble.weight_mode: {mode}")
    if not math.isfinite(weight):
        raise ValueError("Вес ансамбля должен быть конечным числом")
    weight = float(np.clip(weight, lower, upper))
    return weight, mode, warnings_list


def read_ets_forecast(
    run_id: str,
    paths: dict[str, Any],
    metric: str,
    as_of: Any,
    horizon_days: int,
) -> pd.DataFrame:
    """Читает недельный ETS-прогноз и приводит его к колонкам панели."""
    report = _read_report(
        f"{paths['evaluations']}/{run_id}_ets.json",
        "Нет ETS-прогноза для ансамбля; сначала выполните ml-ets",
    )
    if str(report.get("run_id", "")) != str(run_id):
        raise ValueError("run_id в ETS-отчёте отличается от запрошенного")
    if str(report.get("metric", "")) != str(metric):
        raise ValueError("Метрика ETS-отчёта отличается от метрики модели")
    if _as_of_text(report.get("as_of")) != _as_of_text(as_of):
        raise ValueError("Дата среза ETS-отчёта отличается от даты прогноза")
    horizon_weeks = int(_finite_float(report.get("horizon_weeks")))
    if horizon_weeks * 7 < horizon_days:
        raise ValueError("Горизонт ETS-отчёта короче запрошенного прогноза")
    rows = report.get("forecast")
    if not isinstance(rows, list) or not rows:
        raise ValueError("В ETS-отчёте нет прогноза для ансамбля")
    frame = pd.DataFrame(rows)
    missing = [name for name in (*ENTITY_KEYS, "week_end", "forecast") if name not in frame]
    if missing:
        raise ValueError("В ETS-прогнозе отсутствуют колонки: " + ", ".join(missing))
    frame[DATE] = pd.to_datetime(frame["week_end"], errors="coerce")
    frame["_ets_primary"] = pd.to_numeric(frame["forecast"], errors="coerce")
    frame = frame[frame[DATE].notna() & frame["_ets_primary"].notna()].copy()
    frame["_ets_primary"] = frame["_ets_primary"].clip(lower=0.0)
    if frame.empty:
        raise ValueError("ETS-прогноз не содержит пригодных строк для ансамбля")
    return frame[[*ENTITY_KEYS, DATE, "_ets_primary"]].reset_index(drop=True)


def blend_forecast(
    future: pd.DataFrame,
    ets_frame: pd.DataFrame,
    weight: float,
) -> tuple[pd.DataFrame, list[str]]:
    """Смешивает недельный прогноз LightGBM с ETS по строкам панели."""
    required = [
        *ENTITY_KEYS,
        DATE,
        "_primary",
        "_primary_raw",
        "_nonpromo",
        "_promo",
        "_lower",
        "_upper",
    ]
    missing = [name for name in required if name not in future]
    if missing:
        raise ValueError("В прогнозе LightGBM отсутствуют колонки: " + ", ".join(missing))
    value = _finite_float(weight)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("Вес ETS должен быть числом из интервала [0, 1]")
    keys = [*ENTITY_KEYS, DATE]
    merged = future.merge(
        ets_frame[[*keys, "_ets_primary"]],
        on=keys,
        how="left",
        validate="many_to_one",
    )
    has_ets = merged["_ets_primary"].notna().to_numpy()
    raw = pd.to_numeric(merged["_primary"], errors="coerce").fillna(0.0).clip(lower=0.0)
    ets = pd.to_numeric(merged["_ets_primary"], errors="coerce").fillna(0.0).clip(lower=0.0)
    blended = raw + value * (ets - raw)
    factor = np.divide(
        blended.to_numpy(dtype=float),
        raw.to_numpy(dtype=float),
        out=np.ones(len(merged), dtype=float),
        where=raw.to_numpy(dtype=float) > 0.0,
    )
    for name in ("_nonpromo", "_promo", "_lower", "_upper"):
        values = pd.to_numeric(merged.get(name, 0.0), errors="coerce").fillna(0.0)
        merged[name] = np.where(has_ets, values.to_numpy(dtype=float) * factor, values)
    zero_mask = has_ets & (raw.to_numpy(dtype=float) <= 0.0)
    if zero_mask.any():
        for name in ("_nonpromo", "_lower", "_upper"):
            merged.loc[zero_mask, name] = blended[zero_mask]
    merged["_primary"] = np.where(has_ets, blended, raw)
    merged["_primary_raw"] = raw
    merged["_ets_primary"] = ets.where(has_ets)
    merged["_ensemble_weight"] = np.where(has_ets, value, 0.0)
    warnings_list: list[str] = []
    missing_count = int((~has_ets).sum())
    if missing_count:
        warnings_list.append(
            f"Ансамбль: ETS-прогноз отсутствует для {missing_count} строк, "
            "использован LightGBM"
        )
    return merged, warnings_list
