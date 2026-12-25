"""Conservative recovery contract for comparable fixed-origin forecasts."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from ml.features import DATE, ENTITY_KEYS, promo_mode, promo_scenario, return_policy
from ml.hierarchical import is_hierarchical

PROTOCOL = "recovery_v2_fixed_origin"


def config_hash(config: dict[str, Any]) -> str:
    """Hash the effective configuration exactly as the training metadata does."""
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def validate_recovery_config(config: dict[str, Any]) -> bool:
    """Reject algorithms whose training and serving implementations disagree."""
    model = config.get("model", {})
    forecast = config.get("forecast", {})
    validation = config.get("validation", {})
    for name in ("routing", "hurdle", "direct_horizon", "per_horizon_models"):
        if (model.get(name) or {}).get("enabled", False):
            raise ValueError(f"[HOLD Recovery] model.{name}: нет подтверждённого train/serve parity")
    fixed = bool(validation.get("fixed_origin_simulation", False))
    if fixed:
        unsupported = [
            name for name in ("ensemble", "bias_correction", "sum_control")
            if (forecast.get(name) or {}).get("enabled", False)
        ]
        if (model.get("tuning") or {}).get("enabled", False):
            unsupported.append("tuning")
        if str((forecast.get("hierarchical") or {}).get("aggregation_level", "client_sku")) != "client_sku":
            unsupported.append("aggregation_level")
        if not is_hierarchical(config) or promo_scenario(config) != "none" or promo_mode(config) != "separate_models" or return_policy(config) != "exclude_gross":
            unsupported.append("grain/promo/return_policy")
        if str((model.get("promo_profile") or {}).get("source", "historical")).lower() not in {"none", "zero", "off", "disabled"}:
            unsupported.append("promo_profile")
        posthoc = config.get("features", {}).get("post_hoc") or {}
        if posthoc.get("enabled", False) or posthoc.get("unit_price", True):
            unsupported.append("post_hoc")
        if int(validation.get("embargo_days", 7)) != int(config.get("target", {}).get("censoring_days", 7)):
            unsupported.append("embargo_days != censoring_days")
        if validation.get("scheme", "rolling_origin") != "rolling_origin" or int(validation.get("test_window_weeks", 6)) != 6:
            unsupported.append("validation scheme/horizon")
        if int(validation.get("embargo_days", 7)) % 7:
            unsupported.append("embargo_days must align with W-TUE")
        if unsupported:
            raise ValueError("[HOLD Recovery] fixed-origin: неподдерживаемые настройки: " + ", ".join(unsupported))
    return fixed


def last_available(history: pd.DataFrame, evaluation: pd.DataFrame, target: str) -> np.ndarray:
    """Naive-last frozen at origin; zero fallback for genuinely unseen keys."""
    keys = list(ENTITY_KEYS)
    last = history.sort_values(DATE).drop_duplicates(keys, keep="last")
    actual = evaluation[keys].merge(last[keys + [target]], on=keys, how="left", validate="many_to_one")
    return pd.to_numeric(actual[target], errors="raise").fillna(0.0).to_numpy(float)


def align_predictions(evaluation: pd.DataFrame, predictions: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Align by key and date, never by row position; unseen entities get explicit zero."""
    keys = [*ENTITY_KEYS, DATE]
    if evaluation.duplicated(keys).any() or predictions.duplicated(keys).any():
        raise ValueError("Recovery: дубли ключей прогноза/оценки")
    merged = evaluation[keys].merge(predictions[keys + ["_primary"]], on=keys, how="left", validate="one_to_one", indicator=True)
    missing = merged["_merge"].ne("both")
    known_entities = pd.MultiIndex.from_frame(predictions[list(ENTITY_KEYS)].drop_duplicates())
    matched_entities = pd.MultiIndex.from_frame(merged[list(ENTITY_KEYS)]).isin(known_entities)
    if (missing.to_numpy() & matched_entities).any():
        raise ValueError("Recovery: пропуск forecast date у известной сущности")
    vals = pd.to_numeric(merged["_primary"], errors="raise")
    if not np.isfinite(vals[~missing].to_numpy(float)).all():
        raise ValueError("Recovery: нечисловой прогноз")
    return vals.fillna(0.0).to_numpy(float), int(missing.sum())


def frozen_benchmarks(
    history: pd.DataFrame, evaluation: pd.DataFrame, target: str
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Naive, rolling location and calendar seasonal naive on identical keys.

    Seasonal fallback is last available; other absent entities use zero.
    Window statistics are computed once at the cutoff, not updated by test facts.
    """
    keys = list(ENTITY_KEYS)
    ordered = history.sort_values(DATE)
    predictions = {"naive_last": last_available(ordered, evaluation, target)}
    for size in (4, 8):
        tail = ordered.groupby(keys, sort=False, dropna=False).tail(size)
        stats = tail.groupby(keys, dropna=False)[target].agg(["mean", "median"]).reset_index()
        aligned = evaluation[keys].merge(stats, on=keys, how="left", validate="many_to_one")
        for method in ("mean", "median"):
            predictions[f"{method}_{size}"] = aligned[method].fillna(0.0).to_numpy(float)
    expected = evaluation[[*keys, DATE]].copy()
    expected[DATE] = expected[DATE] - pd.Timedelta(weeks=52)
    seasonal = expected.merge(ordered[[*keys, DATE, target]], on=[*keys, DATE], how="left", validate="many_to_one")
    seasonal_values = pd.to_numeric(seasonal[target], errors="raise").to_numpy(float)
    fallback = np.isnan(seasonal_values)
    predictions["seasonal_naive_52"] = np.where(fallback, predictions["naive_last"], seasonal_values)
    return predictions, fallback


def benchmark_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    """Strict pooled metrics; never drop invalid pairs or hide zero denominator."""
    truth, forecast = np.asarray(actual, float), np.asarray(predicted, float)
    if truth.shape != forecast.shape or not len(truth) or not np.isfinite(truth).all() or not np.isfinite(forecast).all():
        raise ValueError("Recovery: missing, nonfinite or mismatched benchmark observations")
    delta = forecast - truth
    denominator = float(np.abs(truth).sum())
    return {
        "rows": len(truth),
        "coverage": 1.0,
        "actual_sum": float(truth.sum()),
        "forecast_sum": float(forecast.sum()),
        "absolute_error_sum": float(np.abs(delta).sum()),
        "wape_pct": float(100 * np.abs(delta).sum() / denominator) if denominator else None,
        "bias_pct": float(100 * delta.sum() / denominator) if denominator else None,
        "mae": float(np.abs(delta).mean()),
        "rmse": float(np.sqrt(np.mean(delta ** 2))),
    }
