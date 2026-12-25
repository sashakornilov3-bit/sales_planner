from __future__ import annotations

"""Обучение LightGBM, подбор гиперпараметров и сохранение run-артефактов."""

import hashlib
import itertools
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.evaluate import mae, wape
from ml.hierarchical import (
    aggregate_weekly_frame,
    is_hierarchical,
    smooth_nonpromo_demand,
)
from ml.recovery import PROTOCOL, benchmark_metrics, frozen_benchmarks, validate_recovery_config
from ml.progress import ProgressCallback, report_progress
from ml.features import (
    DATE,
    ENTITY_KEYS,
    PROMO_CATEGORICAL_COLUMNS,
    TARGET,
    add_nonpromo_demand,
    build_features,
    categorical_columns,
    category_levels,
    feature_columns,
    limit_entities,
    make_feature_matrix,
    parse_as_of,
    prepare_panel,
    primary_target_name,
    promo_mode,
    promo_scenario,
    resolve_metric_column,
    return_policy,
)
from ml.objectives import resolve_objective
from ml.splits import inner_tuning_folds, rolling_origin_folds, select_fold
from storage import (
    load_config,
    load_yaml_config,
    read_json,
    resolve_writable,
    write_json_atomic,
    write_parquet_atomic,
    write_text_atomic,
)

DATE = "Дата"


def _hash_frame(frame: pd.DataFrame) -> str:
    """Считает устойчивый хеш среза данных."""
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="uint64")
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def _hash_config(config: dict[str, Any]) -> str:
    """Считает хеш конфигурации."""
    text = json.dumps(config, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _library_version() -> str:
    """Возвращает версию LightGBM."""
    import lightgbm

    return str(lightgbm.__version__)


def _candidate_params(config: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Формирует ограниченный список кандидатов для внутреннего подбора."""
    model = config["model"]
    base = dict(model.get("params", {}))
    base.update(
        {
            "random_state": seed,
            "n_jobs": int(model.get("num_threads", 1)),
            "deterministic": bool(model.get("deterministic", True)),
            "force_row_wise": bool(model.get("deterministic", True)),
            "verbose": -1,
        }
    )
    tuning = model.get("tuning", {})
    if not tuning.get("enabled", True):
        return [base]
    grid = tuning.get("grid", {})
    keys = sorted(grid)
    if not keys:
        return [base]
    max_candidates = max(1, int(tuning.get("max_candidates", 4)))
    candidates = [base]
    for values in itertools.product(*(grid[key] for key in keys)):
        if len(candidates) >= max_candidates:
            break
        candidate = dict(base)
        candidate.update(dict(zip(keys, values)))
        candidates.append(candidate)
    return candidates[:max_candidates]


def _native_params(
    params: dict[str, Any],
    seed: int,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    """Переводит sklearn-подобные имена в нативные параметры LightGBM."""
    source = dict(params)
    config = config or {}
    rounds = int(source.pop("n_estimators", 100))
    mapping = {
        "subsample": "bagging_fraction",
        "colsample_bytree": "feature_fraction",
        "n_jobs": "num_threads",
        "verbose": "verbosity",
        "random_state": "seed",
    }
    objective_patch, _ = resolve_objective(config)
    result = {
        "verbosity": -1,
        "seed": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
    }
    result.update(objective_patch)
    for key, value in source.items():
        mapped = mapping.get(key, key)
        if mapped in {"objective", "metric", "alpha", "tweedie_variance_power"}:
            continue
        result[mapped] = value
    if "bagging_fraction" in result and "bagging_freq" not in result:
        result["bagging_freq"] = 1
    return result, rounds


def _validate_target(values: np.ndarray, target_name: str, objective: str) -> np.ndarray:
    """Проверяет целевую переменную перед обучением."""
    clean = pd.to_numeric(pd.Series(values), errors="coerce")
    if clean.isna().any():
        bad = int(clean.isna().sum())
        raise ValueError(f"Целевая переменная {target_name} содержит {bad} пустых значений")
    array = clean.to_numpy(dtype=float)
    if objective == "tweedie" and np.any(array < 0):
        bad = int((array < 0).sum())
        minimum = float(array.min())
        raise ValueError(
            f"Целевая переменная {target_name} содержит отрицательные значения "
            f"({bad} шт., min={minimum:.6g}); Tweedie требует target >= 0. "
            "Проверьте ML-файл/ingest: исключите возвраты или очистите метрику."
        )
    if not np.all(np.isfinite(array)):
        bad = int((~np.isfinite(array)).sum())
        raise ValueError(f"Целевая переменная {target_name} содержит нечисловые значения: {bad}")
    return array


def _sample_weight_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Возвращает настройки весов наблюдений для обучения."""
    raw = ((config or {}).get("model") or {}).get("sample_weight") or {}
    if not isinstance(raw, dict):
        raw = {}
    mode = str(raw.get("mode", "time_decay")).strip().lower()
    half_life_weeks = float(raw.get("half_life_weeks", 52))
    min_weight = float(raw.get("min_weight", 0.1))
    target_power = float(raw.get("target_power", 0.5))
    cap_quantile = float(raw.get("cap_quantile", 0.99))
    if half_life_weeks <= 0:
        raise ValueError("model.sample_weight.half_life_weeks должен быть > 0")
    if not math.isfinite(min_weight) or min_weight <= 0 or min_weight > 1:
        raise ValueError("model.sample_weight.min_weight должен быть в (0, 1]")
    if not math.isfinite(target_power) or target_power < 0:
        raise ValueError("model.sample_weight.target_power должен быть >= 0")
    if not math.isfinite(cap_quantile) or not (0 < cap_quantile <= 1):
        raise ValueError("model.sample_weight.cap_quantile должен быть в (0, 1]")
    return {
        "enabled": bool(raw.get("enabled", False)),
        "mode": mode,
        "half_life_weeks": half_life_weeks,
        "min_weight": min_weight,
        "target_power": target_power,
        "cap_quantile": cap_quantile,
    }

def _routing_config(config: dict[str, Any] | None) -> dict[str, Any]:
    raw = ((config or {}).get("model") or {}).get("routing") or {}
    if not isinstance(raw, dict):
        raw = {}
    mode = str(raw.get("mode", "zero_share_3bucket")).strip().lower()
    return {
        "enabled": bool(raw.get("enabled", False)),
        "mode": mode,
        "min_segment_rows": int(raw.get("min_segment_rows", 500)),
    }


def _hurdle_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Возвращает настройки hurdle-классификатора (порог нулевого спроса)."""
    raw = ((config or {}).get("model") or {}).get("hurdle") or {}
    if not isinstance(raw, dict):
        raw = {}
    tau = float(raw.get("tau", 0.35))
    if not math.isfinite(tau) or tau < 0.0 or tau > 1.0:
        raise ValueError("model.hurdle.tau должен быть в [0, 1]")
    min_positive_rows = int(raw.get("min_positive_rows", 100))
    tau_grid = raw.get("tau_grid", [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5])
    if not isinstance(tau_grid, list) or not tau_grid:
        tau_grid = [tau]
    tau_grid = [float(x) for x in tau_grid]
    return {
        "enabled": bool(raw.get("enabled", False)),
        "tau": tau,
        "min_positive_rows": max(10, min_positive_rows),
        "calibrate": bool(raw.get("calibrate", False)),
        "apply_in_cv": bool(raw.get("apply_in_cv", False)),
        "tune_tau": bool(raw.get("tune_tau", False)),
        "tau_grid": tau_grid,
        "oof_feature": bool(raw.get("oof_feature", False)),
        "scale_pos_weight": raw.get("scale_pos_weight", "auto"),
        "calibration_method": str(raw.get("calibration_method", "platt")),
    }



def _time_decay_weights(
    frame: pd.DataFrame,
    config: dict[str, Any] | None,
    reference_date: pd.Timestamp | None = None,
) -> np.ndarray | None:
    """Строит веса наблюдений.

    Поддерживает режимы:
    - time_decay: новые строки важнее старых (point-in-time, по дате).
    - abs_target: больший вес строкам с большим |y| (приближает к WAPE).
    - time_decay_abs_target: произведение двух режимов.
    """
    settings = _sample_weight_config(config)
    if not settings["enabled"]:
        return None
    mode = settings["mode"]
    allowed = {"time_decay", "abs_target", "time_decay_abs_target"}
    if mode not in allowed:
        raise ValueError(f"Неизвестный model.sample_weight.mode: {mode}")
    if frame.empty:
        return None
    weights = np.ones(len(frame), dtype=float)
    if mode in {"time_decay", "time_decay_abs_target"}:
        if DATE not in frame:
            return None
        dates = pd.to_datetime(frame[DATE], errors="coerce")
        if dates.isna().all():
            return None
        ref = pd.Timestamp(reference_date) if reference_date is not None else pd.Timestamp(dates.max())
        if pd.isna(ref):
            ref = pd.Timestamp(dates.max())
        age_days = (ref - dates).dt.days.clip(lower=0).fillna(0).to_numpy(dtype=float)
        half_life_days = float(settings["half_life_weeks"]) * 7.0
        decay = np.power(0.5, age_days / half_life_days)
        weights = weights * np.clip(decay, float(settings["min_weight"]), 1.0)
    if mode in {"abs_target", "time_decay_abs_target"}:
        target_col = "_target_actual" if "_target_actual" in frame else TARGET
        if target_col not in frame:
            return None
        y = pd.to_numeric(frame[target_col], errors="coerce").fillna(0.0).abs().to_numpy(dtype=float)
        cap = float(np.quantile(y, float(settings["cap_quantile"]))) if len(y) else 0.0
        if cap > 0:
            y = np.clip(y, 0.0, cap) / cap
        else:
            y = np.where(y > 0, 1.0, 0.0)
        power = float(settings["target_power"])
        w = np.power(y + float(settings["min_weight"]), power)
        w = w / max(float(np.mean(w)), 1e-9)
        weights = weights * w
    if not np.all(np.isfinite(weights)):
        return None
    # For pure time_decay keep legacy scale (max=1). For abs_target modes normalize to mean 1.
    if mode == "time_decay":
        return weights.astype(float)
    mean = float(np.mean(weights))
    if mean > 0:
        weights = weights / mean
    return weights.astype(float)


def _fit_model(
    train: pd.DataFrame,
    columns: list[str],
    categorical: list[str],
    params: dict[str, Any],
    seed: int,
    target_name: str = TARGET,
    config: dict[str, Any] | None = None,
    sample_weight: np.ndarray | None = None,
) -> Any:
    """Обучает нативный LightGBM Booster на готовой матрице признаков."""
    import lightgbm as lgb

    matrix = make_feature_matrix(train, columns, categorical)
    native, rounds = _native_params(params, seed, config)
    label = _validate_target(
        pd.to_numeric(train[target_name], errors="coerce").to_numpy(),
        target_name,
        str(native.get("objective", "")),
    )
    weight = _time_decay_weights(train, config) if sample_weight is None else sample_weight
    dataset = lgb.Dataset(
        matrix,
        label=label,
        weight=weight,
        categorical_feature=[name for name in categorical if name in matrix],
        free_raw_data=False,
    )
    return lgb.train(native, dataset, num_boost_round=rounds)


def _hurdle_scale_pos_weight(y: np.ndarray, cfg: dict[str, Any]) -> float | None:
    mode = cfg.get("scale_pos_weight", "auto")
    if mode is None or mode == "none":
        return None
    if mode == "auto":
        pos = float((y > 0).sum()); neg = float((y <= 0).sum())
        return (neg / pos) if pos > 0 else None
    val = float(mode)
    return val if val > 0 else None


def _platt_calibrate(prob: np.ndarray, y01: np.ndarray) -> tuple[float, float] | None:
    """Fit simple Platt scaling (sigmoid) on validation; returns (a,b) for p'=sigmoid(a*logit(p)+b)."""
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y01, dtype=float)
    if len(y) < 20 or y.min() == y.max():
        return None
    logit = np.log(p / (1 - p))
    # 2-param logistic regression by Newton steps
    a, b = 1.0, 0.0
    for _ in range(50):
        z = a * logit + b
        z = np.clip(z, -30, 30)
        pred = 1.0 / (1.0 + np.exp(-z))
        w = pred * (1 - pred)
        w = np.clip(w, 1e-6, None)
        err = y - pred
        # gradient
        ga = float(np.sum(err * logit))
        gb = float(np.sum(err))
        # Hessian diagonal-ish (stable)
        haa = float(-np.sum(w * logit * logit) - 1e-3)
        hbb = float(-np.sum(w) - 1e-3)
        hab = float(-np.sum(w * logit))
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (gb * hab - ga * hbb) / det
        db = (ga * hab - gb * haa) / det
        a_new, b_new = a + da, b + db
        if abs(a_new - a) + abs(b_new - b) < 1e-6:
            a, b = a_new, b_new
            break
        a, b = a_new, b_new
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    return a, b


def _apply_platt(prob: np.ndarray, params: tuple[float, float] | None) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    if params is None:
        return p
    a, b = params
    logit = np.log(p / (1 - p))
    z = np.clip(a * logit + b, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def _tune_hurdle_tau(prob: np.ndarray, y_true: np.ndarray, y_reg: np.ndarray, grid: list[float], default_tau: float) -> dict[str, Any]:
    """Select tau minimizing WAPE on validation (point-in-time val split)."""
    y = np.asarray(y_true, dtype=float)
    reg = np.asarray(y_reg, dtype=float)
    p = np.asarray(prob, dtype=float)
    den = float(np.abs(y).sum())
    best = {"tau": float(default_tau), "wape": float("inf"), "source": "default"}
    if den <= 0:
        return best
    for tau in grid:
        pred = np.where(p >= float(tau), reg, 0.0)
        val = float(np.abs(pred - y).sum() / den)
        if val < best["wape"]:
            best = {"tau": float(tau), "wape": val, "source": "val_tune"}
    # guard: if no improvement over 0.35-like default, keep default
    pred_def = np.where(p >= float(default_tau), reg, 0.0)
    def_w = float(np.abs(pred_def - y).sum() / den)
    best["default_wape"] = def_w
    return best


def _fit_hurdle_model(
    train: pd.DataFrame,
    columns: list[str],
    categorical: list[str],
    params: dict[str, Any],
    seed: int,
    target_name: str,
    config: dict[str, Any] | None = None,
) -> Any | None:
    """Обучает binary LightGBM для вероятности ненулевого спроса (hurdle)."""
    import lightgbm as lgb

    y = pd.to_numeric(train[target_name], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    label = (y > 0).astype(int)
    positive = int(label.sum())
    negative = int(len(label) - positive)
    if positive < 10 or negative < 10:
        return None
    matrix = make_feature_matrix(train, columns, categorical)
    native, rounds = _native_params(params, seed, config)
    native = dict(native)
    native.update({"objective": "binary", "metric": "binary_logloss"})
    native.pop("alpha", None)
    native.pop("tweedie_variance_power", None)
    cfg = _hurdle_config(config)
    spw = _hurdle_scale_pos_weight(y, cfg)
    if spw is not None:
        native["scale_pos_weight"] = float(spw)
    weight = _time_decay_weights(train, config)
    dataset = lgb.Dataset(
        matrix,
        label=label,
        weight=weight,
        categorical_feature=[name for name in categorical if name in matrix],
        free_raw_data=False,
    )
    return lgb.train(native, dataset, num_boost_round=min(int(rounds), 300))


def _predict_model(
    model: Any,
    frame: pd.DataFrame,
    columns: list[str],
    categorical: list[str],
    *,
    clip_negative: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Предсказывает и при необходимости обрезает отрицательные значения."""
    matrix = make_feature_matrix(frame, columns, categorical)
    raw = np.asarray(model.predict(matrix), dtype=float)
    clipped = np.clip(raw, 0.0, None) if clip_negative else raw
    loss = float(np.sum(np.maximum(-raw, 0.0))) if clip_negative else 0.0
    return clipped, {
        "clipped_rows": int(np.sum(raw < 0)) if clip_negative else 0,
        "clipping_loss_sum": loss,
        "clipping_loss_share": float(loss / max(float(np.sum(np.abs(raw))), 1e-9)) if clip_negative else 0.0,
    }


def _sum_metric(values: np.ndarray) -> float:
    return float(np.nansum(np.asarray(values, dtype=float)))


def _policy_metrics(actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray) -> dict[str, float]:
    return {
        "wape": wape(actual, predicted),
        "mae": mae(actual, predicted),
        "denominator_abs_sum": _sum_metric(np.abs(actual)),
        "actual_sum": _sum_metric(actual),
        "predicted_sum": _sum_metric(predicted),
        "baseline_sum": _sum_metric(baseline),
    }


def _tune(
    train: pd.DataFrame,
    config: dict[str, Any],
    columns: list[str],
    categorical: list[str],
    seed: int,
    *,
    progress: ProgressCallback | None = None,
    start: float = 0.0,
    span: float = 0.0,
    label: str = "",
    target_name: str = TARGET,
    simulation: Any | None = None,
    evaluation_pool: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], float, float, list[dict[str, Any]]]:
    """Подбирает параметры только по внутренним фолдам train-окна."""
    candidates = _candidate_params(config, seed)
    inner = inner_tuning_folds(train, config)
    scores: list[float] = []
    intervals: list[tuple[float, float]] = []
    best_params = candidates[0]
    best_score = math.inf
    total_steps = max(1, len(candidates) * len(inner))
    step = 0
    for candidate_index, candidate in enumerate(candidates, 1):
        values: list[float] = []
        for fold_index, fold in enumerate(inner, 1):
            inner_train, inner_test = select_fold(train, fold)
            if evaluation_pool is not None:
                _, inner_test = select_fold(evaluation_pool, fold)
            if not inner_train.empty and not inner_test.empty:
                model = _fit_model(
                    inner_train,
                    columns,
                    categorical,
                    candidate,
                    seed,
                    target_name=target_name,
                    config=config,
                )
                if simulation is not None:
                    predicted, _ = simulation(model, inner_train, inner_test, target_name)
                else:
                    predicted, _ = _predict_model(
                        model, inner_test, columns, categorical,
                        clip_negative=return_policy(config) != "net",
                    )
                actual = (
                    pd.to_numeric(inner_test[target_name], errors="coerce")
                    .fillna(0)
                    .to_numpy()
                )
                value = wape(actual, predicted)
                if not math.isnan(value):
                    values.append(value)
                residuals = actual - predicted
                if len(residuals) >= 5:
                    low, high = np.nanquantile(residuals, [0.1, 0.9])
                    intervals.append((float(low), float(high)))
            step += 1
            report_progress(
                progress,
                start + span * step / total_steps,
                f"{label}: кандидат {candidate_index}/{len(candidates)}, "
                f"фолд {fold_index}/{len(inner)}",
            )
        score = float(np.mean(values)) if values else math.inf
        scores.append(score)
        if score < best_score:
            best_score = score
            best_params = candidate
    if intervals:
        lower = float(np.nanmean([item[0] for item in intervals]))
        upper = float(np.nanmean([item[1] for item in intervals]))
    else:
        lower, upper = -1.0, 1.0
    details = [
        {"candidate": index + 1, "params": candidate, "inner_wape": score}
        for index, (candidate, score) in enumerate(zip(candidates, scores))
    ]
    return best_params, lower, upper, details


def _ets_total(
    train: pd.DataFrame,
    test: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate ETS diagnostic, aligned to dates including the embargo gap."""
    from ml.features import panel_step_days
    from src.ets import _fit_ets

    target = "y_nonpromo" if promo_scenario(config) == "none" else TARGET
    status = {"grain": "portfolio_period", "target": target}
    if train.empty or test.empty:
        return {**status, "status": "UNAVAILABLE", "reason": "empty input"}
    step = pd.Timedelta(days=panel_step_days(config))
    total = train.groupby(DATE)[target].sum().sort_index()
    total.index = pd.DatetimeIndex(total.index)
    total = total.asfreq(step)
    actual = test.groupby(DATE)[target].sum().sort_index()
    actual.index = pd.DatetimeIndex(actual.index)
    dates = pd.date_range(total.index[-1] + step, actual.index[-1], freq=step)
    if len(total) < 14 or total.isna().any() or not actual.index.isin(dates).all():
        return {**status, "status": "UNAVAILABLE", "reason": "short, gapped or misaligned history"}
    seasonal = step.days == 7 and len(total) >= 104
    try:
        forecast = np.asarray(_fit_ets(total.to_numpy(float), len(dates), seasonal), dtype=float)
        if len(forecast) != len(dates) or not np.isfinite(forecast).all():
            raise ValueError("invalid ETS forecast")
        values = pd.Series(forecast, index=dates).loc[actual.index].to_numpy()
        target_values = actual.to_numpy(float)
        return {**status, "status": "OK", "seasonal_periods": 52 if seasonal else None,
                "available_through": str(total.index[-1].date()),
                "forecast_dates": [str(date.date()) for date in actual.index],
                "actual": target_values.tolist(), "forecast": values.tolist(),
                "wape": wape(target_values, values), "mae": mae(target_values, values)}
    except (ImportError, ValueError, TypeError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {**status, "status": "UNAVAILABLE", "reason": f"{type(exc).__name__}: {exc}"}


def _reconcile_predictions(
    predicted: np.ndarray,
    train_part: pd.DataFrame,
    test_part: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[np.ndarray, bool]:
    """Сверяет дневной итог fold-прогноза с non-promo reference."""
    from ml.predict import _apply_sum_control, _reference_totals

    control = config.get("forecast", {}).get("sum_control", {})
    if not bool(control.get("enabled", False)) or is_hierarchical(config):
        return predicted, False
    mode = str(control.get("mode", "cap")).strip().lower()
    max_ratio = float(control.get("max_ratio", 2.5))
    future_dates = pd.DatetimeIndex(sorted(pd.to_datetime(test_part[DATE]).unique()))
    reference, _, _ = _reference_totals(train_part, future_dates, config)
    frame = pd.DataFrame(
        {
            DATE: pd.to_datetime(test_part[DATE]).to_numpy(),
            "_primary": predicted,
            "_nonpromo": predicted,
            "_lower": predicted,
            "_upper": predicted,
        }
    )
    parts = []
    for date, group in frame.groupby(DATE, sort=False):
        value = reference.get(date)
        parts.append(
            _apply_sum_control(
                group,
                float(value) if value is not None and pd.notna(value) else None,
                max_ratio,
                mode=mode,
            )
        )
    controlled = pd.concat(parts).sort_index()
    return controlled["_primary"].to_numpy(), bool(controlled["_control_applied"].any())


def _stratified_sample(
    frame: pd.DataFrame,
    config: dict[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Делает стратифицированную выборку при превышении лимита памяти."""
    data_config = config.get("data", {})
    model_config = config.get("model", {})
    max_rows = int(data_config.get("max_rows_in_memory", 2_000_000))
    fraction = float(model_config.get("sampling", {}).get("fraction", 1.0))
    if len(frame) > max_rows:
        fraction = min(fraction, max_rows / max(len(frame), 1))
    if fraction >= 1.0:
        return frame, {"fraction": 1.0, "illustrative": False, "rows": int(len(frame))}
    by = str(model_config.get("sampling", {}).get("stratify_by", "Категория"))
    if by not in frame:
        by = next((name for name in ("Категория", "Группа") if name in frame), None)
    rng = np.random.default_rng(seed)
    parts = []
    groups = frame.groupby(by, sort=False, dropna=False) if by else [(None, frame)]
    for _, part in groups:
        take = max(1, int(round(len(part) * fraction)))
        parts.append(part.sample(n=min(take, len(part)), random_state=int(rng.integers(0, 1_000_000))))
    sampled = pd.concat(parts, ignore_index=True)
    return sampled, {
        "fraction": fraction,
        "illustrative": True,
        "rows": int(len(frame)),
        "sampled_rows": int(len(sampled)),
        "stratify_by": by,
    }


def _segment_dimensions(config: dict[str, Any]) -> list[str]:
    """Возвращает измерения, нужные для сегментных срезов."""
    result = []
    for name in config.get("segments", []):
        if name != "zero_share" and name not in result:
            result.append(name)
    return result


def _load_experiments(relative: str) -> dict[str, Any]:
    """Читает журнал экспериментов или создаёт пустую структуру."""
    try:
        payload = read_json(relative)
    except ValueError:
        return {"runs": {}}
    if not isinstance(payload, dict) or "runs" not in payload:
        return {"runs": {}}
    return payload


def train_run(
    config_path: str,
    seed: int,
    input_path: str | None = None,
    metric: str | None = None,
    as_of: str | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Обучает LightGBM, сохраняет модель и fold-прогнозы.

    Args:
        config_path: путь к ML-конфигурации.
        seed: зерно воспроизводимости.
        input_path: необязательный источник факта.
        metric: необязательная метрика обучения.
        as_of: необязательная дата среза.
        progress: необязательный получатель процента выполнения.

    Returns:
        Сводка для CLI с run_id, фолдами и метриками.

    Raises:
        ValueError: данных или истории недостаточно для rolling-origin.
    """
    report_progress(progress, 0, "ML-обучение: подготовка")
    warnings: list[str] = []
    horizons = load_config()
    config = load_yaml_config(
        config_path,
        required=("data", "target", "validation", "model", "features", "paths"),
    )
    fixed_origin_sim = validate_recovery_config(config)
    from src.sufficiency import run_sufficiency, apply_sufficiency_to_model_config
    suff_source = input_path or str(config.get("data", {}).get("input") or config["paths"].get("input"))
    requested_origin = as_of or config.get("data", {}).get("as_of")
    suff = run_sufficiency(suff_source, config_path, as_of=requested_origin) if fixed_origin_sim else run_sufficiency(suff_source, config_path)
    verdict = suff.get('verdict', {})
    config = apply_sufficiency_to_model_config(config, verdict)
    mode = verdict.get('selected_mode')
    warnings.append(f"Sufficiency: режим выбран автоматически: {mode} (days={verdict.get('calendar_days')})")
    warnings.extend(list(suff.get('warnings', [])))
    if verdict.get('override', {}).get('applied'):
        warnings.append(f"Sufficiency: применён override из registry.decisions ({verdict.get('override',{}).get('mode')})")
    if not verdict.get('regime', {}).get('ml_allowed', True):
        raise ValueError(
            '[НЕДОСТАТОЧНО ДАННЫХ] ML заблокирован режимом sufficiency=ets_only '
            f"(calendar_days={verdict.get('calendar_days')}); используйте ETS/базовый режим"
        )
    if as_of is not None and str(as_of).strip():
        config["data"]["as_of"] = str(as_of).strip()
    chosen_metric = metric or str(config["data"].get("metric", "units"))
    if fixed_origin_sim and chosen_metric != "units":
        raise ValueError("Recovery: reference проверяется только на валовой отгрузке в штуках")
    target_column = resolve_metric_column(chosen_metric, config)
    source = input_path or str(config["data"].get("input", config["paths"]["input"]))
    from ml.features import read_ml_fact

    report_progress(progress, 5, "ML-обучение: чтение факта")
    requested_as_of = config["data"].get("as_of")
    from src.ingest import prepare_fact

    prepared = prepare_fact(source, requested_as_of or "auto")
    source = str(prepared.get("cleaned_fact") or source)
    frame = read_ml_fact(source, horizons, config, chosen_metric)
    as_of = parse_as_of(requested_as_of) if requested_as_of and str(requested_as_of).strip() else (
        parse_as_of(prepared["as_of"]) if prepared.get("as_of") else frame[DATE].max().normalize()
    )
    max_date = frame[DATE].max().normalize()
    if prepared.get("rows_excluded") is not None:
        exclusions = prepared.get("exclusions", {})
        warnings.append(
            "Перед обучением выполнен ingest: "
            f"kept={prepared.get('rows_kept')}, excluded={prepared.get('rows_excluded')}, "
            f"returns={exclusions.get('returns_rows', 0)}, duplicates={exclusions.get('дубль', 0)}"
        )
    if as_of > max_date:
        raise ValueError(
            f"Дата среза {as_of.date()} позже последней даты данных {max_date.date()}"
        )
    hierarchical = is_hierarchical(config)
    if fixed_origin_sim and as_of.dayofweek != 1:
        raise ValueError("Recovery: дата обучения должна быть вторником (W-TUE); выберите последнюю полную неделю")
    if hierarchical:
        frame = aggregate_weekly_frame(frame, horizons, config, chosen_metric, as_of)
        warnings.append(
            "Иерархический режим: недельная панель client×SKU, развёртка по дням и адресам"
        )
    frame, entity_sampling = limit_entities(frame, config, seed)
    report_progress(progress, 13, "ML-обучение: подготовка point-in-time признаков")
    panel = prepare_panel(frame, horizons, config, chosen_metric, as_of, allow_empty_tail=fixed_origin_sim)
    scenario = promo_scenario(config)
    policy = return_policy(config)
    target_name = primary_target_name(config)
    if target_name not in panel:
        raise ValueError(f"В панели отсутствует целевая переменная для policy={policy}: {target_name}")
    panel["_target_actual"] = panel[target_name].copy()
    panel[TARGET] = pd.to_numeric(panel[target_name], errors="coerce").fillna(0.0)
    if scenario == "none" and not (
        hierarchical and not smooth_nonpromo_demand(config)
    ):
        panel[TARGET] = add_nonpromo_demand(panel, config)
    training_full, registry = build_features(panel, horizons, config, chosen_metric)
    cutoff = as_of - pd.Timedelta(days=int(config["target"].get("censoring_days", 7)))
    lags = list(config.get("features", {}).get("lags", [7]))
    minimal_lag = max(int(lag) for lag in lags) if lags else 1
    ready_column = f"lag_{minimal_lag}"
    evaluation_pool = training_full[training_full[DATE] <= cutoff].copy()
    training = evaluation_pool.copy()
    if ready_column in training:
        training = training[training[ready_column].notna()].copy()
    if scenario == "none":
        training = training[training["is_promo"].fillna(0).eq(0)].copy()
        training = training[training["y_nonpromo"].notna()].reset_index(drop=True)
    else:
        training = training[training[TARGET].notna()].reset_index(drop=True)
    if policy == "net" and str(config.get("model", {}).get("objective", config.get("model", {}).get("params", {}).get("objective", "regression_l1"))).lower() == "tweedie":
        raise ValueError("Tweedie запрещён при target.return_policy=net (возможен y < 0)")
    columns = feature_columns(training, registry)
    categorical = categorical_columns(registry)
    if training.empty:
        raise ValueError("[НЕДОСТАТОЧНО ДАННЫХ] после лагов не осталось обучающих строк")
    report_progress(progress, 20, "ML-обучение: выборка и rolling-origin")
    training, row_sampling = _stratified_sample(training, config, seed)
    sampling = row_sampling if row_sampling.get("illustrative") else entity_sampling
    if sampling.get("illustrative"):
        if entity_sampling.get("illustrative"):
            warnings.append(
                "Панель ограничена стратифицированной выборкой "
                f"{entity_sampling['fraction']:.3f} [ИЛЛЮСТРАТИВНО] по "
                f"{entity_sampling['stratify_by']}"
            )
        else:
            warnings.append(
                f"Стратифицированная выборка {sampling['fraction']:.3f} "
                f"[ИЛЛЮСТРАТИВНО] по {sampling['stratify_by']}"
            )
    keys = list(ENTITY_KEYS)
    date_column = DATE
    train_start_cfg = config.get("data", {}).get("train_start")
    if train_start_cfg:
        train_start = pd.Timestamp(str(train_start_cfg)).normalize()
        before = len(training)
        training = training[pd.to_datetime(training[date_column], errors="coerce") >= train_start].copy()
        warnings.append(
            f"Окно обучения ограничено снизу: train_start={train_start.date()} "
            f"(строк {before} -> {len(training)})"
        )
    max_train_weeks = config.get("data", {}).get("max_train_weeks")
    if max_train_weeks is not None and str(max_train_weeks).strip() != "":
        max_train_weeks_int = int(max_train_weeks)
        if max_train_weeks_int < 1:
            raise ValueError("data.max_train_weeks должен быть >= 1")
        max_date = pd.to_datetime(training[date_column], errors="coerce").max()
        if pd.notna(max_date):
            min_date = max_date - pd.Timedelta(days=max_train_weeks_int * 7 - 1)
            before = len(training)
            training = training[pd.to_datetime(training[date_column], errors="coerce") >= min_date].copy()
            warnings.append(
                f"Окно обучения ограничено по длине: max_train_weeks={max_train_weeks_int} "
                f"(с {min_date.date()}, строк {before} -> {len(training)})"
            )
    if training.empty:
        raise ValueError("[НЕДОСТАТОЧНО ДАННЫХ] после ограничения окна обучения не осталось строк")
    hash_target = "_target_actual" if "_target_actual" in training else TARGET
    hash_columns = list(dict.fromkeys([*keys, date_column, hash_target, *columns])) if fixed_origin_sim else [*keys, date_column, hash_target]
    data_hash = _hash_frame(training[hash_columns].sort_values([*keys, date_column]))
    if fixed_origin_sim:
        source_hash = _hash_frame(panel.loc[panel[DATE] <= cutoff, [*keys, DATE, "y_nonpromo"]].sort_values([*keys, DATE]))
        data_hash = hashlib.sha256(f"{data_hash}|{source_hash}".encode()).hexdigest()[:16]
    config_hash = _hash_config(config)
    library_version = _library_version()
    run_id = hashlib.sha256(
        f"{data_hash}|{config_hash}|{seed}|{library_version}|{chosen_metric}|recovery-v2".encode()
    ).hexdigest()[:12]
    if resolve_writable(f"{config['paths']['models']}/{run_id}").exists():
        raise ValueError(f"Recovery: запуск {run_id} уже существует; исторические артефакты не перезаписываются")
    mode = promo_mode(config)
    folds = rolling_origin_folds(training, config, date_column)
    fold_predictions: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []
    ets_metrics: list[dict[str, Any]] = []
    train_seconds: list[float] = []
    tuning_details: list[dict[str, Any]] = []
    best_params = _candidate_params(config, seed)[0]
    dimensions = _segment_dimensions(config)
    residual_low, residual_high = -1.0, 1.0
    fold_count = max(1, len(folds))
    fold_span = 52.0 / fold_count
    clip_negative = policy != "net"
    if policy == "net":
        warnings.append("return_policy=net: прогноз может быть отрицательным; clipping отключён")
    weight_cfg = _sample_weight_config(config)
    if weight_cfg["enabled"]:
        warnings.append(
            "Включены веса свежести наблюдений: "
            f"mode={weight_cfg['mode']}, half_life_weeks={weight_cfg['half_life_weeks']}, "
            f"min_weight={weight_cfg['min_weight']}"
        )
    hurdle_cfg = _hurdle_config(config)
    hurdle_target = "y_gross" if policy == "separate" else ("y_nonpromo" if scenario == "none" or mode == "separate_models" else TARGET)
    if fixed_origin_sim:
        if sampling.get("illustrative"):
            raise ValueError("[HOLD Recovery] выборка сущностей/строк на всей панели может менять состав фолда")
        warnings.append("Recovery: fixed-origin CV использует тот же рекурсивный шаг, что и прогноз.")
    else:
        warnings.append("LEGACY: метрики one-step диагностические; не использовать для выбора модели.")

    def _predict_rows(model_obj, rows: pd.DataFrame) -> tuple[np.ndarray, dict[str, float]]:
        return _predict_model(model_obj, rows, columns, categorical, clip_negative=clip_negative)

    def _simulate_fold(model_obj, train_df: pd.DataFrame, test_df: pd.DataFrame, target_name_local: str) -> tuple[np.ndarray, dict[str, float]]:
        """Only available history enters the shared serving kernel."""
        from ml.predict import _simulate_fixed_fold

        values, cold_start = _simulate_fixed_fold(
            panel, test_df, train_df[date_column].max(), horizons, config,
            chosen_metric, columns, categorical, category_levels(train_df, categorical), model_obj,
        )
        return values, {"cold_start_rows": cold_start, "clipped_rows": None,
                        "clipping_loss_sum": None, "clipping_loss_share": None}

    direct_horizon = bool(config.get("model", {}).get("direct_horizon", {}).get("enabled", False))
    per_horizon = bool(config.get("model", {}).get("per_horizon_models", {}).get("enabled", False))
    if direct_horizon:
        warnings.append("M01 direct_horizon: добавлен признак horizon_week (экспериментально).")
    if per_horizon:
        warnings.append("M02 per_horizon_models: отдельная модель на каждый горизонт H1..H6 (экспериментально).")
    if (direct_horizon or per_horizon) and "horizon_week" not in columns:
        columns = [*columns, "horizon_week"]
    if direct_horizon or per_horizon:
        training = training.copy()
        training["horizon_week"] = 0.0
        training_full = training_full.copy()
        training_full["horizon_week"] = 0.0

    for fold_index, fold in enumerate(folds, 1):
        fold_start = time.perf_counter()
        percent_start = 22.0 + (fold_index - 1) * fold_span
        tune_span = fold_span * 0.72
        train_part, test_part = select_fold(training, fold, date_column)
        if fixed_origin_sim:
            _, test_part = select_fold(evaluation_pool, fold, date_column)
        if direct_horizon or per_horizon:
            cut = pd.Timestamp(fold.get("train_end", fold.get("cutoff")))
            train_part = train_part.copy()
            test_part = test_part.copy()
            train_part["horizon_week"] = 0.0
            test_part["horizon_week"] = (((pd.to_datetime(test_part[date_column], errors="coerce") - cut).dt.days // 7).clip(0, 6).fillna(0) + 1).clip(1, 6)
            train_part["horizon_week"] = pd.to_numeric(train_part["horizon_week"], errors="coerce").fillna(0.0).astype(float)
            test_part["horizon_week"] = pd.to_numeric(test_part["horizon_week"], errors="coerce").fillna(1.0).astype(float)
        params, residual_low, residual_high, details = _tune(
            train_part,
            config,
            columns,
            categorical,
            seed,
            progress=progress,
            start=percent_start,
            span=tune_span,
            label=f"fold {fold_index}/{fold_count}",
            target_name="y_nonpromo" if scenario == "none" else TARGET,
            simulation=_simulate_fold if fixed_origin_sim else None,
            evaluation_pool=evaluation_pool if fixed_origin_sim else None,
        )
        report_progress(
            progress,
            percent_start + tune_span,
            f"ML-обучение: fold {fold_index}/{fold_count}, обучение",
        )
        best_params = params
        tuning_details.append({"fold": fold["fold"], "candidates": details})
        pred_gross = pred_return = None
        raw_pred_nonpromo = None
        clip_stats: dict[str, float] = {"clipped_rows": 0, "clipping_loss_sum": 0.0, "clipping_loss_share": 0.0}
        if policy == "separate":
            model_gross = _fit_model(train_part, columns, categorical, params, seed, target_name="y_gross", config=config)
            model_return = _fit_model(train_part, columns, categorical, params, seed, target_name="y_return", config=config)
            pred_gross, _ = _predict_model(model_gross, test_part, columns, categorical, clip_negative=True)
            pred_return, _ = _predict_model(model_return, test_part, columns, categorical, clip_negative=True)
            raw_predicted = pred_gross - pred_return
            predicted = np.clip(raw_predicted, 0.0, None)
            pred_nonpromo = pred_promo = None
        elif mode == "separate_models":
            if per_horizon and scenario == "none":
                pred_nonpromo = np.zeros(len(test_part), dtype=float)
                clip_stats = {"clipped_rows": 0, "clipping_loss_sum": 0.0, "clipping_loss_share": 0.0}
                # M02: отдельная модель на каждый горизонт
                for h in sorted(pd.to_numeric(test_part.get("horizon_week", pd.Series([1]*len(test_part))), errors="coerce").fillna(1).astype(int).unique()):
                    tr_h = train_part.copy()
                    te_h_mask = pd.to_numeric(test_part.get("horizon_week", 1), errors="coerce").fillna(1).astype(int) == int(h)
                    te_h = test_part.loc[te_h_mask].copy()
                    if te_h.empty:
                        continue
                    # обучение на всех train строках (простая M02-аппроксимация)
                    tr_h["horizon_week"] = int(h)
                    m_h = _fit_model(tr_h, columns, categorical, params, seed, target_name="y_nonpromo", config=config)
                    if fixed_origin_sim:
                        p_h, cs_h = _simulate_fold(m_h, tr_h, te_h, "y_nonpromo")
                    else:
                        p_h, cs_h = _predict_model(m_h, te_h, columns, categorical, clip_negative=clip_negative)
                    pred_nonpromo[np.where(te_h_mask.to_numpy())[0]] = np.asarray(p_h, dtype=float)
                    clip_stats = cs_h
                raw_pred_nonpromo = np.asarray(pred_nonpromo, dtype=float)
                pred_promo = None
                predicted = pred_nonpromo.copy()
                raw_predicted = raw_pred_nonpromo.copy()
            else:
                model_nonpromo = _fit_model(train_part, columns, categorical, params, seed, target_name="y_nonpromo", config=config)
                if fixed_origin_sim and scenario == "none":
                    pred_nonpromo, clip_stats = _simulate_fold(model_nonpromo, train_part, test_part, "y_nonpromo")
                else:
                    pred_nonpromo, clip_stats = _predict_model(model_nonpromo, test_part, columns, categorical, clip_negative=clip_negative)
                raw_pred_nonpromo = np.asarray(pred_nonpromo, dtype=float)
                if scenario == "none":
                    pred_promo = None
                    predicted = pred_nonpromo.copy()
                    raw_predicted = raw_pred_nonpromo.copy()
                else:
                    model_promo = _fit_model(train_part, columns, categorical, params, seed, target_name="y_promo", config=config)
                    pred_promo, _ = _predict_model(model_promo, test_part, columns, categorical, clip_negative=True)
                    predicted = np.asarray(pred_nonpromo, dtype=float) + np.asarray(pred_promo, dtype=float)
                    raw_predicted = np.asarray(predicted, dtype=float)
            if clip_negative:
                predicted = np.clip(predicted, 0.0, None)
                pred_nonpromo = np.clip(np.asarray(pred_nonpromo, dtype=float), 0.0, None)
        else:
            model = _fit_model(train_part, columns, categorical, params, seed, target_name=TARGET, config=config)
            if fixed_origin_sim and not _routing_config(config).get("enabled", False):
                predicted, clip_stats = _simulate_fold(model, train_part, test_part, TARGET)
            else:
                predicted, clip_stats = _predict_model(model, test_part, columns, categorical, clip_negative=clip_negative)
            pred_nonpromo = None
            pred_promo = None
            raw_predicted = np.asarray(predicted, dtype=float)
        # Two/three-model routing by train-only zero_share (best WAPE mode).
        routing_cfg = _routing_config(config)
        routing_info = None
        if routing_cfg.get("enabled", False) and policy != "separate":
            z_target = "y_nonpromo" if ("y_nonpromo" in train_part.columns) else target_name
            tr_z = pd.to_numeric(train_part[z_target], errors="coerce").fillna(0.0)
            zs = train_part.assign(_z=tr_z).groupby([*keys])["_z"].apply(lambda s: float((s==0).mean())).rename("_zs_train")
            tr_r = train_part.merge(zs, on=keys, how="left")
            te_r = test_part.merge(zs, on=keys, how="left")
            te_r["_zs_train"] = te_r["_zs_train"].fillna(1.0)
            tr_r["_zs_train"] = tr_r["_zs_train"].fillna(1.0)
            def _seg(v):
                if routing_cfg.get("mode") == "zero_share_2bucket":
                    return "dense" if float(v) <= 0.3 else "tail"
                # default 3bucket
                if float(v) == 0.0: return "zero"
                if float(v) <= 0.3: return "mid"
                return "tail"
            tr_r["_route_seg"] = tr_r["_zs_train"].map(_seg)
            te_r["_route_seg"] = te_r["_zs_train"].map(_seg)
            pred_routed = np.asarray(predicted, dtype=float).copy()
            seg_stats = []
            for seg in sorted(te_r["_route_seg"].dropna().unique()):
                te_mask = te_r["_route_seg"] == seg
                tr_s = tr_r[tr_r["_route_seg"] == seg]
                te_s = test_part.loc[te_mask.values] if te_mask.index.equals(test_part.index) else test_part.iloc[np.where(te_mask.values)[0]]
                # align by position
                idx = np.where(te_mask.to_numpy())[0]
                if len(idx) == 0:
                    continue
                if len(tr_s) < int(routing_cfg.get("min_segment_rows", 500)) or pd.to_numeric(tr_s.get(target_name, tr_s.get(TARGET, 0)), errors="coerce").fillna(0).abs().sum() == 0:
                    seg_stats.append({"segment": seg, "rows": int(len(idx)), "used": "global_fallback"})
                    continue
                if policy == "separate":
                    pass
                elif mode == "separate_models":
                    m_nonpromo = _fit_model(tr_s, columns, categorical, params, seed, target_name="y_nonpromo", config=config)
                    if fixed_origin_sim and scenario == "none":
                        p_nonpromo, _ = _simulate_fold(m_nonpromo, tr_s, test_part.iloc[idx].copy(), "y_nonpromo")
                    else:
                        p_nonpromo, _ = _predict_model(m_nonpromo, test_part.iloc[idx], columns, categorical, clip_negative=clip_negative)
                    if scenario == "none":
                        p_seg = np.asarray(p_nonpromo, dtype=float)
                    else:
                        m_promo = _fit_model(tr_s, columns, categorical, params, seed, target_name="y_promo", config=config)
                        p_promo, _ = _predict_model(m_promo, test_part.iloc[idx], columns, categorical, clip_negative=True)
                        p_seg = np.asarray(p_nonpromo, dtype=float) + np.asarray(p_promo, dtype=float)
                    if clip_negative:
                        p_seg = np.clip(p_seg, 0.0, None)
                    pred_routed[idx] = p_seg
                    if pred_nonpromo is not None:
                        pn = np.asarray(pred_nonpromo, dtype=float).copy()
                        pn[idx] = np.clip(np.asarray(p_nonpromo, dtype=float), 0.0, None)
                        pred_nonpromo = pn
                else:
                    m_seg = _fit_model(tr_s, columns, categorical, params, seed, target_name=TARGET, config=config)
                    p_seg, _ = _predict_model(m_seg, test_part.iloc[idx], columns, categorical, clip_negative=clip_negative)
                    pred_routed[idx] = np.asarray(p_seg, dtype=float)
                seg_stats.append({"segment": seg, "rows": int(len(idx)), "train_rows": int(len(tr_s)), "used": "segment_model"})
            predicted = pred_routed
            raw_predicted = np.asarray(predicted, dtype=float)
            routing_info = {"enabled": True, "mode": routing_cfg.get("mode"), "segments": seg_stats}
        reconciled = False
        if scenario == "none" and policy != "separate":
            predicted, reconciled = _reconcile_predictions(
                predicted, train_part, test_part, config
            )
            pred_nonpromo = predicted
            if reconciled:
                pred_promo = None
        # Hurdle CV: point-in-time probability gate (train-only), optional tau tuning/calibration.
        fold_hurdle_info = None
        actual_column = "y_nonpromo" if scenario == "none" else TARGET
        if hurdle_cfg.get("enabled", False) and hurdle_cfg.get("apply_in_cv", False) and policy != "separate":
            h_target = hurdle_target
            train_dates = pd.to_datetime(train_part[date_column], errors="coerce")
            uniq_dates = sorted(train_dates.dropna().unique())
            val_part = train_part.iloc[0:0].copy()
            fit_part = train_part
            if len(uniq_dates) >= 12:
                val_cut = uniq_dates[-max(2, len(uniq_dates)//5)]
                val_part = train_part[train_dates >= val_cut].copy()
                fit_part = train_part[train_dates < val_cut].copy()
                if fit_part.empty or val_part.empty:
                    fit_part, val_part = train_part, train_part.iloc[0:0].copy()
            h_model_val = _fit_hurdle_model(fit_part, columns, categorical, params, seed, target_name=h_target, config=config)
            chosen_tau = float(hurdle_cfg.get("tau", 0.35))
            platt_params = None
            if h_model_val is not None and not val_part.empty:
                val_prob = np.clip(np.asarray(h_model_val.predict(make_feature_matrix(val_part, columns, categorical)), dtype=float), 0.0, 1.0)
                val_y = pd.to_numeric(val_part.get(actual_column, TARGET), errors="coerce").fillna(0.0).to_numpy(dtype=float)
                val_y01 = (pd.to_numeric(val_part.get(h_target, val_y), errors="coerce").fillna(0.0).to_numpy(dtype=float) > 0).astype(float)
                if hurdle_cfg.get("calibrate", False):
                    platt_params = _platt_calibrate(val_prob, val_y01)
                    val_prob = _apply_platt(val_prob, platt_params)
                if hurdle_cfg.get("tune_tau", False):
                    fit_model_tmp = _fit_model(fit_part, columns, categorical, params, seed, target_name=("y_nonpromo" if scenario=="none" else TARGET), config=config)
                    val_reg, _ = _predict_model(fit_model_tmp, val_part, columns, categorical, clip_negative=clip_negative)
                    tune = _tune_hurdle_tau(val_prob, val_y, np.asarray(val_reg, dtype=float), list(hurdle_cfg.get("tau_grid", [chosen_tau])), chosen_tau)
                    chosen_tau = float(tune.get("tau", chosen_tau))
                    fold_hurdle_info = {"tau": chosen_tau, "tau_tuned": True, "tune": tune, "calibrated": platt_params is not None}
            h_model = _fit_hurdle_model(train_part, columns, categorical, params, seed, target_name=h_target, config=config)
            if h_model is not None:
                test_prob = np.clip(np.asarray(h_model.predict(make_feature_matrix(test_part, columns, categorical)), dtype=float), 0.0, 1.0)
                if platt_params is not None:
                    test_prob = _apply_platt(test_prob, platt_params)
                gate = (test_prob >= chosen_tau).astype(float)
                predicted = np.asarray(predicted, dtype=float) * gate
                if pred_nonpromo is not None:
                    pred_nonpromo = np.asarray(pred_nonpromo, dtype=float) * gate
                fold_hurdle_info = fold_hurdle_info or {"tau": chosen_tau, "tau_tuned": False, "calibrated": platt_params is not None}
                fold_hurdle_info.update({"applied": True, "positive_rate_test": float(np.mean(gate)), "mean_p_hat": float(np.mean(test_prob))})
        actual = pd.to_numeric(test_part[actual_column], errors="coerce").fillna(0).to_numpy()
        actual_gross = pd.to_numeric(test_part.get("y_gross", actual), errors="coerce").fillna(0).to_numpy()
        actual_return = pd.to_numeric(
            test_part.get("y_return", pd.Series(0.0, index=test_part.index)),
            errors="coerce",
        ).fillna(0).to_numpy()
        actual_net = pd.to_numeric(test_part.get("y_net", actual_gross), errors="coerce").fillna(0).to_numpy()
        if fixed_origin_sim:
            history = panel.loc[panel[DATE] <= train_part[date_column].max()].copy()
            naive_predictions, seasonal_fallback = frozen_benchmarks(history, test_part, actual_column)
            baseline = naive_predictions["naive_last"]
        else:
            baseline_column = "lag_7" if "lag_7" in test_part else "lag_1"
            baseline = pd.to_numeric(
                test_part.get(baseline_column, pd.Series(0, index=test_part.index)),
                errors="coerce",
            ).fillna(0).to_numpy()
        if clip_negative:
            baseline = np.clip(baseline, 0.0, None)
        output = test_part[[*keys, date_column]].copy()
        if "is_promo" in test_part:
            output["is_promo"] = (
                pd.to_numeric(test_part["is_promo"], errors="coerce")
                .fillna(0)
                .astype(int)
                .to_numpy()
            )
        for name in PROMO_CATEGORICAL_COLUMNS:
            if name in test_part:
                output[name] = test_part[name].to_numpy()
        output["y_true"] = pd.to_numeric(
            test_part.get("_target_actual", test_part[TARGET]), errors="coerce"
        ).fillna(0.0).to_numpy()
        output["y_true_gross"] = actual_gross
        output["y_true_return"] = actual_return
        output["y_true_net"] = actual_net
        if "y_nonpromo" in test_part:
            output["y_true_nonpromo"] = pd.to_numeric(
                test_part["y_nonpromo"], errors="coerce"
            ).fillna(0.0).to_numpy()
        for name in dimensions:
            if name in test_part:
                output[name] = test_part[name].to_numpy()
        for flag_col in ("is_censored", "censored"):
            if flag_col in test_part.columns:
                output[flag_col] = test_part[flag_col].to_numpy()
        output["y_pred_raw"] = raw_predicted
        output["y_pred"] = predicted
        output["y_pred_net"] = (pred_gross - pred_return) if pred_gross is not None and pred_return is not None else predicted
        if pred_gross is not None:
            output["y_pred_gross"] = pred_gross
        if pred_return is not None:
            output["y_pred_return"] = pred_return
        if pred_nonpromo is not None:
            output["y_pred_nonpromo"] = pred_nonpromo
            output["y_pred_nonpromo_raw"] = raw_pred_nonpromo if raw_pred_nonpromo is not None else raw_predicted
            output["y_lower_nonpromo"] = pred_nonpromo + residual_low
            output["y_upper_nonpromo"] = pred_nonpromo + residual_high
            if clip_negative:
                output["y_lower_nonpromo"] = np.clip(output["y_lower_nonpromo"], 0, None)
                output["y_upper_nonpromo"] = np.clip(output["y_upper_nonpromo"], 0, None)
        if pred_promo is not None:
            output["y_pred_promo"] = pred_promo
        output["y_baseline"] = baseline
        if fixed_origin_sim:
            for name, values in naive_predictions.items():
                output[f"benchmark_{name}"] = values
            output["benchmark_seasonal_fallback"] = seasonal_fallback
            known = pd.MultiIndex.from_frame(history[keys].drop_duplicates())
            output["forecast_cold_start"] = ~pd.MultiIndex.from_frame(output[keys]).isin(known)
        output["y_lower"] = predicted + residual_low
        output["y_upper"] = predicted + residual_high
        if clip_negative:
            output["y_lower"] = np.clip(output["y_lower"], 0, None)
            output["y_upper"] = np.clip(output["y_upper"], 0, None)
        output["fold"] = int(fold["fold"])
        if fixed_origin_sim:
            output["available_through"] = pd.Timestamp(train_part[date_column].max())
            output["origin"] = pd.Timestamp(fold["test_start"]) - pd.Timedelta(days=1)
            output["horizon_week"] = ((output[DATE] - output["origin"]).dt.days + 6) // 7
        output["_reconciled"] = bool(reconciled)
        fold_predictions.append(output)
        score = wape(actual, predicted)
        gross_metrics = _policy_metrics(actual_gross, pred_gross if pred_gross is not None else predicted, baseline)
        net_metrics = _policy_metrics(actual_net, output["y_pred_net"].to_numpy(), baseline)
        fold_metrics.append(
            {
                "fold": int(fold["fold"]),
                "train_start": fold["train_start"],
                "train_end": fold["train_end"],
                "test_start": fold["test_start"],
                "test_end": fold["test_end"],
                "wape": score,
                "mae": mae(actual, predicted),
                "rows": int(len(output)),
                "params": params,
                "return_policy": policy,
                "gross": gross_metrics,
                "net": net_metrics,
                "clipping": clip_stats,
                "wape_denominator": "abs_sum_actual",
            }
        )
        ets = _ets_total(history if fixed_origin_sim else train_part, test_part, config)
        ets_metrics.append({"fold": int(fold["fold"]), "metrics": ets})
        train_seconds.append(round(time.perf_counter() - fold_start, 3))
        report_progress(
            progress,
            percent_start + fold_span,
            f"ML-обучение: fold {fold_index}/{fold_count} завершён",
        )
    if not fold_predictions:
        raise ValueError("[НЕДОСТАТОЧНО ДАННЫХ] не удалось построить fold-прогнозы")
    all_predictions = pd.concat(fold_predictions, ignore_index=True)
    report_progress(progress, 76, "ML-обучение: финальная модель")
    promo_model_path = None
    return_model_path = None
    if policy == "separate":
        final_model = _fit_model(training, columns, categorical, best_params, seed, target_name="y_gross", config=config)
        final_return_model = _fit_model(training, columns, categorical, best_params, seed, target_name="y_return", config=config)
        final_promo_model = None
    elif mode == "separate_models":
        final_model = _fit_model(training, columns, categorical, best_params, seed, target_name="y_nonpromo", config=config)
        final_promo_model = None
        if scenario != "none":
            final_promo_model = _fit_model(training, columns, categorical, best_params, seed, target_name="y_promo", config=config)
    else:
        final_model = _fit_model(training, columns, categorical, best_params, seed, target_name=TARGET, config=config)
        final_promo_model = None
    hurdle_cfg = _hurdle_config(config)
    final_hurdle_model = None
    hurdle_target = "y_gross" if policy == "separate" else ("y_nonpromo" if scenario == "none" or mode == "separate_models" else TARGET)
    if hurdle_cfg["enabled"]:
        final_hurdle_model = _fit_hurdle_model(
            training, columns, categorical, best_params, seed, target_name=hurdle_target, config=config
        )
        if final_hurdle_model is None:
            warnings.append("Hurdle включён, но не обучен: недостаточно положительных/нулевых примеров")
        else:
            warnings.append(
                f"Обучен hurdle-классификатор (P(y>0), target={hurdle_target}, tau={hurdle_cfg['tau']})"
            )
    report_progress(progress, 86, "ML-обучение: сохранение артефактов")
    level_values = category_levels(training, categorical)
    run_dir = f"{config['paths']['models']}/{run_id}"
    model_path = resolve_writable(f"{run_dir}/model.txt")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.save_model(str(model_path))
    if policy == "separate":
        gross_dir = resolve_writable(f"{run_dir}/gross")
        return_dir = resolve_writable(f"{run_dir}/return")
        gross_dir.mkdir(parents=True, exist_ok=True)
        return_dir.mkdir(parents=True, exist_ok=True)
        gross_path = gross_dir / "model.txt"
        return_model_path = return_dir / "model.txt"
        final_model.save_model(str(gross_path))
        final_return_model.save_model(str(return_model_path))
        # совместимость со старым путём
        compat_return = resolve_writable(f"{run_dir}/model_return.txt")
        final_return_model.save_model(str(compat_return))
        return_model_path = return_model_path
    if final_promo_model is not None:
        promo_model_path = resolve_writable(f"{run_dir}/model_promo.txt")
        final_promo_model.save_model(str(promo_model_path))
    hurdle_model_path = None
    if final_hurdle_model is not None:
        hurdle_model_path = resolve_writable(f"{run_dir}/model_hurdle.txt")
        final_hurdle_model.save_model(str(hurdle_model_path))
    feature_cols = [c for c in columns if c in training.columns]
    snapshot_cols = [*keys, date_column, *[c for c in ("y_promo", "y_nonpromo", "y_gross", "y_return", "y_net") if c in training], *dimensions, *feature_cols]
    snapshot_cols = list(dict.fromkeys(snapshot_cols))
    snapshot_source = evaluation_pool if fixed_origin_sim else training
    snapshot = snapshot_source[snapshot_cols].copy()
    snapshot[TARGET] = pd.to_numeric(
        snapshot_source.get("_target_actual", snapshot_source[TARGET]), errors="coerce"
    ).fillna(0.0).to_numpy()
    snapshot = snapshot.drop_duplicates(subset=[*keys, date_column])
    write_parquet_atomic(f"{run_dir}/fold_predictions.parquet", all_predictions)
    if fixed_origin_sim:
        metrics_rows = []
        columns_by_model = {"LightGBM": "y_pred", **{
            name.removeprefix("benchmark_"): name for name in all_predictions
            if name.startswith("benchmark_") and name != "benchmark_seasonal_fallback"
        }}
        for label, part in [("pooled", all_predictions), *[(f"H{h}", group) for h, group in all_predictions.groupby("horizon_week")]]:
            for model_name, prediction_column in columns_by_model.items():
                metrics_rows.append({
                    "model": model_name, "grain": "client×SKU×week", "slice": label,
                    **benchmark_metrics(part["y_true_nonpromo"].to_numpy(), part[prediction_column].to_numpy()),
                })
        write_text_atomic(f"{run_dir}/recovery_benchmark_metrics.csv", pd.DataFrame(metrics_rows).to_csv(index=False))
    write_parquet_atomic(f"{run_dir}/features.parquet", snapshot)
    write_json_atomic(f"{run_dir}/folds.json", {"folds": folds, "inner": tuning_details})
    write_json_atomic(f"{run_dir}/feature_registry.json", {"features": registry})
    importance = pd.DataFrame(
        {
            "feature": columns,
            "importance": final_model.feature_importance(importance_type="gain"),
        }
    ).sort_values("importance", ascending=False)
    write_text_atomic(
        f"{run_dir}/feature_importance.csv",
        importance.to_csv(index=False),
    )
    try:
        import yaml

        snapshot_yaml = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
    except ImportError as exc:
        raise ValueError("Для snapshot конфигурации требуется PyYAML") from exc
    write_text_atomic(f"{run_dir}/config_snapshot.yaml", snapshot_yaml)
    # Авторитетный resolved-конфиг запуска (тот же dict, что использован в обучении).
    write_text_atomic(f"{run_dir}/resolved_config.yaml", snapshot_yaml)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metadata = {
        "run_id": run_id,
        "created_at": created_at,
        "seed": seed,
        "metric": chosen_metric,
        "target_column": target_column,
        "as_of": as_of.strftime("%Y-%m-%d"),
        "data_input": source,
        "data_hash": data_hash,
        "config_hash": config_hash,
        "resolved_config_path": f"{run_dir}/resolved_config.yaml",
        "config_snapshot_path": f"{run_dir}/config_snapshot.yaml",
        "library": "lightgbm",
        "library_version": library_version,
        "candidate": "lightgbm",
        "params": best_params,
        "feature_columns": columns,
        "categorical_features": categorical,
        "category_levels": level_values,
        "folds": folds,
        "fold_scheme": str(config["validation"].get("scheme", "rolling_origin")),
        "validation_protocol": PROTOCOL if fixed_origin_sim else "legacy_one_step_diagnostic",
        "promotion_status": "HOLD",
        "pooled_wape": wape(all_predictions["y_true_nonpromo" if scenario == "none" else "y_true"].to_numpy(), all_predictions["y_pred"].to_numpy()),
        "fold_metrics": fold_metrics,
        "ets_total": ets_metrics,
        "fold_train_seconds": train_seconds,
        "interval_residuals": [residual_low, residual_high],
        "sampling": sampling,
        "assumptions": list(config["target"].get("assumptions", [])),
        "warnings": warnings,
        "test_access_count": 0,
        "promo_mode": mode,
        "promo_scenario": promo_scenario(config),
        "hierarchical": bool(is_hierarchical(config)),
        "return_policy": policy,
        "target_name": target_name,
        "sample_weight": weight_cfg,
        "train_window": {
            "train_start": str(config.get("data", {}).get("train_start") or ""),
            "max_train_weeks": config.get("data", {}).get("max_train_weeks"),
        },
        "hurdle": {
            "enabled": bool(hurdle_cfg.get("enabled", False)),
            "tau": float(hurdle_cfg.get("tau", 0.35)),
            "target_name": hurdle_target,
            "model_file": "model_hurdle.txt" if hurdle_model_path else None,
        },
        "model_files": {
            "total": "model.txt",
            "promo": "model_promo.txt" if promo_model_path else None,
            "return": "model_return.txt" if return_model_path else None,
            "gross": "model.txt" if policy == "separate" else None,
        },
    }
    write_json_atomic(f"{run_dir}/metadata.json", metadata)
    # A newly trained run is not an approved production model; select it by ID.
    experiments = _load_experiments(str(config["paths"]["experiments"]))
    record = experiments.setdefault("runs", {}).setdefault(run_id, {})
    record.update(
        {
            "run_id": run_id,
            "seed": seed,
            "created_at": created_at,
            "data_hash": data_hash,
            "config_hash": config_hash,
            "library_version": library_version,
            "fold_metrics": fold_metrics,
            "test_access_count": int(record.get("test_access_count", 0)),
        }
    )
    write_json_atomic(str(config["paths"]["experiments"]), experiments)
    report_progress(progress, 97, "ML-обучение: подготовка сводки")
    rows = [
        {
            "run_id": run_id,
            "метрика": chosen_metric,
            "строк обучения": int(len(training)),
            "фолдов": len(folds),
            "WAPE (pooled)": metadata["pooled_wape"],
            "WAPE (среднее)": float(np.nanmean([item["wape"] for item in fold_metrics])),
            "Статус": "HOLD",
            "Протокол": metadata["validation_protocol"],
            "seed": seed,
            "модель": f"data/models/{run_id}/model.txt",
        }
    ]
    report_progress(progress, 100, "ML-обучение: готово")
    return {
        "title": "ML-обучение",
        "rows": rows,
        "runs": rows,
        "warnings": warnings,
        "notes": [
            f"История: {as_of.strftime('%Y-%m-%d')}; цензурирование: "
            f"{config['target'].get('censoring_days', 7)} дней",
            f"Выборка: {sampling}",
            f"ETS на верхнем уровне: {ets_metrics}",
        ],
        "run_id": run_id,
        "metadata": metadata,
    }
