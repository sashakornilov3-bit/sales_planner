from __future__ import annotations

"""Обучение LightGBM, подбор гиперпараметров и сохранение run-артефактов."""

import hashlib
import itertools
import json
import math
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from ml.evaluate import mae, wape
from ml.hierarchical import (
    aggregate_weekly_frame,
    is_hierarchical,
    smooth_nonpromo_demand,
)
from ml.progress import ProgressCallback, report_progress
from ml.features import (
    DATE,
    ENTITY_KEYS,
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
    promo_mode,
    promo_scenario,
    resolve_metric_column,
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


def _native_params(config: dict[str, Any], params: dict[str, Any], seed: int) -> tuple[dict[str, Any], int]:
    """Переводит sklearn-подобные имена в нативные параметры LightGBM."""
    source = dict(params)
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


def _fit_model(
    train: pd.DataFrame,
    columns: list[str],
    categorical: list[str],
    params: dict[str, Any],
    seed: int,
    target_name: str = TARGET,
    config: dict[str, Any] | None = None,
) -> Any:
    """Обучает нативный LightGBM Booster на готовой матрице признаков."""
    import lightgbm as lgb

    matrix = make_feature_matrix(train, columns, categorical)
    native, rounds = _native_params(config or {}, params, seed)
    dataset = lgb.Dataset(
        matrix,
        label=pd.to_numeric(train[target_name], errors="coerce").fillna(0).to_numpy(),
        categorical_feature=[name for name in categorical if name in matrix],
        free_raw_data=False,
    )
    return lgb.train(native, dataset, num_boost_round=rounds)


def _predict_model(model: Any, frame: pd.DataFrame, columns: list[str], categorical: list[str]) -> np.ndarray:
    """Предсказывает и обрезает отрицательные отгрузки."""
    matrix = make_feature_matrix(frame, columns, categorical)
    return np.clip(model.predict(matrix), 0.0, None)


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
                predicted = _predict_model(model, inner_test, columns, categorical)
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
) -> dict[str, float] | None:
    """Считает ETS baseline только на верхнеуровневом агрегате."""
    total = train.groupby(DATE)[TARGET].sum().sort_index()
    if len(total) < 14 or test.empty:
        return None
    weekly = str(config.get("data", {}).get("frequency", "D")).upper() in {
        "W", "WEEK", "WEEKLY", "W-TUE"
    }
    seasonal_periods = 52 if weekly else 7
    if len(total) < seasonal_periods * 2:
        return None
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        fitted = ExponentialSmoothing(
            total.to_numpy(),
            trend=None,
            seasonal="add",
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        ).fit()
        horizon = int(test[DATE].dt.normalize().nunique())
        forecast = np.clip(np.asarray(fitted.forecast(horizon), dtype=float), 0, None)
        actual = (
            test.groupby(DATE)[TARGET].sum().sort_index().to_numpy(dtype=float)[:horizon]
        )
        return {"wape": wape(actual, forecast), "mae": mae(actual, forecast)}
    except (ValueError, TypeError, IndexError, np.linalg.LinAlgError):
        return None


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
    horizons = load_config()
    config = load_yaml_config(
        config_path,
        required=("data", "target", "validation", "model", "features", "paths"),
    )
    if as_of is not None and str(as_of).strip():
        config["data"]["as_of"] = str(as_of).strip()
    chosen_metric = metric or str(config["data"].get("metric", "units"))
    target_column = resolve_metric_column(chosen_metric, config)
    source = input_path or str(config["data"].get("input", config["paths"]["input"]))
    from ml.features import read_ml_fact

    report_progress(progress, 5, "ML-обучение: чтение факта")
    frame = read_ml_fact(source, horizons, config, chosen_metric)
    requested_as_of = config["data"].get("as_of")
    as_of = parse_as_of(requested_as_of) if requested_as_of else frame[DATE].max().normalize()
    max_date = frame[DATE].max().normalize()
    warnings: list[str] = []
    if as_of > max_date:
        raise ValueError(
            f"Дата среза {as_of.date()} позже последней даты данных {max_date.date()}"
        )
    hierarchical = is_hierarchical(config)
    if hierarchical:
        frame = aggregate_weekly_frame(frame, horizons, config, chosen_metric, as_of)
        warnings.append(
            "Иерархический режим: недельная панель client×SKU, развёртка по дням и адресам"
        )
    frame, entity_sampling = limit_entities(frame, config, seed)
    report_progress(progress, 13, "ML-обучение: подготовка point-in-time признаков")
    panel = prepare_panel(frame, horizons, config, chosen_metric, as_of)
    scenario = promo_scenario(config)
    if scenario == "none" and not (
        hierarchical and not smooth_nonpromo_demand(config)
    ):
        panel["_target_actual"] = panel[TARGET]
        panel[TARGET] = add_nonpromo_demand(panel, config)
    training_full, registry = build_features(panel, horizons, config, chosen_metric)
    cutoff = as_of - pd.Timedelta(days=int(config["target"].get("censoring_days", 7)))
    lags = list(config.get("features", {}).get("lags", [7]))
    minimal_lag = max(int(lag) for lag in lags) if lags else 1
    ready_column = f"lag_{minimal_lag}"
    training = training_full[training_full[DATE] <= cutoff].copy()
    if ready_column in training:
        training = training[training[ready_column].notna()].copy()
    if scenario == "none":
        training = training[training["is_promo"].fillna(0).eq(0)].copy()
        training = training[training["y_nonpromo"].notna()].reset_index(drop=True)
    else:
        training = training[training[TARGET].notna()].reset_index(drop=True)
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
    hash_target = "_target_actual" if "_target_actual" in training else TARGET
    data_hash = _hash_frame(
        training[[*keys, date_column, hash_target]].sort_values([*keys, date_column])
    )
    config_hash = _hash_config(config)
    library_version = _library_version()
    run_id = hashlib.sha256(
        f"{data_hash}|{config_hash}|{seed}|{library_version}|{chosen_metric}".encode()
    ).hexdigest()[:12]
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
    for fold_index, fold in enumerate(folds, 1):
        fold_start = time.perf_counter()
        percent_start = 22.0 + (fold_index - 1) * fold_span
        tune_span = fold_span * 0.72
        train_part, test_part = select_fold(training, fold, date_column)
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
        )
        report_progress(
            progress,
            percent_start + tune_span,
            f"ML-обучение: fold {fold_index}/{fold_count}, обучение",
        )
        best_params = params
        tuning_details.append({"fold": fold["fold"], "candidates": details})
        if mode == "separate_models":
            model_nonpromo = _fit_model(train_part, columns, categorical, params, seed, target_name="y_nonpromo", config=config)
            pred_nonpromo = _predict_model(model_nonpromo, test_part, columns, categorical)
            if scenario == "none":
                pred_promo = None
                predicted = np.clip(pred_nonpromo, 0.0, None)
            else:
                model_promo = _fit_model(train_part, columns, categorical, params, seed, target_name="y_promo", config=config)
                pred_promo = _predict_model(model_promo, test_part, columns, categorical)
                predicted = np.clip(pred_nonpromo + pred_promo, 0.0, None)
        else:
            model = _fit_model(train_part, columns, categorical, params, seed, target_name=TARGET, config=config)
            predicted = _predict_model(model, test_part, columns, categorical)
            pred_nonpromo = None
            pred_promo = None
        raw_predicted = np.asarray(predicted, dtype=float)
        reconciled = False
        if scenario == "none":
            predicted, reconciled = _reconcile_predictions(
                predicted, train_part, test_part, config
            )
            pred_nonpromo = predicted
            if reconciled:
                pred_promo = None
        actual_column = "y_nonpromo" if scenario == "none" else TARGET
        actual = pd.to_numeric(test_part[actual_column], errors="coerce").fillna(0).to_numpy()
        baseline_column = "lag_7" if "lag_7" in test_part else "lag_1"
        baseline = (
            pd.to_numeric(test_part.get(baseline_column, 0), errors="coerce")
            .fillna(0)
            .clip(lower=0)
            .to_numpy()
        )
        output = test_part[[*keys, date_column]].copy()
        output["y_true"] = pd.to_numeric(
            test_part.get("_target_actual", test_part[TARGET]), errors="coerce"
        ).fillna(0.0).to_numpy()
        if "y_nonpromo" in test_part:
            output["y_true_nonpromo"] = pd.to_numeric(
                test_part["y_nonpromo"], errors="coerce"
            ).fillna(0.0).to_numpy()
        for name in dimensions:
            if name in test_part:
                output[name] = test_part[name].to_numpy()
        output["y_pred_raw"] = raw_predicted
        output["y_pred"] = predicted
        if pred_nonpromo is not None:
            output["y_pred_nonpromo"] = pred_nonpromo
            output["y_pred_nonpromo_raw"] = raw_predicted
            output["y_lower_nonpromo"] = np.clip(pred_nonpromo + residual_low, 0, None)
            output["y_upper_nonpromo"] = np.clip(pred_nonpromo + residual_high, 0, None)
        if pred_promo is not None:
            output["y_pred_promo"] = pred_promo
        output["y_baseline"] = baseline
        output["y_lower"] = np.clip(predicted + residual_low, 0, None)
        output["y_upper"] = np.clip(predicted + residual_high, 0, None)
        output["fold"] = int(fold["fold"])
        output["_reconciled"] = bool(reconciled)
        fold_predictions.append(output)
        score = wape(actual, predicted)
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
            }
        )
        ets = _ets_total(train_part, test_part, config)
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
    if mode == "separate_models":
        final_model = _fit_model(training, columns, categorical, best_params, seed, target_name="y_nonpromo", config=config)
        final_promo_model = None
        if scenario != "none":
            final_promo_model = _fit_model(training, columns, categorical, best_params, seed, target_name="y_promo", config=config)
    else:
        final_model = _fit_model(training, columns, categorical, best_params, seed, target_name=TARGET, config=config)
        final_promo_model = None
    report_progress(progress, 86, "ML-обучение: сохранение артефактов")
    level_values = category_levels(training, categorical)
    run_dir = f"{config['paths']['models']}/{run_id}"
    model_path = resolve_writable(f"{run_dir}/model.txt")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.save_model(str(model_path))
    if final_promo_model is not None:
        promo_model_path = resolve_writable(f"{run_dir}/model_promo.txt")
        final_promo_model.save_model(str(promo_model_path))
    snapshot = training[[*keys, date_column, *[c for c in ("y_promo", "y_nonpromo") if c in training], *dimensions]].copy()
    snapshot[TARGET] = pd.to_numeric(
        training.get("_target_actual", training[TARGET]), errors="coerce"
    ).fillna(0.0).to_numpy()
    snapshot = snapshot.drop_duplicates(subset=[*keys, date_column])
    write_parquet_atomic(f"{run_dir}/fold_predictions.parquet", all_predictions)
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
        "library": "lightgbm",
        "library_version": library_version,
        "candidate": "lightgbm",
        "params": best_params,
        "feature_columns": columns,
        "categorical_features": categorical,
        "category_levels": level_values,
        "folds": folds,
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
        "model_files": {
            "total": "model.txt",
            "promo": "model_promo.txt" if promo_model_path else None,
        },
    }
    write_json_atomic(f"{run_dir}/metadata.json", metadata)
    write_json_atomic(
        str(config["paths"]["latest_model"]),
        {"run_id": run_id, "updated_at": created_at},
    )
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
            "WAPE (среднее)": float(np.nanmean([item["wape"] for item in fold_metrics])),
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
