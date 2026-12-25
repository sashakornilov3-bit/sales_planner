from __future__ import annotations

"""ETS-бенчмарк и fallback для ML-прогноза отгрузок."""

import math
import multiprocessing
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from ml.evaluate import mae, mase, wape
from ml.features import (
    DATE,
    ENTITY_KEYS,
    TARGET,
    parse_as_of,
    read_ml_fact,
    resolve_metric_column,
)
from ml.hierarchical import aggregate_weekly_frame, is_hierarchical
from ml.progress import ProgressCallback, report_progress
from ml.splits import select_fold
from storage import (
    load_config,
    load_yaml_config,
    read_json,
    read_parquet,
    write_json_atomic,
)

WEEK_DAYS = 7
SEASONAL_PERIODS = 52
MIN_SEASONAL_WEEKS = 104


def _sufficiency_mode(config_path: str = "configs/model.yaml") -> dict[str, Any]:
    """Возвращает режим sufficiency без повторной записи артефактов."""
    try:
        from src.sufficiency import run_sufficiency
        result = run_sufficiency(config_path=config_path)
        verdict = result.get("verdict", {})
        return {"verdict": verdict, "warnings": list(result.get("warnings", []))}
    except Exception:
        return {"verdict": {}, "warnings": []}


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


def _weekly_matrix(
    daily: pd.DataFrame,
    keys: list[str],
    anchor: pd.Timestamp,
    value: str,
) -> pd.DataFrame:
    """Агрегирует дневные значения до недель, заканчивающихся в anchor."""
    work = daily[[*keys, DATE, value]].copy()
    work[DATE] = pd.to_datetime(work[DATE], errors="coerce")
    work = work[work[DATE].notna() & (work[DATE] <= anchor)]
    if work.empty:
        return pd.DataFrame()
    weeks_back = ((anchor - work[DATE]).dt.days // WEEK_DAYS).astype("int64")
    work["_week_end"] = anchor - pd.to_timedelta(weeks_back * WEEK_DAYS, unit="D")
    grouped = work.groupby([*keys, "_week_end"], sort=False, dropna=False)[value].sum()
    matrix = grouped.unstack("_week_end")
    if matrix.empty:
        return matrix
    weeks = pd.date_range(matrix.columns.min(), anchor, freq=f"{WEEK_DAYS}D")
    matrix = matrix.reindex(columns=weeks)
    first = work.groupby(keys, sort=False, dropna=False)[DATE].min()
    first = first.reindex(matrix.index)
    first_week = anchor - pd.to_timedelta(
        ((anchor - first).dt.days // WEEK_DAYS) * WEEK_DAYS, unit="D"
    )
    partial = (first_week - pd.Timedelta(days=WEEK_DAYS - 1)) < first
    first_week = first_week.where(~partial, first_week - pd.Timedelta(days=WEEK_DAYS))
    mask = weeks.to_numpy()[None, :] >= first_week.to_numpy()[:, None]
    matrix = matrix.where(mask).fillna(0.0)
    return matrix


def _fit_ets(values: np.ndarray, steps: int, seasonal: bool) -> np.ndarray:
    """Подгоняет ETSModel с фиксированной спецификацией."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ETSModel(
            values,
            error="add",
            trend="add",
            damped_trend=False,
            seasonal="add" if seasonal else None,
            seasonal_periods=SEASONAL_PERIODS if seasonal else None,
            initialization_method="estimated",
        )
        fitted = model.fit(disp=False, maxiter=1000)
        if not (getattr(fitted, "mle_retvals", None) or {}).get("converged", True):
            raise ValueError("ETS fit did not converge")
        forecast = np.asarray(fitted.forecast(steps), dtype=float)
    if len(forecast) != steps or not np.isfinite(forecast).all():
        raise ValueError("ETS returned invalid forecast")
    return np.clip(forecast, 0.0, None)


def _croston_sba(values: np.ndarray, steps: int, alpha: float = 0.1) -> np.ndarray:
    """Прогноз прерывистого спроса методом Croston-SBA."""
    clean = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    clean = np.clip(clean, 0.0, None)
    if clean.size == 0:
        return np.zeros(steps)
    demand = clean[clean > 0]
    if demand.size == 0:
        return np.zeros(steps)
    z = float(demand[0])
    p = 1.0
    q = 1
    first = True
    for value in clean:
        if value > 0:
            if first:
                z = float(value)
                p = float(max(1, q))
                first = False
            else:
                z = z + alpha * (float(value) - z)
                p = p + alpha * (q - p)
            q = 1
        else:
            q += 1
    p = max(float(p), 1e-6)
    forecast = (z / p) * (1.0 - alpha / 2.0)
    return np.repeat(max(float(forecast), 0.0), steps)


def _fit_forecast(
    values: np.ndarray,
    steps: int,
    *,
    allow_yearly_seasonality: bool = True,
    method: str = "ets",
) -> tuple[np.ndarray, str, float | None, bool, bool]:
    """Строит прогноз ряда ETS или Croston-SBA с детерминированным fallback."""
    clean = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    clean = np.clip(clean, 0.0, None)
    if len(clean) == 0:
        return np.zeros(steps), "none", 1.0, True, False
    if float(clean.sum()) == 0.0:
        return np.zeros(steps), "none", 1.0, False, False
    method_name = str(method or "ets").strip().lower()
    if method_name in {"croston_sba", "sba", "croston"}:
        try:
            return _croston_sba(clean, steps), "croston_sba", None, False, False
        except (ValueError, TypeError, RuntimeError, ZeroDivisionError):
            naive = np.repeat(clean[-1], steps)
            return np.clip(naive, 0.0, None), "none", 1.0, True, False
    seasonal = allow_yearly_seasonality and len(clean) >= 2 * SEASONAL_PERIODS
    if seasonal:
        try:
            return _fit_ets(clean, steps, True), "add", None, False, False
        except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
            pass
    try:
        return _fit_ets(clean, steps, False), "none", 1.0, False, seasonal
    except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
        naive = np.repeat(clean[-1], steps)
        return np.clip(naive, 0.0, None), "none", 1.0, True, seasonal


def _worker_count() -> int:
    """Возвращает число процессов ETS из ``ML_ETS_WORKERS``."""
    try:
        requested = int(os.environ.get("ML_ETS_WORKERS", "1"))
    except ValueError:
        requested = 1
    limit = max(1, int(os.cpu_count() or 1))
    return min(max(1, requested), limit)


def _fit_many(
    values: list[np.ndarray],
    steps: int,
    *,
    allow_yearly_seasonality: bool = True,
    method: str = "ets",
) -> list[tuple[np.ndarray, str, float | None, bool, bool]]:
    """Считает ETS/Croston для серий параллельно с сохранением порядка."""
    fit = partial(
        _fit_forecast,
        steps=steps,
        allow_yearly_seasonality=allow_yearly_seasonality,
        method=method,
    )
    workers = _worker_count()
    if workers <= 1 or len(values) < 2:
        return [fit(item) for item in values]
    try:
        method = os.environ.get(
            "ML_ETS_START_METHOD", "spawn" if os.name == "nt" else "fork"
        )
        context = multiprocessing.get_context(method)
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            return list(pool.map(fit, values, chunksize=16))
    except (OSError, RuntimeError, ValueError):
        return [fit(item) for item in values]


def _series_values(matrix: pd.DataFrame, key: tuple[Any, ...]) -> np.ndarray:
    """Возвращает недельный ряд сущности без ведущих пропусков."""
    if key not in matrix.index:
        return np.asarray([], dtype=float)
    values = matrix.loc[key]
    if isinstance(values, pd.DataFrame):
        values = values.iloc[0]
    return pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=float)


def _test_weekly(
    test: pd.DataFrame,
    keys: list[str],
    anchor: pd.Timestamp,
) -> pd.DataFrame:
    """Агрегирует тестовые дни в недельные шаги после anchor."""
    work = test[[*keys, DATE, TARGET]].copy()
    work[DATE] = pd.to_datetime(work[DATE], errors="coerce")
    work = work[work[DATE].notna()]
    work["_step"] = ((work[DATE] - (anchor + pd.Timedelta(days=1))).dt.days // WEEK_DAYS) + 1
    work = work[work["_step"] >= 1]
    return (
        work.groupby([*keys, "_step"], sort=False, dropna=False)[TARGET]
        .sum()
        .unstack("_step")
    )


def _fold_report(
    snapshot: pd.DataFrame,
    fold: dict[str, Any],
    keys: list[str],
    *,
    method: str = "ets",
    allow_yearly_seasonality: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    """Считает WAPE/MASE на одном LightGBM-фолде."""
    train, test = select_fold(snapshot, fold, DATE)
    warnings_list: list[str] = []
    if train.empty or test.empty:
        raise ValueError(f"Фолд {fold.get('fold')} пуст в features.parquet")
    anchor = pd.Timestamp(fold["train_end"]).normalize()
    test_end = pd.Timestamp(fold["test_end"]).normalize()
    steps = max(1, math.ceil((test_end - anchor).days / WEEK_DAYS))
    matrix = _weekly_matrix(train, keys, anchor, TARGET)
    actual_matrix = _test_weekly(test, keys, anchor)
    if matrix.empty or actual_matrix.empty:
        raise ValueError(f"Фолд {fold.get('fold')} не дал недельных рядов")
    actual_values: list[float] = []
    predicted_values: list[float] = []
    baseline_values: list[float] = []
    short_series = 0
    fallback_series = 0
    seasonal_fallback = 0
    keys_list = list(actual_matrix.index)
    values_list = [_series_values(matrix, key) for key in keys_list]
    fits = _fit_many(
        values_list,
        steps,
        allow_yearly_seasonality=allow_yearly_seasonality,
        method=method,
    )
    for key, values, fit in zip(keys_list, values_list, fits, strict=True):
        history = len(values)
        if history < MIN_SEASONAL_WEEKS:
            short_series += 1
        forecast, _, _, fallback, seasonal_failed = fit
        if fallback:
            fallback_series += 1
        if seasonal_failed and not fallback:
            seasonal_fallback += 1
        baseline = float(values[-1]) if history else 0.0
        row = actual_matrix.loc[key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        for step, actual in row.items():
            index = int(step) - 1
            if index < 0 or index >= steps or pd.isna(actual):
                continue
            actual_values.append(float(actual))
            predicted_values.append(float(forecast[index]))
            baseline_values.append(baseline)
    actual_array = np.asarray(actual_values, dtype=float)
    predicted_array = np.asarray(predicted_values, dtype=float)
    baseline_array = np.asarray(baseline_values, dtype=float)
    if not len(actual_array):
        raise ValueError(f"Фолд {fold.get('fold')} не дал пар факт/прогноз")
    report = {
        "fold": int(fold["fold"]),
        "train_start": fold["train_start"],
        "train_end": fold["train_end"],
        "test_start": fold["test_start"],
        "test_end": fold["test_end"],
        "forecast_start": (anchor + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        "forecast_end": (anchor + pd.Timedelta(days=steps * WEEK_DAYS)).strftime("%Y-%m-%d"),
        "steps": steps,
        "series": int(actual_matrix.shape[0]),
        "rows": int(len(actual_array)),
        "short_series": short_series,
        "seasonal_fallback": seasonal_fallback,
        "fallback_series": fallback_series,
        "metrics": {
            "wape": wape(actual_array, predicted_array),
            "mase": mase(actual_array, predicted_array, baseline_array),
            "mae": mae(actual_array, predicted_array),
        },
    }
    if short_series:
        warnings_list.append(
            f"Фолд {fold['fold']}: сезонность отключена для {short_series} серий "
            f"с историей <{MIN_SEASONAL_WEEKS} недель; сезонный индекс 1.0"
        )
    if seasonal_fallback:
        warnings_list.append(
            f"Фолд {fold['fold']}: сезонный ETS недоступен для {seasonal_fallback} "
            "серий; использован ETS без сезонности"
        )
    if fallback_series:
        warnings_list.append(
            f"Фолд {fold['fold']}: ETS не сошёлся для {fallback_series} серий, "
            "использован последний недельный уровень"
        )
    return report, warnings_list


def _prepare_source(
    source_frame: pd.DataFrame,
    snapshot: pd.DataFrame,
    keys: list[str],
    config: dict[str, Any],
    horizons: dict[str, Any],
    metric: str,
    target_column: str,
    anchor: pd.Timestamp,
    run_hierarchical: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Готовит источник ETS и проверяет совместимость режима run и конфига."""
    config_hierarchical = is_hierarchical(config)
    if run_hierarchical != config_hierarchical:
        hint = (
            "укажите --config configs/model_hierarchical.yaml или конфиг обучения"
            if run_hierarchical
            else "используйте конфиг, на котором обучался запуск"
        )
        raise ValueError(
            "Режим запуска не совпадает с конфигурацией ETS: "
            f"hierarchical в run={run_hierarchical}, "
            f"в конфиге={config_hierarchical}. {hint}"
        )
    entity_keys = snapshot[keys].drop_duplicates()
    if run_hierarchical:
        weekly = aggregate_weekly_frame(source_frame, horizons, config, metric, anchor)
        date_column = str(horizons["columns"]["date"])
        value_column = resolve_metric_column(metric, config)
        missing = [
            name
            for name in (*keys, date_column, value_column)
            if name not in weekly.columns
        ]
        if missing:
            raise ValueError(
                "В недельной панели ETS отсутствуют колонки: " + ", ".join(missing)
            )
        source = weekly[[*keys, date_column, value_column]].rename(
            columns={date_column: DATE, value_column: metric}
        )
    else:
        if target_column not in source_frame.columns:
            raise ValueError(f"В источнике нет целевой колонки: {target_column}")
        source = source_frame[[*keys, DATE, target_column]].rename(
            columns={target_column: metric}
        )
    merged = source.merge(entity_keys, on=keys, how="inner")
    if merged.empty:
        raise ValueError(
            "Нет пересечения сущностей факта и features.parquet: "
            f"строк факта {len(source)}, сущностей {len(entity_keys)}, "
            f"ключи {', '.join(keys)}. Проверьте конфиг ETS и режим запуска."
        )
    return source, entity_keys


def _final_forecast(
    source_daily: pd.DataFrame,
    entity_keys: pd.DataFrame,
    keys: list[str],
    anchor: pd.Timestamp,
    horizon_weeks: int,
    metric: str,
    *,
    allow_yearly_seasonality: bool = True,
    method: str = "ets",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Строит шестинедельный ETS-прогноз по каждой серии."""
    daily = source_daily.merge(entity_keys, on=keys, how="inner")
    matrix = _weekly_matrix(daily, keys, anchor, metric)
    if matrix.empty:
        raise ValueError(
            "Не удалось построить недельные ряды для ETS-прогноза: "
            f"строк источника {len(source_daily)}, сущностей {len(entity_keys)}, "
            f"совпало {len(daily)}"
        )
    rows: list[dict[str, Any]] = []
    forecast_by_week: dict[int, float] = {week: 0.0 for week in range(1, horizon_weeks + 1)}
    short_series = 0
    fallback_series = 0
    seasonal_fallback = 0
    keys_list = list(matrix.index)
    values_list = [_series_values(matrix, key) for key in keys_list]
    fits = _fit_many(
        values_list,
        horizon_weeks,
        allow_yearly_seasonality=allow_yearly_seasonality,
        method=method,
    )
    for key, values, fit in zip(keys_list, values_list, fits, strict=True):
        history = len(values)
        if history < MIN_SEASONAL_WEEKS:
            short_series += 1
        forecast, seasonality, seasonal_index, fallback, seasonal_failed = fit
        if fallback:
            fallback_series += 1
        if seasonal_failed and not fallback:
            seasonal_fallback += 1
        for week in range(1, horizon_weeks + 1):
            week_end = anchor + pd.Timedelta(days=week * WEEK_DAYS)
            week_start = week_end - pd.Timedelta(days=WEEK_DAYS - 1)
            value = float(forecast[week - 1])
            forecast_by_week[week] += value
            row = {name: item for name, item in zip(keys, key, strict=True)}
            row.update(
                {
                    "неделя": week,
                    "week_start": week_start.strftime("%Y-%m-%d"),
                    "week_end": week_end.strftime("%Y-%m-%d"),
                    "forecast": round(value, 6),
                    "history_weeks": history,
                    "seasonality": seasonality,
                    "seasonal_index": seasonal_index,
                    "fallback": fallback,
                }
            )
            rows.append(row)
    totals = []
    for week in range(1, horizon_weeks + 1):
        week_end = anchor + pd.Timedelta(days=week * WEEK_DAYS)
        week_start = week_end - pd.Timedelta(days=WEEK_DAYS - 1)
        totals.append(
            {
                "неделя": week,
                "week_start": week_start.strftime("%Y-%m-%d"),
                "week_end": week_end.strftime("%Y-%m-%d"),
                "forecast": round(forecast_by_week[week], 6),
                "series": int(matrix.shape[0]),
            }
        )
    warnings_list: list[str] = []
    if short_series:
        warnings_list.append(
            f"Сезонность отключена для {short_series} серий с историей "
            f"<{MIN_SEASONAL_WEEKS} недель; сезонный индекс 1.0"
        )
    if seasonal_fallback:
        warnings_list.append(
            f"Сезонный ETS недоступен для {seasonal_fallback} серий; "
            "использован ETS без сезонности"
        )
    if fallback_series:
        warnings_list.append(
            f"ETS не сошёлся для {fallback_series} серий, использован последний "
            "недельный уровень"
        )
    return rows, totals, warnings_list


def run_ets(
    run_id: str | None = None,
    config_path: str = "configs/model.yaml",
    input_path: str | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Считает ETS-бенчмарк на фолдах LightGBM и прогноз на 6 недель.

    Args:
        run_id: идентификатор LightGBM-прогона; по умолчанию последний.
        config_path: путь к конфигурации ML.
        input_path: необязательный источник факта для финального прогноза.
        progress: необязательный получатель процента выполнения.

    Returns:
        Сводка с метриками фолдов и путём к JSON-отчёту.

    Raises:
        ValueError: нет run-артефактов, истории или валидных недельных рядов.
    """
    report_progress(progress, 0, "ETS: подготовка")
    config = load_yaml_config(
        config_path,
        required=("data", "horizon", "paths", "target", "validation"),
    )
    horizons = load_config()
    paths = config["paths"]
    selected = _resolve_run_id(run_id, paths)
    run_dir = f"{paths['models']}/{selected}"
    try:
        metadata = read_json(f"{run_dir}/metadata.json")
        snapshot = read_parquet(f"{run_dir}/features.parquet")
    except ValueError as exc:
        raise ValueError(f"Нет артефактов LightGBM-прогона {selected}: {exc}") from exc
    from ml.recovery import PROTOCOL
    if metadata.get("validation_protocol") == PROTOCOL:
        raise ValueError("Recovery HOLD: отдельный ETS-бенчмарк пока не сопоставим с fixed-origin. Диагностика aggregate ETS записана в metadata.json обучения.")
    report_progress(progress, 8, "ETS: чтение артефактов LightGBM")
    folds = metadata.get("folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError(f"В metadata.json прогона {selected} нет фолдов")
    keys = list(config["validation"].get("group_key", ENTITY_KEYS))
    missing = [name for name in (DATE, TARGET, *keys) if name not in snapshot.columns]
    if missing:
        raise ValueError(f"В features.parquet отсутствуют колонки: {', '.join(missing)}")
    horizon_weeks = int(config.get("horizon", {}).get("weeks", 6))
    if horizon_weeks < 1:
        raise ValueError("Горизонт ETS должен быть не меньше одной недели")
    metric = str(metadata.get("metric", config["data"].get("metric", "units")))
    target_column = str(metadata.get("target_column") or metric)
    source = input_path or str(metadata.get("data_input") or config["data"]["input"])
    report_progress(progress, 12, "ETS: чтение факта")
    source_frame = read_ml_fact(source, horizons, config, metric)
    max_date = source_frame[DATE].max().normalize()
    requested = metadata.get("as_of") or config["data"].get("as_of")
    anchor = parse_as_of(requested) if requested else max_date
    warnings_list: list[str] = []
    if anchor > max_date:
        warnings_list.append(
            f"Дата среза {anchor.date()} позже данных {max_date.date()}; "
            f"использована {max_date.date()}"
        )
        anchor = max_date
    source_frame = source_frame[source_frame[DATE] <= anchor].copy()
    source_daily, entity_keys = _prepare_source(
        source_frame,
        snapshot,
        keys,
        config,
        horizons,
        metric,
        target_column,
        anchor,
        bool(metadata.get("hierarchical")),
    )
    fold_reports: list[dict[str, Any]] = []
    fold_count = max(1, len(folds))
    suff = _sufficiency_mode(config_path)
    regime = (suff.get('verdict') or {}).get('regime', {})
    allow_yearly = bool(regime.get('allow_ets_yearly_seasonality', True))
    if not allow_yearly:
        warnings_list.append('Sufficiency: годовая сезонность ETS отключена (режим weekly_only/ets_only)')
    warnings_list.extend(suff.get('warnings', []))
    benchmark = config.get("benchmark") or {}
    method = str(benchmark.get("method") or (config.get("ets") or {}).get("method") or "ets").strip().lower()
    for index, fold in enumerate(folds, start=1):
        report_progress(
            progress,
            15 + 65 * (index - 1) / fold_count,
            f"ETS: фолд {index}/{fold_count}",
        )
        report, fold_warnings = _fold_report(
            snapshot,
            fold,
            keys,
            method=method,
            allow_yearly_seasonality=allow_yearly,
        )
        fold_reports.append(report)
        warnings_list.extend(fold_warnings)
    report_progress(progress, 82, "ETS: итоговый прогноз")
    forecast_rows, totals, forecast_warnings = _final_forecast(
        source_daily,
        entity_keys,
        keys,
        anchor,
        horizon_weeks,
        metric,
        allow_yearly_seasonality=allow_yearly,
        method=method,
    )
    warnings_list.extend(forecast_warnings)
    if metadata.get("sampling", {}).get("illustrative"):
        warnings_list.append(
            "ETS использует ту же иллюстративную выборку сущностей, что и LightGBM"
        )
    wape_values = [item["metrics"]["wape"] for item in fold_reports]
    mase_values = [item["metrics"]["mase"] for item in fold_reports]
    mae_values = [item["metrics"]["mae"] for item in fold_reports]
    overall = {
        "wape": float(np.nanmean(wape_values)) if wape_values else math.nan,
        "mase": float(np.nanmean(mase_values)) if mase_values else math.nan,
        "mae": float(np.nanmean(mae_values)) if mae_values else math.nan,
        "folds": len(fold_reports),
    }
    output = f"{paths['evaluations']}/{selected}_ets.json"
    payload = {
        "run_id": selected,
        "model": "ets",
        "method": method,
        "role": "benchmark_fallback",
        "metric": metric,
        "as_of": anchor.strftime("%Y-%m-%d"),
        "horizon_weeks": horizon_weeks,
        "weekly_aggregation": "7-day buckets ending at fold train_end or as_of",
        "seasonality_rule": {
            "period_weeks": SEASONAL_PERIODS,
            "min_history_weeks": MIN_SEASONAL_WEEKS,
            "short_history_index": 1.0,
            "yearly_seasonality_enabled": allow_yearly,
            "sufficiency_mode": (suff.get('verdict') or {}).get('selected_mode'),
        },
        "folds": fold_reports,
        "metrics": overall,
        "forecast": forecast_rows,
        "totals": totals,
        "warnings": warnings_list,
    }
    report_progress(progress, 97, "ETS: запись отчёта")
    write_json_atomic(output, payload)
    report_progress(progress, 100, "ETS: готово")
    rows = [
        {
            "run_id": selected,
            "WAPE (среднее)": overall["wape"],
            "MASE (среднее)": overall["mase"],
            "фолдов": overall["folds"],
            "серий в прогнозе": int(entity_keys.shape[0]),
            "файл": output,
        }
    ]
    return {
        "title": "ETS-бенчмарк",
        "rows": rows,
        "warnings": warnings_list,
        "run_id": selected,
        "output": output,
        "metrics": overall,
        "metadata": {
            "run_id": selected,
            "as_of": payload["as_of"],
            "metric": metric,
            "horizon_weeks": horizon_weeks,
            "forecast_rows": len(forecast_rows),
            "output": output,
        },
    }
