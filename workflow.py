from __future__ import annotations

"""Общие последовательности команд для CLI и графического интерфейса."""

from typing import Any

import pandas as pd

from baseline import build_baseline
from ml.progress import ProgressCallback
from disaggregate import disaggregate
from src.sufficiency import run_sufficiency as _run_sufficiency
from ml.returns import run_returns_model_selection as _run_returns_model_selection
from seasonality import build_forecast, compute_indices
from storage import (
    load_version,
    load_yaml_config,
    next_version_id,
    read_fact,
    read_json,
    resolve_writable,
    save_version,
    write_excel,
    write_json_atomic,
)
from validators import build_validation_report

Result = dict[str, Any]


def make_result(
    title: str,
    rows: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
    notes: list[str] | None = None,
    **extra: Any,
) -> Result:
    """Формирует единый контракт результата для CLI и GUI."""
    payload: Result = {
        "title": title,
        "rows": list(rows or []),
        "warnings": list(warnings or []),
        "notes": list(notes or []),
    }
    payload.update(extra)
    return payload

def prepare_ml_config(
    config_path: str = "configs/model.yaml",
    overrides: dict[str, Any] | None = None,
) -> str:
    """Создаёт эффективный ML-конфиг с переопределениями из GUI."""
    config = load_yaml_config(config_path)
    if not isinstance(config, dict):
        raise ValueError(f"ML-конфиг должен быть mapping: {config_path}")
    clean = {key: value for key, value in (overrides or {}).items() if value is not None}
    if not clean:
        return config_path
    model = dict(config.get("model") or {})
    promo_profile = dict(model.get("promo_profile") or {})
    forecast = dict(config.get("forecast") or {})
    bias_correction = dict(forecast.get("bias_correction") or {})
    ensemble = dict(forecast.get("ensemble") or {})
    if "promo_mode" in clean:
        model["promo_mode"] = str(clean["promo_mode"])
    if "promo_profile_source" in clean:
        promo_profile["source"] = str(clean["promo_profile_source"])
    if "promo_profile_window_days" in clean:
        promo_profile["window_days"] = int(clean["promo_profile_window_days"])
    if "bias_correction_enabled" in clean:
        bias_correction["enabled"] = bool(clean["bias_correction_enabled"])
    if "bias_correction_folds" in clean:
        bias_correction["folds"] = max(0, int(clean["bias_correction_folds"]))
    if "bias_correction_clip_min" in clean:
        bias_correction["clip_min"] = float(clean["bias_correction_clip_min"])
    if "bias_correction_clip_max" in clean:
        bias_correction["clip_max"] = float(clean["bias_correction_clip_max"])
    if "ensemble_enabled" in clean:
        ensemble["enabled"] = bool(clean["ensemble_enabled"])
    if "ensemble_weight_mode" in clean:
        ensemble["weight_mode"] = str(clean["ensemble_weight_mode"])
    if "ensemble_fixed_weight" in clean:
        ensemble["fixed_weight"] = float(clean["ensemble_fixed_weight"])
    model["promo_profile"] = promo_profile
    config["model"] = model
    if bias_correction:
        forecast["bias_correction"] = bias_correction
    if ensemble:
        forecast["ensemble"] = ensemble
    if bias_correction or ensemble:
        config["forecast"] = forecast
    path = resolve_writable("data/.ml_config_effective.yaml")
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("Для сохранения ML-конфига требуется PyYAML") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return str(path)


def _register_ml_run(
    run_id: str | None,
    config_path: str,
    status: str | None,
) -> dict[str, Any]:
    """Регистрирует ML-запуск и не маскирует ошибки реестра."""
    if not run_id:
        raise ValueError("ML-команда не вернула run_id")
    from src.registry import register_run

    try:
        return register_run(run_id, config_path=config_path, status=status)
    except Exception as exc:
        raise ValueError(
            f"Не удалось зарегистрировать ML-запуск {run_id}: {exc}"
        ) from exc


def parameter(params: dict[str, Any], key: str, config: dict[str, Any]) -> Any:
    """Берёт значение параметра из ввода, затем из секции defaults конфига."""
    value = params.get(key)
    return config["defaults"][key] if value is None else value


def run_ingest(
    config: dict[str, Any],
    input_path: str | None = None,
    sheet: str | int | None = None,
) -> Result:
    """Читает факт и сохраняет нормализованный JSON."""
    source = input_path or config["paths"]["input"]
    frame = read_fact(source, config, sheet=sheet)
    write_json_atomic(
        config["paths"]["fact"],
        {"source": source, "row_count": int(len(frame)), "rows": frame.to_dict("records")},
    )
    rows = [{"файл": source, "строк": len(frame), "колонок": len(frame.columns)}]
    return make_result("Ингест факта", rows)


def run_baseline(
    config: dict[str, Any],
    weeks: int,
    exclude_promo: bool,
    metric: str,
) -> Result:
    """Строит и сохраняет базовую линию."""
    payload = read_json(config["paths"]["fact"])
    result = build_baseline(
        pd.DataFrame(payload["rows"]),
        config,
        metric=metric,
        exclude_promo=exclude_promo,
        weeks=weeks,
    )
    write_json_atomic(config["paths"]["baseline"], result)
    rows = [{
        "метрика": result["metric"],
        "без промо": result["exclude_promo"],
        "строк": result["row_count"],
        "недель запрошено": weeks,
    }]
    return make_result("Базовая линия", rows, result["warnings"])


def run_season(config: dict[str, Any], method: str, period: str) -> Result:
    """Рассчитывает и сохраняет сезонные индексы."""
    expected = config["seasonality"]
    if method != expected["method"]:
        raise ValueError(f"Неподдерживаемый метод сезонности: {method}")
    if period != expected["period"]:
        raise ValueError(f"Неподдерживаемый период: {period}")
    result = compute_indices(read_json(config["paths"]["baseline"]), config)
    write_json_atomic(config["paths"]["seasonality"], result)
    rows = [
        {"неделя": week, "индекс": value}
        for week, value in list(result["indices"].items())[:12]
    ]
    return make_result(f"Сезонные индексы ({result['status']})", rows, result["warnings"])


def run_forecast(
    config: dict[str, Any],
    horizon: str,
    level: str,
    version_id: str | None = None,
) -> Result:
    """Строит версию прогноза и сохраняет её локально."""
    baseline = read_json(config["paths"]["baseline"])
    warnings: list[str] = []
    seasonality: dict[str, Any] = {}
    try:
        seasonality = read_json(config["paths"]["seasonality"])
    except ValueError:
        warnings.append("Сезонные индексы не найдены, применён коэффициент 1.0")
    version = version_id or next_version_id(config)
    result = build_forecast(baseline, seasonality, config, horizon, level, version)
    save_version(result, config)
    write_json_atomic(f"{config['paths']['data']}/forecast_{horizon}.json", result)
    rows = [{
        "version_id": result["version_id"],
        "created_at": result["created_at"],
        "horizon": result["horizon"],
        "level": result["level"],
        "status": result["status"],
        "строк": result["row_count"],
    }]
    return make_result(
        "Прогноз",
        rows,
        warnings + list(result["warnings"]),
        version_id=result["version_id"],
    )


def run_disaggregate(
    config: dict[str, Any],
    from_horizon: str,
    to_horizon: str,
    method: str,
) -> Result:
    """Дезагрегирует прогноз и возвращает суммы по интервалам."""
    plan = read_json(f"{config['paths']['data']}/forecast_{from_horizon}.json")
    baseline = read_json(config["paths"]["baseline"])
    result = disaggregate(
        plan,
        baseline,
        config,
        from_horizon=from_horizon,
        to_horizon=to_horizon,
        method=method,
    )
    write_json_atomic(f"{config['paths']['data']}/plan_{to_horizon}.json", result)
    rows = [
        {"ведро": bucket["bucket"], "с": bucket["start"], "по": bucket["end"], "сумма": bucket["total"]}
        for bucket in result["buckets"]
    ]
    return make_result(
        f"Дезагрегация {from_horizon} -> {to_horizon}",
        rows,
        result["warnings"],
        [f"Контроль суммы: {result['total']}"],
    )


def run_validate(config: dict[str, Any], checks: str, metric: str) -> Result:
    """Проверяет данные, пишет отчёт и возвращает таблицу проверок."""
    supported = {"hierarchy", "sums", "duplicates", "continuity", "nonnegative"}
    requested = {name.strip() for name in checks.split(",") if name.strip()}
    unknown = requested - supported
    if unknown:
        raise ValueError(f"Неизвестные проверки: {', '.join(sorted(unknown))}")
    payload = read_json(config["paths"]["fact"])
    report = build_validation_report(pd.DataFrame(payload["rows"]), config, metric)
    write_json_atomic(config["paths"]["report"], report)
    rows = [
        {
            "проверка": check["name"],
            "статус": check["status"],
            "проблем": len(check["issues"]),
            "сообщение": check["message"],
        }
        for check in report["checks"]
    ]
    notes = [
        f"РАСХОЖДЕНИЕ: {issue['parent']} -> {issue['child']}: {issue['difference']}"
        for check in report["checks"]
        if check["name"] == "hierarchy"
        for issue in check["issues"]
    ]
    notes.append(f"Итог: {report['status']}")
    return make_result("Валидация данных", rows, notes=notes)


def run_export(config: dict[str, Any], version_id: str, export_format: str) -> Result:
    """Экспортирует выбранную версию плана."""
    if export_format != "xlsx":
        raise ValueError(f"Неподдерживаемый формат экспорта: {export_format}")
    version = load_version(version_id, config)
    frame = pd.DataFrame(version["rows"])
    path = write_excel(f"{config['paths']['exports']}/{version_id}.xlsx", frame)
    rows = [{"версия": version_id, "файл": str(path), "строк": len(frame)}]
    return make_result("Экспорт", rows)


def run_ml_features(
    config_path: str = "configs/model.yaml",
    input_path: str | None = None,
    as_of: str | None = None,
    metric: str | None = None,
    overrides: dict[str, Any] | None = None,
    progress: ProgressCallback | None = None,
) -> Result:
    """Строит и сохраняет point-in-time ML-признаки."""
    from src.features import run_features

    effective = prepare_ml_config(config_path, overrides)
    extra = {"progress": progress} if progress is not None else {}
    payload = run_features(
        input_path,
        as_of,
        metric=metric,
        config_path=effective,
        **extra,
    )
    metadata = payload.get("metadata") or {}
    notes: list[str] = []
    if metadata.get("output"):
        notes.append(f"Файл: {metadata['output']}")
    if metadata.get("schema"):
        notes.append(f"Схема: {metadata['schema']}")
    return make_result(
        str(payload.get("title", "ML-признаки")),
        payload.get("rows"),
        payload.get("warnings"),
        notes,
        metadata=metadata,
        config_path=effective,
    )


def run_ml_sufficiency(
    config: dict[str, Any],
    input_path: str | None = None,
    config_path: str = "configs/model.yaml",
) -> Result:
    """Проверяет достаточность истории и сохраняет verdict/coverage."""
    result = _run_sufficiency(input_path=input_path, config_path=config_path)
    verdict = result.get("verdict", {})
    regime = verdict.get("regime", {})
    rows = [{
        "режим": verdict.get("selected_mode"),
        "дней": verdict.get("calendar_days"),
        "2022-2024": "да" if verdict.get("continuity_2022_2024") else "нет",
        "ML": "да" if regime.get("ml_allowed") else "нет",
        "lag_364": "да" if regime.get("allow_yearly_lag") else "нет",
        "ETS_годовая_сезонность": "да" if regime.get("allow_ets_yearly_seasonality") else "нет",
        "coverage": result["artifacts"]["history_coverage"],
        "verdict": result["artifacts"]["sufficiency_verdict"],
    }]
    notes = [f"Режим выбран автоматически: {verdict.get('selected_mode')}"]
    if verdict.get("override", {}).get("applied"):
        notes.append("Применено ослабление порогов из registry.decisions")
    return make_result("Sufficiency", rows, result.get("warnings", []), notes, metadata=result.get("metadata"))

def run_ml_returns(
    config: dict[str, Any],
    *,
    cleaned_fact_path: str | None = None,
    excluded_rows_path: str | None = None,
    posthoc_report_path: str | None = None,
) -> Result:
    """Выбирает класс модели возвратов по MASE/MAE и пишет артефакты."""
    del config
    result = _run_returns_model_selection(
        cleaned_fact_path=cleaned_fact_path or "data/cleaned_fact.parquet",
        excluded_rows_path=excluded_rows_path or "data/excluded_rows.parquet",
        posthoc_report_path=posthoc_report_path,
    )
    rows = [{
        "selected_model": result.get("selected_model"),
        "rows_returns": result.get("rows_returns"),
        "rows_weekly": result.get("rows_weekly"),
        "routing_rows": result.get("rows_routing"),
        "choice_md": result["artifacts"]["returns_model_choice_md"],
        "routing": result["artifacts"]["routing_returns_parquet"],
    }]
    notes = ["Выбор по MASE/MAE; WAPE не используется как единственный критерий."]
    return make_result("Returns model choice", rows, notes=notes, metadata=result.get("evaluation", {}))



def run_ml_train(
    config_path: str = "configs/model.yaml",
    seed: int = 42,
    input_path: str | None = None,
    metric: str | None = None,
    as_of: str | None = None,
    overrides: dict[str, Any] | None = None,
    progress: ProgressCallback | None = None,
) -> Result:
    """Обучает ML-модель, регистрирует запуск и возвращает run_id и метрики."""
    from ml.train import train_run

    effective = prepare_ml_config(config_path, overrides)
    extra = {"progress": progress} if progress is not None else {}
    payload = train_run(
        config_path=effective,
        seed=seed,
        input_path=input_path,
        metric=metric,
        as_of=as_of,
        **extra,
    )
    _register_ml_run(payload.get("run_id"), effective, "trained")
    return make_result(
        str(payload.get("title", "ML-обучение")),
        payload.get("rows"),
        payload.get("warnings"),
        payload.get("notes"),
        run_id=payload.get("run_id"),
        metadata=payload.get("metadata"),
        config_path=effective,
    )


def run_ml_ets(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
    input_path: str | None = None,
    progress: ProgressCallback | None = None,
) -> Result:
    """Считает ETS-бенчмарк, обновляет реестр и возвращает сводку."""
    from src.ets import run_ets

    extra = {"progress": progress} if progress is not None else {}
    payload = run_ets(
        run_id=run_id,
        config_path=config_path,
        input_path=input_path,
        **extra,
    )
    selected = payload.get("run_id")
    _register_ml_run(selected, config_path, None)
    output = str(payload.get("output", ""))
    notes = [f"Файл: {output}"] if output else []
    metadata = payload.get("metadata") or {}
    if metadata.get("as_of"):
        notes.append(f"Срез: {metadata['as_of']}")
    if metadata.get("horizon_weeks"):
        notes.append(f"Горизонт: {metadata['horizon_weeks']} нед.")
    return make_result(
        str(payload.get("title", "ETS-бенчмарк")),
        payload.get("rows"),
        payload.get("warnings"),
        notes,
        run_id=selected,
        output=output,
        metrics=payload.get("metrics"),
        metadata=metadata,
    )


def run_ml_evaluate(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
    segments: str | list[str] | None = None,
    progress: ProgressCallback | None = None,
    overrides: dict[str, Any] | None = None,
) -> Result:
    """Оценивает ML-модель и возвращает таблицу метрик."""
    from ml.evaluate import evaluate_run

    effective = prepare_ml_config(config_path, overrides)
    extra = {"progress": progress} if progress is not None else {}
    report = evaluate_run(run_id, segments or [], effective, **extra)
    selected = report.get("run_id")
    return make_result(
        "ML-оценка",
        report.get("rows"),
        report.get("warnings"),
        [f"Отчёт: data/evaluations/{selected}.json"],
        run_id=selected,
        config_path=effective,
    )


def run_ml_promo_split_report(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> Result:
    """Считает WAPE/BIAS раздельно для promo и nonpromo строк (канон B)."""
    import pandas as pd

    from storage import read_json, read_parquet, read_yaml_config, resolve_writable

    model_config = read_yaml_config(prepare_ml_config(config_path, overrides))
    paths = model_config["paths"]
    selected = str(run_id or read_json(paths["latest_model"])["run_id"]).strip()
    pred = read_parquet(resolve_writable(f"{paths['models']}/{selected}/fold_predictions.parquet"))

    def _wape(actual: pd.Series, pred_col: pd.Series) -> float | None:
        y = pd.to_numeric(actual, errors="coerce").fillna(0.0)
        yh = pd.to_numeric(pred_col, errors="coerce").fillna(0.0)
        denom = float(y.abs().sum())
        return None if denom == 0 else float((y - yh).abs().sum() / denom * 100.0)

    def _bias(actual: pd.Series, pred_col: pd.Series) -> float | None:
        y = pd.to_numeric(actual, errors="coerce").fillna(0.0)
        yh = pd.to_numeric(pred_col, errors="coerce").fillna(0.0)
        denom = float(y.abs().sum())
        return None if denom == 0 else float((yh - y).sum() / denom * 100.0)

    rows = []
    for name, part in (
        ("all_rows", pred),
        ("nonpromo_rows", pred[pred.get("is_promo", 0).fillna(0).astype(int) == 0]),
        ("promo_rows", pred[pred.get("is_promo", 0).fillna(0).astype(int) == 1]),
    ):
        if part.empty:
            continue
        rows.append(
            {
                "slice": name,
                "rows": int(len(part)),
                "sum_y_true": float(pd.to_numeric(part["y_true"], errors="coerce").fillna(0).sum()),
                "gross_wape_pct": _wape(part["y_true"], part["y_pred"]),
                "gross_bias_pct": _bias(part["y_true"], part["y_pred"]),
                "nonpromo_wape_pct": _wape(part["y_true_nonpromo"], part["y_pred_nonpromo"]) if "y_true_nonpromo" in part and "y_pred_nonpromo" in part else None,
                "nonpromo_bias_pct": _bias(part["y_true_nonpromo"], part["y_pred_nonpromo"]) if "y_true_nonpromo" in part and "y_pred_nonpromo" in part else None,
            }
        )
    return make_result(
        "ML-качество promo/nonpromo",
        rows,
        [],
        [f"Run: {selected}", "Раздельная отчётность promo/nonpromo (решение B)."],
        run_id=selected,
        config_path=prepare_ml_config(config_path, overrides),
    )


def run_ml_bias_report(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
    horizon: str = "6w",
    segments: str | list[str] | None = None,
) -> Result:
    """Считает смещение прогноза относительно факта после среза."""
    from ml.bias import bias_report_run

    report = bias_report_run(
        run_id=run_id,
        config_path=config_path,
        horizon=horizon,
        segments=segments,
    )
    rows = list(report.get("rows", []))
    rows.extend(
        {
            "срез": "сегмент",
            "горизонт": item.get("segment"),
            "строк сравнения": item.get("rows"),
            "факт": item.get("actual"),
            "прогноз": item.get("forecast"),
            "bias": item.get("bias"),
            "WAPE": item.get("wape"),
            "MAE": "",
            "RMSE": "",
        }
        for item in report.get("segments", [])
    )
    return make_result(
        "Смещение после среза",
        rows,
        report.get("warnings"),
        [f"Отчёт: {report.get('output')}"] if report.get("output") else [],
        run_id=report.get("run_id"),
        output=report.get("output"),
    )

def run_ml_noise_floor(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
    progress: ProgressCallback | None = None,
) -> Result:
    """Диагностика шума/пола WAPE (M1/M2/M3 proxy). Не меняет модель/метрику."""
    from ml.noise_floor import run_noise_floor
    from src import registry

    report = run_noise_floor(run_id=run_id, config=config_path, progress=progress)
    selected = str(report.get("run_id") or "")
    # register artifacts (best-effort, local)
    try:
        db = "data/registry.sqlite"
        for kind, path in [
            ("noise_floor_v3_json", f"reports/{selected}/noise_floor_v3.json"),
            ("noise_floor_v3_md", f"reports/{selected}/noise_floor_v3.md"),
        ]:
            if resolve_writable(path).is_file():
                registry.add_artifact(selected, kind, path, db_relative=db)
        existing = registry._decisions(selected, db)
        if not any(d.get("decision") == "noise_floor_diagnostic_proxy" for d in existing):
            registry.add_decision(
                selected,
                "noise_floor_diagnostic_proxy",
                "codex",
                "Noise-floor diagnostic (M1/M2/M3 proxy) computed locally; no model/metric/threshold change. Achievability 35%: NOT_PROVEN_EITHER_WAY.",
                db_relative=db,
            )
    except Exception:
        pass
    m1 = report.get("m1", {})
    m2 = report.get("m2", {})
    m3 = report.get("m3", {})
    rows = [
        {"метрика": "WAPE %", "значение": report.get("wape_pct")},
        {"метрика": "BIAS %", "значение": report.get("bias_pct")},
        {"метрика": "Алгебраический пол (WAPE-|BIAS|) %", "значение": report.get("algebraic_floor_wape_minus_abs_bias_pct")},
        {"метрика": "M1 replica total % (seasonal proxy)", "значение": m1.get("wape_total_pct")},
        {"метрика": "M1 coverage %", "значение": m1.get("coverage_pct")},
        {"метрика": "M2 realized q50 %", "значение": m2.get("realized_q50_wape_pct")},
        {"метрика": "M2 coverage/PIT (см. JSON)", "значение": (m2.get("coverage") or [{}])[1].get("empirical") if isinstance(m2.get("coverage"), list) and len(m2.get("coverage"))>1 else None},
        {"метрика": "M3 reference total % (upper proxy, если есть)", "значение": m3.get("reference_m3_total_pct")},
    ]
    notes = [
        "Диагностика proxy: не доказано достижимо / не доказано недостижимо (35%).",
        f"JSON: {report.get('out_json')}",
        f"MD: {report.get('out_md')}",
    ]
    warnings = []
    if m1.get("status") != "ok":
        warnings.append(f"M1: {m1.get('status')} ({m1.get('reason','')})")
    if m2.get("status") != "ok":
        warnings.append(f"M2: {m2.get('status')} ({m2.get('reason','')})")
    return make_result(
        "Диагностика шума/пола WAPE (M1–M3)",
        rows,
        warnings,
        notes,
        run_id=selected,
        output=report.get("out_json"),
    )



def run_ml_dust_report(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
) -> Result:
    '''Считает dust (прогноз на нулевых фактах) по fold_predictions.'''
    from ml.bias import dust_report_from_fold_predictions

    report = dust_report_from_fold_predictions(run_id=run_id, config_path=config_path)
    rows = [{
        "run_id": report.get("run_id"),
        "rows": report.get("rows"),
        "zero_actual_rows": report.get("zero_actual_rows"),
        "nonzero_actual_rows": report.get("nonzero_actual_rows"),
        "dust_share": report.get("dust_share_of_forecast"),
        "bias_total": report.get("bias_total"),
        "bias_nonzero": report.get("bias_nonzero_actual"),
        "wape_nonzero": report.get("wape_nonzero_actual"),
        "forecast_on_zero": report.get("forecast_sum_on_zero_actual"),
    }]
    return make_result(
        "Dust-диагностика (fold predictions)",
        rows,
        [],
        [f"Отчёт: {report.get('output')}"] if report.get("output") else [],
        run_id=report.get("run_id"),
        output=report.get("output"),
    )


def run_ml_monthly_backtest(
    config_path: str = "configs/model_monthly.yaml",
    run_id: str | None = None,
    threshold: float | None = None,
    progress: ProgressCallback | None = None,
) -> Result:
    """Оценивает monthly KPI портфеля и возвращает PASS/FAIL."""
    from ml.monthly import run_monthly_backtest

    effective = config_path
    report = run_monthly_backtest(
        config_path=effective,
        run_id=run_id,
        threshold=threshold,
        progress=progress,
    )
    portfolio = report.get("portfolio_month") or {}
    category = report.get("category_month") or {}
    rows = [
        {
            "уровень": "портфель × месяц",
            "WAPE mean": portfolio.get("wape_mean"),
            "WAPE pooled": portfolio.get("wape_pooled"),
            "Bias mean": portfolio.get("bias_mean"),
            "Порог": portfolio.get("acceptance_max"),
            "Статус": str(portfolio.get("status", "—")).upper(),
        }
    ]
    if category:
        rows.append(
            {
                "уровень": "категория × месяц",
                "WAPE mean": category.get("wape_mean"),
                "WAPE pooled": category.get("wape_pooled"),
                "Bias mean": category.get("bias_mean"),
                "Порог": "диагностика",
                "Статус": "INFO",
            }
        )
    notes = [
        f"Отчёт: {report.get('output')}",
        "Цель 5% относится к уровню портфель × месяц (mean-of-fold и pooled).",
    ]
    return make_result(
        "Monthly backtest",
        rows,
        report.get("warnings"),
        notes,
        run_id=report.get("run_id"),
        config_path=effective,
        metadata=report,
    )


def run_ml_metric_choice(
    units_run_id: str,
    kg_run_id: str,
    config_path: str = "configs/model.yaml",
) -> Result:
    """Сравнивает WAPE уже оценённых запусков metric=units и metric=kg."""
    from ml.evaluate import write_metric_choice_from_runs

    effective = prepare_ml_config(config_path)
    payload = write_metric_choice_from_runs(units_run_id, kg_run_id, effective)
    return make_result(
        "Сравнение метрик шт/кг",
        [],
        [],
        [f"Отчёт: {payload['path']}", f"Решение: {payload['choice']}"],
        config_path=effective,
        metadata=payload,
    )


def run_ml_predict(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
    horizon: str = "6w",
    level: str | list[str] | None = None,
    input_path: str | None = None,
    as_of: str | None = None,
    progress: ProgressCallback | None = None,
    overrides: dict[str, Any] | None = None,
) -> Result:
    """Строит ML-прогноз, регистрирует запуск и возвращает недельную сводку."""
    from ml.predict import predict_run

    effective = prepare_ml_config(config_path, overrides)
    extra = {"progress": progress} if progress is not None else {}
    payload = predict_run(
        run_id=run_id,
        horizon=horizon,
        level=level,
        config_path=effective,
        input_path=input_path,
        as_of=as_of,
        **extra,
    )
    output = str(payload.get("output", ""))
    selected = payload.get("metadata", {}).get("run_id")
    _register_ml_run(selected, effective, "completed")
    return make_result(
        str(payload.get("title", "ML-прогноз")),
        payload.get("rows"),
        payload.get("warnings"),
        [f"Файл: {output}"] if output else [],
        run_id=selected,
        output=output,
        config_path=effective,
    )


def run_ml_audit(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
    checks: str | list[str] | None = None,
    progress: ProgressCallback | None = None,
    overrides: dict[str, Any] | None = None,
) -> Result:
    """Проверяет ML-модель на утечки и возвращает статусы проверок."""
    from ml.leakage_audit import audit_run

    effective = prepare_ml_config(config_path, overrides)
    extra = {"progress": progress} if progress is not None else {}
    report = audit_run(run_id, checks, effective, **extra)
    rows = [
        {"проверка": name, "статус": value.get("status")}
        for name, value in report.get("checks", {}).items()
    ]
    selected = report.get("run_id")
    return make_result(
        "ML-аудит утечек",
        rows,
        report.get("warnings"),
        [
            f"Отчёт: data/audits/{selected}_leakage.json",
            f"Итог: {report.get('status')}",
        ],
        run_id=selected,
        status=report.get("status"),
        critical=report.get("critical", []),
        config_path=effective,
    )


def run_ml_export(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
    output: str | None = None,
    horizon: str | None = None,
    max_rows: int | None = None,
    progress: ProgressCallback | None = None,
    overrides: dict[str, Any] | None = None,
) -> Result:
    """Экспортирует обучение и прогноз ML в Excel и возвращает сводку."""
    from ml.export import export_run

    effective = prepare_ml_config(config_path, overrides)
    extra = {"progress": progress} if progress is not None else {}
    payload = export_run(
        run_id=run_id,
        config_path=effective,
        output=output,
        horizon=horizon,
        max_rows=max_rows,
        **extra,
    )
    return make_result(
        str(payload.get("title", "ML-экспорт")),
        payload.get("rows"),
        payload.get("warnings"),
        payload.get("notes"),
        run_id=payload.get("run_id"),
        output=payload.get("output"),
        config_path=effective,
    )


def run_ml_quick_forecast(
    config_path: str = "configs/model.yaml",
    seed: int = 42,
    input_path: str | None = None,
    metric: str | None = None,
    as_of: str | None = None,
    horizon: str = "6w",
    level: str | list[str] | None = None,
    overrides: dict[str, Any] | None = None,
    progress: ProgressCallback | None = None,
) -> Result:
    """Обучает модель и строит прогноз одним действием для обычного пользователя."""
    if progress is not None:
        progress(0, "Шаг 1 из 2: обучение модели")
    train = run_ml_train(
        config_path=config_path,
        seed=seed,
        input_path=input_path,
        metric=metric,
        as_of=as_of,
        overrides=overrides,
        progress=progress,
    )
    run_id = str(train.get("run_id") or "")
    if not run_id:
        raise ValueError("Обучение не вернуло run_id")
    if progress is not None:
        progress(0, "Шаг 2 из 2: построение прогноза")
    forecast = run_ml_predict(
        config_path=config_path,
        run_id=run_id,
        horizon=horizon,
        level=level,
        input_path=input_path,
        as_of=as_of,
        progress=progress,
        overrides=overrides,
    )
    rows = list(forecast.get("rows", []))
    notes = [
        f"Run ID: {run_id}",
        *[str(note) for note in forecast.get("notes", [])],
    ]
    train_rows = train.get("rows", [])
    if train_rows:
        notes.append(f"Обучение: {len(train_rows)} строк метрик")
    return make_result(
        "Прогноз готов",
        rows,
        list(train.get("warnings", [])) + list(forecast.get("warnings", [])),
        notes,
        run_id=run_id,
        output=forecast.get("output"),
        config_path=forecast.get("config_path", config_path),
        train=train,
        forecast=forecast,
    )


def load_dashboard(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
) -> dict[str, Any]:
    """Возвращает данные ML-дашборда для GUI без запуска сервера."""
    from src.report import build_dashboard_context

    return build_dashboard_context(config_path, run_id=run_id)


def export_dashboard(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
    output_dir: str | None = None,
) -> Result:
    """Генерирует автономный HTML-дашборд и возвращает путь к файлу."""
    from src.report import generate_static_dashboard

    payload = generate_static_dashboard(
        config_path, run_id=run_id, output_dir=output_dir
    )
    html = str(payload.get("html", ""))
    return make_result(
        "ML-дашборд",
        [
            {
                "run_id": payload.get("selected"),
                "запусков": payload.get("runs"),
                "приёмка": payload.get("acceptance_status"),
                "файл": html,
            }
        ],
        notes=[f"Файл: {html}"] if html else [],
        html=html,
        output=html,
        selected=payload.get("selected"),
        acceptance_status=payload.get("acceptance_status"),
        runs=payload.get("runs"),
    )


def _has_forecast(run_id: str, paths: dict[str, Any]) -> bool:
    """Проверяет наличие Parquet-прогноза выбранного запуска."""
    forecasts = str(paths.get("forecasts", "data/forecasts"))
    try:
        return resolve_writable(
            f"{forecasts}/{run_id}/forecast_6w.parquet"
        ).is_file()
    except ValueError:
        return False


def _dashboard_choice(
    run_id: str,
    source: str,
    registered: bool,
    paths: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    """Формирует описание выбранного запуска для дашборда."""
    forecast = _has_forecast(run_id, paths)
    items = list(warnings)
    if not forecast:
        items.append(
            f"У запуска {run_id} нет forecast_6w.parquet: "
            "вкладка «Прогноз» будет пустой"
        )
    return {
        "run_id": run_id,
        "source": source,
        "registered": registered,
        "forecast": forecast,
        "warnings": items,
    }


def resolve_dashboard_run(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
) -> dict[str, Any]:
    """Выбирает зарегистрированный запуск для дашборда.

    Явный ``run_id`` должен присутствовать в реестре. Без явного значения
    приоритет такой: latest-модель из реестра с прогнозом, latest-запуск
    реестра с прогнозом, latest-запуск реестра, latest-модель при пустом
    реестре.

    Args:
        config_path: конфигурация модели.
        run_id: необязательный явный идентификатор запуска.

    Returns:
        Словарь с ``run_id``, источником выбора, признаками регистрации
        и наличия прогноза, а также предупреждениями.

    Raises:
        ValueError: запуск не найден или нет ни модели, ни реестра.
    """
    from src import dashboard_data

    config = load_yaml_config(config_path, required=("paths",))
    paths = config["paths"]
    runs = dashboard_data.read_runs(paths)
    if run_id:
        selected = dashboard_data.resolve_run(runs, run_id)
        return _dashboard_choice(selected, "explicit", True, paths, [])

    registered = {
        str(row.get("run_id"))
        for row in runs
        if row.get("run_id")
    }
    warnings: list[str] = []
    latest_id: str | None = None
    try:
        latest = read_json(str(paths.get("latest_model", "data/models/latest.json")))
    except ValueError:
        latest = None
    if isinstance(latest, dict) and latest.get("run_id"):
        latest_id = str(latest["run_id"])

    if latest_id:
        if latest_id not in registered:
            warnings.append(
                f"Последняя модель {latest_id} не зарегистрирована в registry.sqlite"
            )
        elif _has_forecast(latest_id, paths):
            return _dashboard_choice(
                latest_id, "latest_model", True, paths, warnings
            )
        else:
            warnings.append(
                f"У последней модели {latest_id} нет прогноза; выбран другой запуск"
            )

    for row in runs:
        candidate = str(row.get("run_id") or "")
        if candidate and _has_forecast(candidate, paths):
            return _dashboard_choice(
                candidate, "registry", True, paths, warnings
            )

    if runs:
        selected = str(runs[0].get("run_id"))
        return _dashboard_choice(selected, "registry", True, paths, warnings)

    if latest_id:
        return _dashboard_choice(
            latest_id, "latest_model_fallback", False, paths, warnings
        )

    raise ValueError(
        "Нет зарегистрированных запусков и обученной модели: "
        "выполните ml-train, затем register_run"
    )


def run_dashboard(
    config_path: str = "configs/model.yaml",
    run_id: str | None = None,
    output_dir: str | None = None,
) -> Result:
    """Находит запуск, генерирует HTML-дашборд и возвращает его идентификатор."""
    resolved = resolve_dashboard_run(config_path, run_id)
    selected = str(resolved["run_id"])
    query_run_id = selected if resolved["registered"] else None
    exported = export_dashboard(config_path, query_run_id, output_dir)
    final_id = str(exported.get("selected") or selected)
    html = str(exported.get("html") or "")
    rows = [
        {
            "run_id": final_id,
            "источник": resolved["source"],
            "реестр": "да" if resolved["registered"] else "нет",
            "прогноз": "да" if resolved["forecast"] else "нет",
            "приёмка": exported.get("acceptance_status"),
            "файл": html,
        }
    ]
    return make_result(
        "ML-дашборд",
        rows,
        resolved["warnings"] + exported.get("warnings", []),
        [f"Файл: {html}"] if html else [],
        run_id=final_id,
        html=html,
        output=html,
        selected=final_id,
        source=resolved["source"],
        registered=resolved["registered"],
        forecast=resolved["forecast"],
        acceptance_status=exported.get("acceptance_status"),
        runs=exported.get("runs"),
    )


def run_full_cycle(
    config: dict[str, Any],
    params: dict[str, Any],
    progress: Callable[[int, str], None] | None = None,
) -> list[Result]:
    """Выполняет полный цикл от ингеста до экспорта.

    Args:
        config: конфигурация приложения.
        params: параметры GUI/CLI.
        progress: необязательный callback ``(percent, message)``.

    Returns:
        Результаты всех этапов в порядке выполнения.
    """

    def emit(percent: int, message: str) -> None:
        """Сообщает прогресс, если callback передан."""
        if progress is not None:
            progress(percent, message)

    emit(0, "Полный цикл: запуск")
    results = [
        run_ingest(
            config,
            parameter(params, "input", config),
            params.get("sheet"),
        )
    ]
    emit(14, "Полный цикл: данные загружены")
    results.append(
        run_baseline(
            config,
            int(parameter(params, "weeks", config)),
            bool(parameter(params, "exclude_promo", config)),
            str(parameter(params, "metric", config)),
        )
    )
    emit(28, "Полный цикл: базовая линия")
    results.append(
        run_season(
            config,
            str(parameter(params, "method", config)),
            str(parameter(params, "period", config)),
        )
    )
    emit(42, "Полный цикл: сезонность")
    results.append(
        run_forecast(
            config,
            str(parameter(params, "horizon", config)),
            str(parameter(params, "level", config)),
            params.get("version_id"),
        )
    )
    emit(62, "Полный цикл: прогноз")
    results.append(
        run_disaggregate(
            config,
            str(parameter(params, "from_horizon", config)),
            str(parameter(params, "to_horizon", config)),
            str(parameter(params, "disaggregate_method", config)),
        )
    )
    emit(76, "Полный цикл: дезагрегация")
    results.append(
        run_validate(
            config,
            str(parameter(params, "checks", config)),
            str(parameter(params, "metric", config)),
        )
    )
    emit(90, "Полный цикл: проверка")
    version_id = results[3]["version_id"]
    results.append(
        run_export(config, version_id, str(parameter(params, "export_format", config)))
    )
    emit(100, "Полный цикл: готово")
    return results
