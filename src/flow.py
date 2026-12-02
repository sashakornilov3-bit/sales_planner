from __future__ import annotations

"""Локальный Prefect 3 flow ``ml_demo``: данные → модель → аудит → прогноз."""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PREFECT_HOME", str(PROJECT_ROOT / "data" / "prefect"))
os.environ.setdefault("PREFECT_API_URL", "")
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
os.environ.setdefault("PREFECT_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("DO_NOT_TRACK", "1")

import pandas as pd
from prefect import flow, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact

import storage
from ml.evaluate import evaluate_run
from ml.features import DATE, read_ml_fact
from src.audit import AuditBlockedError, assert_downstream_allowed, run_audit
from src.ets import run_ets
from src.features import run_features
from src.forecast import run_forecast
from src.ingest import run_ingest
from src.lgbm import run_lgbm
from src.registry import register_run
from src.report import generate_report

CACHE_ROOT = "data/flow_cache"
REPORTS_ROOT = "data/reports"
DASHBOARD_JSON = "data/dashboard.json"
DASHBOARD_MARKDOWN = "data/dashboard.md"
DEFAULT_CONFIG = "configs/model.yaml"
DEFAULT_SEED = 42
HASH_CHUNK_BYTES = 1024 * 1024
TIMEOUTS = {
    "ingest": 900,
    "features": 1800,
    "lgbm": 7200,
    "ets": 7200,
    "audit": 900,
    "evaluate": 1800,
    "forecast": 3600,
    "reconcile": 600,
    "registry": 120,
    "report": 300,
    "dashboard": 120,
}


def _sha256_file(path: Path) -> str:
    """Считает SHA-256 файла потоком без загрузки в память."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(
    source: str | Path,
    config_path: str,
    as_of: str,
    metric: str | None,
    seed: int | None,
) -> str:
    """Возвращает SHA-256 от входного файла, конфига и параметров запуска."""
    source_path = storage.resolve_input(str(source))
    config_file = storage.resolve_resource(config_path)
    if not source_path.is_file():
        raise ValueError(f"Входной файл не найден: {source}")
    if not config_file.is_file():
        raise ValueError(f"Конфигурация не найдена: {config_path}")
    digest = hashlib.sha256()
    for value in (
        _sha256_file(source_path),
        _sha256_file(config_file),
        str(as_of),
        str(metric or ""),
        str(seed if seed is not None else ""),
    ):
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _resolve_as_of(
    source: str | Path,
    as_of: str | None,
    config_path: str = DEFAULT_CONFIG,
    metric: str | None = None,
) -> str:
    """Преобразует ``auto`` в последнюю дату источника, иначе валидирует дату."""
    value = str(as_of or "auto").strip().lower()
    if value not in {"", "auto", "none"}:
        try:
            return pd.Timestamp(value).normalize().strftime("%Y-%m-%d")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Некорректная дата as_of: {as_of}") from exc
    horizons = storage.load_config("configs/horizons.yaml")
    config = storage.load_yaml_config(config_path, required=("data", "target", "paths"))
    source_path = storage.resolve_input(str(source))
    frame = read_ml_fact(
        str(source_path),
        horizons,
        config,
        metric or str(config["data"].get("metric", "units")),
    )
    if frame.empty:
        raise ValueError(f"Источник не содержит строк: {source}")
    return pd.Timestamp(frame[DATE].max()).normalize().strftime("%Y-%m-%d")


def _cache_relative(stage: str, key: str) -> str:
    """Формирует относительный путь JSON-кэша стадии."""
    return f"{CACHE_ROOT}/{stage}/{key}.json"


def _cache_get(stage: str, key: str) -> dict[str, Any] | None:
    """Читает кэш стадии, если он существует и не повреждён."""
    try:
        payload = storage.read_json(_cache_relative(stage, key))
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _cache_put(stage: str, key: str, payload: dict[str, Any]) -> None:
    """Сохраняет результат стадии в локальный файловый кэш."""
    storage.write_json_atomic(_cache_relative(stage, key), payload)


def _file_exists(relative: str | None) -> bool:
    """Проверяет наличие локального артефакта по относительному пути."""
    if not relative:
        return False
    try:
        return storage.resolve_writable(relative).is_file()
    except ValueError:
        return False


def _model_artifacts_exist(run_id: str, config_path: str) -> bool:
    """Проверяет, что модель и метрики пригодны для повторного использования."""
    config = storage.load_yaml_config(config_path, required=("paths",))
    model_dir = f"{config['paths']['models']}/{run_id}"
    evaluation = f"{config['paths']['evaluations']}/{run_id}.json"
    required = (
        f"{model_dir}/model.txt",
        f"{model_dir}/params.json",
        f"{model_dir}/metadata.json",
        f"{model_dir}/fold_predictions.parquet",
        evaluation,
    )
    return all(_file_exists(name) for name in required)


def _utc_now() -> str:
    """Возвращает UTC-время в ISO 8601 без микросекунд."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@task(name="ingest", retries=2, retry_delay_seconds=5, timeout_seconds=TIMEOUTS["ingest"])
def ingest_task(source: str, as_of: str, cache_key: str) -> dict[str, Any]:
    """Очищает вход и переиспользует результат при совпадении SHA-256."""
    cached = _cache_get("ingest", cache_key)
    if cached and all(_file_exists(item.get("path")) for item in cached.get("outputs", [])):
        return {**cached, "_cached": True}
    payload = run_ingest(source, as_of)
    _cache_put("ingest", cache_key, payload)
    return {**payload, "_cached": False}


@task(name="features", retries=2, retry_delay_seconds=5, timeout_seconds=TIMEOUTS["features"])
def features_task(
    source: str,
    as_of: str,
    cache_key: str,
    config_path: str,
    metric: str | None,
) -> dict[str, Any]:
    """Строит point-in-time признаки или берёт их из кэша."""
    cached = _cache_get("features", cache_key)
    if cached:
        metadata = cached.get("metadata", {})
        if _file_exists(metadata.get("output")) and _file_exists(metadata.get("schema")):
            return {**cached, "_cached": True}
    payload = run_features(source, as_of, metric=metric, config_path=config_path)
    _cache_put("features", cache_key, payload)
    return {**payload, "_cached": False}


@task(name="lgbm_train", timeout_seconds=TIMEOUTS["lgbm"])
def lgbm_train_task(
    source: str,
    cache_key: str,
    config_path: str,
    seed: int | None,
    metric: str | None,
) -> dict[str, Any]:
    """Обучает LightGBM; при наличии артефактов того же хеша не переобучает."""
    cached = _cache_get("lgbm_train", cache_key)
    if cached:
        run_id = str(cached.get("run_id", ""))
        if run_id and _model_artifacts_exist(run_id, config_path):
            return {**cached, "_cached": True}
    payload = run_lgbm(
        config_path=config_path,
        seed=seed,
        input_path=source,
        metric=metric,
    )
    _cache_put("lgbm_train", cache_key, payload)
    return {**payload, "_cached": False}


@task(name="ets", timeout_seconds=TIMEOUTS["ets"])
def ets_task(
    run_id: str,
    source: str,
    cache_key: str,
    config_path: str,
) -> dict[str, Any]:
    """Считает ETS-бенчмарк на фолдах обученной модели."""
    cached = _cache_get("ets", cache_key)
    if cached and _file_exists(cached.get("output")):
        return {**cached, "_cached": True}
    payload = run_ets(run_id, config_path=config_path, input_path=source)
    _cache_put("ets", cache_key, payload)
    return {**payload, "_cached": False}


@task(name="audit", timeout_seconds=TIMEOUTS["audit"])
def audit_task(run_id: str, config_path: str) -> dict[str, Any]:
    """Запускает аудит, фиксирует его в реестре и блокирует FAIL."""
    report = run_audit(run_id, config_path=config_path)
    register_run(run_id, config_path=config_path, status="trained")
    assert_downstream_allowed(report)
    return report


@task(name="evaluate", timeout_seconds=TIMEOUTS["evaluate"])
def evaluate_task(run_id: str, config_path: str) -> dict[str, Any]:
    """Возвращает оценку модели, не обращаясь к тесту повторно без нужды."""
    config = storage.load_yaml_config(config_path, required=("paths", "segments"))
    path = f"{config['paths']['evaluations']}/{run_id}.json"
    try:
        payload = storage.read_json(path)
    except ValueError:
        payload = evaluate_run(run_id, list(config.get("segments", [])), config_path=config_path)
    return {"report": payload, "path": path}


@task(name="forecast", timeout_seconds=TIMEOUTS["forecast"])
def forecast_task(
    run_id: str,
    source: str,
    config_path: str,
    flow_run_id: str | None = None,
) -> dict[str, Any]:
    """Строит 6-недельный прогноз; аудит внутри повторно блокирует FAIL."""
    payload = run_forecast(
        run_id,
        config_path=config_path,
        input_path=source,
        flow_run_id=flow_run_id,
    )
    return {
        "output": payload["output"],
        "rows": payload["rows"],
        "warnings": payload["warnings"],
        "metadata": payload["metadata"],
        "reconciliation": payload["reconciliation"],
        "registry": payload.get("registry"),
    }


@task(name="reconcile", timeout_seconds=TIMEOUTS["reconcile"])
def reconcile_task(run_id: str, config_path: str) -> dict[str, Any]:
    """Проверяет, что forecast_task оставил PASS-отчёт согласования."""
    config = storage.load_yaml_config(config_path, required=("paths",))
    path = f"{config['paths']['forecasts']}/{run_id}/reconciliation_check.json"
    report = storage.read_json(path)
    if report.get("status") != "PASS":
        raise ValueError("Согласование прогноза не прошло допуск")
    return {"path": path, "report": report}


@task(name="registry_fix", timeout_seconds=TIMEOUTS["registry"])
def registry_fix_task(
    flow_run_id: str,
    run_id: str,
    config_path: str,
    forecast: dict[str, Any],
    audit: dict[str, Any],
) -> dict[str, Any]:
    """Фиксирует запуск в реестре, latest-указатели и журнал экспериментов."""
    config = storage.load_yaml_config(config_path, required=("paths",))
    paths = config["paths"]
    updated_at = _utc_now()
    registry = register_run(
        run_id,
        config_path=config_path,
        status="completed",
        flow_run_id=flow_run_id,
    )
    try:
        experiments = storage.read_json(str(paths["experiments"]))
    except ValueError:
        experiments = {"runs": {}}
    if not isinstance(experiments, dict):
        experiments = {"runs": {}}
    runs = experiments.setdefault("runs", {})
    record = runs.setdefault(run_id, {})
    record.update(
        {
            "run_id": run_id,
            "flow_run_id": flow_run_id,
            "audit_status": audit.get("status"),
            "forecast": forecast.get("output"),
            "updated_at": updated_at,
        }
    )
    storage.write_json_atomic(str(paths["experiments"]), experiments)
    return {
        **registry,
        "latest_model": str(paths["latest_model"]),
        "latest_forecast": str(paths["latest_forecast"]),
        "experiments": str(paths["experiments"]),
        "updated_at": updated_at,
    }


def _metric_rows(
    model: dict[str, Any],
    audit: dict[str, Any],
    reconciliation: dict[str, Any],
) -> list[dict[str, Any]]:
    """Готовит строки метрик для Prefect artifact и отчёта."""
    values = model.get("metadata", {}).get("metrics", {})
    rows = [
        {"metric": name, "value": values.get(name)}
        for name in ("wape", "mase", "mae", "rmse")
    ]
    rows.append({"metric": "audit_status", "value": audit.get("status")})
    rows.append(
        {
            "metric": "reconciliation_status",
            "value": reconciliation.get("report", {}).get("status"),
        }
    )
    return rows


def _report_markdown(summary: dict[str, Any]) -> str:
    """Формирует Markdown-отчёт для Prefect artifact."""
    metrics = summary["metrics"]
    lines = [
        f"# ml_demo: {summary['flow_run_id']}",
        "",
        f"- Источник: `{summary['source']}`",
        f"- SHA-256 входа: `{summary['source_sha256']}`",
        f"- SHA-256 конфига+входа: `{summary['cache_key']}`",
        f"- as_of: `{summary['as_of']}`",
        f"- Модель: `{summary['run_id']}`",
        "",
        "| Метрика | Значение |",
        "|---|---|",
    ]
    lines.extend(f"| {item['metric']} | {item['value']} |" for item in metrics)
    lines.extend(
        [
            "",
            f"Прогноз: `{summary['forecast']['output']}`",
            f"Аудит: **{summary['audit']['status']}**",
            f"Согласование: **{summary['reconciliation']['report']['status']}**",
            "",
            "Прогноз является черновиком и не заменяет управленческое решение.",
        ]
    )
    return "\n".join(lines)


@task(name="report", timeout_seconds=TIMEOUTS["report"])
def report_task(
    summary: dict[str, Any],
    config_path: str = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Пишет JSON/Markdown-отчёт, HTML и публикует Prefect artifacts."""
    report_path = f"{REPORTS_ROOT}/{summary['flow_run_id']}.json"
    markdown_path = f"{REPORTS_ROOT}/{summary['flow_run_id']}.md"
    storage.write_json_atomic(report_path, summary)
    storage.write_json_atomic(f"{REPORTS_ROOT}/latest.json", summary)
    storage.write_text_atomic(markdown_path, _report_markdown(summary))
    generated: dict[str, Any] = {}
    try:
        generated = generate_report(
            summary["run_id"],
            config_path=config_path,
            flow_run_id=summary["flow_run_id"],
        )
    except (ValueError, OSError) as exc:
        generated = {"error": str(exc)}
    create_markdown_artifact(
        _report_markdown(summary),
        key=f"ml-demo-report-{summary['flow_run_id']}",
        description="ml_demo report",
    )
    create_table_artifact(
        summary["metrics"],
        key=f"ml-demo-metrics-{summary['flow_run_id']}",
        description="ml_demo metrics",
    )
    return {
        "path": report_path,
        "markdown": markdown_path,
        "summary": summary,
        "generated": generated,
    }


@task(name="dashboard_refresh", timeout_seconds=TIMEOUTS["dashboard"])
def dashboard_refresh_task(report: dict[str, Any]) -> dict[str, Any]:
    """Обновляет локальный dashboard JSON и Markdown из отчёта."""
    summary = report["summary"]
    payload = {
        "flow_run_id": summary["flow_run_id"],
        "run_id": summary["run_id"],
        "as_of": summary["as_of"],
        "metrics": summary["metrics"],
        "forecast": summary["forecast"]["output"],
        "audit_status": summary["audit"]["status"],
        "reconciliation_status": summary["reconciliation"]["report"]["status"],
        "updated_at": summary["created_at"],
    }
    storage.write_json_atomic(DASHBOARD_JSON, payload)
    storage.write_text_atomic(
        DASHBOARD_MARKDOWN,
        _report_markdown(summary),
    )
    return {"json": DASHBOARD_JSON, "markdown": DASHBOARD_MARKDOWN}


@flow(name="ml_demo", log_prints=True)
def ml_demo(
    src: str,
    as_of: str = "auto",
    config_path: str = DEFAULT_CONFIG,
    seed: int | None = DEFAULT_SEED,
    metric: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Запускает локальный ML-конвейер от выгрузки до dashboard.

    Args:
        src: локальный XLSX/Parquet с выгрузкой отгрузок.
        as_of: дата среза или ``auto`` (последняя дата источника).
        config_path: конфигурация модели.
        seed: seed обучения; ``None`` берёт значение из конфигурации.
        metric: метрика модели; ``None`` берёт значение из конфигурации.
        run_id: явный идентификатор flow; по умолчанию ``uuid4().hex[:12]``.

    Returns:
        Сводка flow с путями отчёта, dashboard и артефактов модели.

    Raises:
        AuditBlockedError: аудит утечек не прошёл, forecast не создаётся.
    """
    flow_run_id = run_id or uuid4().hex[:12]
    resolved_as_of = _resolve_as_of(src, as_of, config_path, metric)
    cache_key = _fingerprint(src, config_path, resolved_as_of, metric, seed)
    source_path = str(storage.resolve_input(src))
    config = storage.load_yaml_config(config_path, required=("paths",))
    cleaned = str(config["paths"]["cleaned_fact"])

    ingest = ingest_task(src, resolved_as_of, cache_key)
    features = features_task(cleaned, resolved_as_of, cache_key, config_path, metric)
    model = lgbm_train_task(cleaned, cache_key, config_path, seed, metric)
    model_run_id = str(model["run_id"])
    ets = ets_task(model_run_id, cleaned, cache_key, config_path)
    audit = audit_task(model_run_id, config_path)
    evaluation = evaluate_task(model_run_id, config_path)
    forecast = forecast_task(model_run_id, cleaned, config_path, flow_run_id)
    reconciliation = reconcile_task(model_run_id, config_path)
    registry = registry_fix_task(flow_run_id, model_run_id, config_path, forecast, audit)
    metrics = _metric_rows(model, audit, reconciliation)
    summary = {
        "flow_run_id": flow_run_id,
        "source": source_path,
        "source_sha256": ingest.get("source_sha256"),
        "config_sha256": _sha256_file(storage.resolve_resource(config_path)),
        "cache_key": cache_key,
        "as_of": resolved_as_of,
        "run_id": model_run_id,
        "created_at": _utc_now(),
        "cached": {
            "ingest": bool(ingest.get("_cached")),
            "features": bool(features.get("_cached")),
            "lgbm_train": bool(model.get("_cached")),
            "ets": bool(ets.get("_cached")),
        },
        "metrics": metrics,
        "ets": ets.get("metrics", {}),
        "audit": audit,
        "evaluation": evaluation.get("path"),
        "forecast": {
            "output": forecast["output"],
            "metadata": forecast["metadata"],
            "warnings": forecast["warnings"],
        },
        "reconciliation": reconciliation,
        "registry": registry,
    }
    report = report_task(summary, config_path)
    dashboard = dashboard_refresh_task(report)
    return {
        "flow_run_id": flow_run_id,
        "run_id": model_run_id,
        "cache_key": cache_key,
        "cached": summary["cached"],
        "report": report["path"],
        "dashboard": dashboard,
        "forecast": forecast["output"],
        "audit_status": audit["status"],
        "reconciliation_status": reconciliation["report"]["status"],
        "metrics": metrics,
    }


def _serve(cron: str, parameters: dict[str, Any], name: str) -> None:
    """Создаёт локальный deployment и запускает worker с cron-расписанием."""
    ml_demo.serve(name=name, cron=cron, parameters=parameters)


def build_parser() -> argparse.ArgumentParser:
    """Собирает CLI локального flow."""
    parser = argparse.ArgumentParser(description="Локальный Prefect flow ml_demo")
    parser.add_argument("--src", required=True, help="локальный XLSX/Parquet")
    parser.add_argument("--as-of", default="auto", help="дата среза или auto")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="конфигурация модели")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--metric", default=None, help="units, kg или amount")
    parser.add_argument("--run-id", default=None, help="явный 12-символьный flow id")
    parser.add_argument("--cron", default=None, help="cron для локального deployment")
    parser.add_argument("--serve-name", default="ml_demo-cron")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа ``python -m src.flow``."""
    args = build_parser().parse_args(argv)
    if args.run_id and (len(args.run_id) != 12 or not all(c in "0123456789abcdef" for c in args.run_id)):
        print("run_id должен состоять из 12 hex-символов", file=sys.stderr)
        return 2
    parameters = {
        "src": args.src,
        "as_of": args.as_of,
        "config_path": args.config,
        "seed": args.seed,
        "metric": args.metric,
    }
    if args.run_id:
        parameters["run_id"] = args.run_id
    try:
        if args.cron:
            _serve(args.cron, parameters, args.serve_name)
            return 0
        result = ml_demo(**parameters)
    except AuditBlockedError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
