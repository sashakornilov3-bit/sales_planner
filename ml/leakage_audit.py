from __future__ import annotations

"""Аудит point-in-time, пересечений и post-hoc признаков."""

import math
from typing import Any

import numpy as np
import pandas as pd

from ml.features import DATE, ENTITY_KEYS, TARGET
from ml.splits import assert_no_entity_date_overlap, select_fold
from ml.progress import ProgressCallback, report_progress
from storage import (
    load_yaml_config,
    read_json,
    read_parquet,
    write_json_atomic,
)

DEFAULT_CHECKS = ["point-in-time", "group-overlap", "post-hoc", "near-duplicate", "target"]


def _resolve_run_id(run_id: str | None, paths: dict[str, Any]) -> str:
    """Берёт явный run_id или последнюю модель."""
    if run_id:
        return run_id
    latest = read_json(str(paths["latest_model"]))
    value = latest.get("run_id") if isinstance(latest, dict) else None
    if not value:
        raise ValueError("В latest_model.json нет run_id")
    return str(value)


def _parse_checks(values: str | list[str] | None) -> list[str]:
    """Нормализует список проверок."""
    if values is None:
        return list(DEFAULT_CHECKS)
    items = values.split(",") if isinstance(values, str) else list(values)
    checks = [item.strip() for item in items if item.strip()]
    unknown = [item for item in checks if item not in DEFAULT_CHECKS]
    if unknown:
        raise ValueError(f"Неизвестные проверки аудита: {', '.join(unknown)}")
    return checks or list(DEFAULT_CHECKS)


def _point_in_time(registry: list[dict[str, Any]], columns: list[str]) -> dict[str, Any]:
    """Проверяет, что у признаков описана доступность и нет будущих данных."""
    active = [entry for entry in registry if entry.get("feature") in columns]
    unsupported = [
        entry["feature"]
        for entry in active
        if entry.get("available_at") not in {"before_prediction", "known_in_advance", "planning_assumption", "observed_after_shipment"}
    ]
    posthoc = [entry["feature"] for entry in active if entry.get("scope") == "post_hoc"]
    future = [
        entry["feature"]
        for entry in active
        if int(entry.get("max_source_lag_days", 0)) < 0
    ]
    return {
        "status": "critical" if future else "warning" if posthoc or unsupported else "ok",
        "features": len(active),
        "post_hoc": posthoc,
        "unsupported": unsupported,
        "future_source_lag": future,
    }


def _target_leakage(
    metadata: dict[str, Any],
    registry: list[dict[str, Any]],
    columns: list[str],
) -> dict[str, Any]:
    """Проверяет прямое попадание target или НДС-суммы в признаки."""
    target = str(metadata.get("target_column", TARGET))
    critical: list[str] = []
    if target in columns:
        critical.append(target)
    sources = [
        entry
        for entry in registry
        if entry.get("feature") in columns
        and entry.get("source") == target
        and int(entry.get("max_source_lag_days", 0)) <= 0
        and entry.get("scope") in {"same_row", "post_hoc"}
    ]
    if sources:
        critical.append(f"источник target без лага: {sources[0]['feature']}")
    if target == "Сумма без НДС":
        vat = [entry["feature"] for entry in registry if entry.get("feature") in columns and "Сумма с НДС" in str(entry.get("source", ""))]
        critical.extend(vat)
    return {"status": "critical" if critical else "ok", "columns": critical}


def _group_overlap(
    features: pd.DataFrame,
    folds: list[dict[str, Any]],
    keys: list[str],
    embargo_days: int,
) -> dict[str, Any]:
    """Проверяет отсутствие пересечений и корректный порядок фолдов."""
    errors: list[str] = []
    for fold in folds:
        train, test = select_fold(features, fold)
        try:
            assert_no_entity_date_overlap(train, test, keys)
        except ValueError as exc:
            errors.append(f"fold {fold['fold']}: {exc}")
        if pd.Timestamp(fold["train_end"]) >= pd.Timestamp(fold["test_start"]):
            errors.append(f"fold {fold['fold']}: train_end не раньше test_start")
        gap = (pd.Timestamp(fold["test_start"]) - pd.Timestamp(fold["train_end"])).days - 1
        if gap < embargo_days:
            errors.append(f"fold {fold['fold']}: embargo {gap} < {embargo_days}")
    return {"status": "critical" if errors else "ok", "errors": errors, "folds": len(folds)}


def _post_hoc(registry: list[dict[str, Any]], columns: list[str]) -> dict[str, Any]:
    """Фиксирует post-hoc признаки и объясняет их ограничения."""
    active = [
        entry
        for entry in registry
        if entry.get("feature") in columns and entry.get("available_at") == "observed_after_shipment"
    ]
    return {
        "status": "warning" if active else "ok",
        "features": [entry["feature"] for entry in active],
        "message": (
            "Post-hoc признаки доступны после отгрузки; для прогноза на будущее "
            "они должны быть заменены плановыми значениями или отключены"
        )
        if active
        else "",
    }


def _near_duplicate(features: pd.DataFrame, folds: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    """Ищет почти одинаковые строки в train и test по ключам, дате и target."""
    duplicates = 0
    for fold in folds:
        train, test = select_fold(features, fold)
        if train.empty or test.empty:
            continue
        train_keys = train[[*keys, DATE, TARGET]].drop_duplicates()
        test_keys = test[[*keys, DATE, TARGET]].drop_duplicates()
        merged = test_keys.merge(train_keys, on=[*keys, DATE, TARGET], how="inner")
        duplicates += int(len(merged))
    return {
        "status": "warning" if duplicates else "ok",
        "duplicates": duplicates,
        "message": "Совпадение ключа, даты и target между train и test" if duplicates else "",
    }


def audit_run(
    run_id: str | None = None,
    checks: str | list[str] | None = None,
    config_path: str = "configs/model.yaml",
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Выполняет аудит обученного run и сохраняет JSON-отчёт."""
    report_progress(progress, 0, "ML-аудит: подготовка")
    config = load_yaml_config(config_path, required=("paths", "validation"))
    paths = config["paths"]
    selected = _resolve_run_id(run_id, paths)
    requested = _parse_checks(checks)
    metadata = read_json(f"{paths['models']}/{selected}/metadata.json")
    registry_payload = read_json(f"{paths['models']}/{selected}/feature_registry.json")
    folds_payload = read_json(f"{paths['models']}/{selected}/folds.json")
    features = read_parquet(f"{paths['models']}/{selected}/features.parquet")
    registry = list(registry_payload.get("features", []))
    folds = list(folds_payload.get("folds", []))
    columns = list(metadata.get("feature_columns", []))
    keys = list(config["validation"].get("group_key", ENTITY_KEYS))
    embargo = int(config["validation"].get("embargo_days", 7))
    results: dict[str, Any] = {}
    critical: list[str] = []
    warnings: list[str] = []
    report_progress(progress, 10, "ML-аудит: проверки утечек")
    check_total = max(1, len(requested))
    check_index = 0
    if "point-in-time" in requested:
        check_index += 1
        report_progress(progress, 10 + 75 * (check_index - 1) / check_total, "ML-аудит: point-in-time")
        results["point-in-time"] = _point_in_time(registry, columns)
        if results["point-in-time"]["future_source_lag"]:
            critical.append("признаки с отрицательным лагом")
        if results["point-in-time"]["post_hoc"]:
            warnings.append("включены post-hoc признаки")
        report_progress(progress, 10 + 75 * check_index / check_total, "ML-аудит: point-in-time готов")
    if "target" in requested:
        check_index += 1
        report_progress(progress, 10 + 75 * (check_index - 1) / check_total, "ML-аудит: target")
        results["target"] = _target_leakage(metadata, registry, columns)
        if results["target"]["columns"]:
            critical.append("target/НДС попали в признаки")
        report_progress(progress, 10 + 75 * check_index / check_total, "ML-аудит: target готов")
    if "group-overlap" in requested:
        check_index += 1
        report_progress(progress, 10 + 75 * (check_index - 1) / check_total, "ML-аудит: group-overlap")
        results["group-overlap"] = _group_overlap(features, folds, keys, embargo)
        if results["group-overlap"]["errors"]:
            critical.extend(results["group-overlap"]["errors"])
        report_progress(progress, 10 + 75 * check_index / check_total, "ML-аудит: group-overlap готов")
    if "post-hoc" in requested:
        check_index += 1
        report_progress(progress, 10 + 75 * (check_index - 1) / check_total, "ML-аудит: post-hoc")
        results["post-hoc"] = _post_hoc(registry, columns)
        if results["post-hoc"]["features"]:
            warnings.append(results["post-hoc"]["message"])
        report_progress(progress, 10 + 75 * check_index / check_total, "ML-аудит: post-hoc готов")
    if "near-duplicate" in requested:
        check_index += 1
        report_progress(progress, 10 + 75 * (check_index - 1) / check_total, "ML-аудит: near-duplicate")
        results["near-duplicate"] = _near_duplicate(features, folds, keys)
        if results["near-duplicate"]["duplicates"]:
            warnings.append(results["near-duplicate"]["message"])
        report_progress(progress, 10 + 75 * check_index / check_total, "ML-аудит: near-duplicate готов")
    report_progress(progress, 90, "ML-аудит: запись отчёта")
    report = {
        "run_id": selected,
        "status": "critical" if critical else "warning" if warnings else "ok",
        "critical": critical,
        "warnings": warnings,
        "checks": results,
        "requested": requested,
    }
    write_json_atomic(f"{paths['audits']}/{selected}_leakage.json", report)
    if critical:
        raise ValueError(f"Критический аудит утечек: {'; '.join(critical)}")
    report_progress(progress, 100, "ML-аудит: готово")
    return report
