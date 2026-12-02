from __future__ import annotations

"""Строгий аудит утечек: point-in-time, group-overlap и post-hoc."""

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ml.features import DATE, ENTITY_KEYS, TARGET
from ml.splits import assert_no_entity_date_overlap, select_fold
from storage import (
    load_yaml_config,
    read_json,
    read_parquet,
    resolve_input,
    resolve_writable,
    write_json_atomic,
)

POST_HOC_STATUS = "EXCLUDED_PENDING_AUDIT"
SAFE_AVAILABILITY = {
    "before_prediction",
    "known_in_advance",
    "planning_assumption",
}
POST_HOC_LOGICAL = {
    "posthoc_shelf_life": "shelf_life",
    "shelf_life": "shelf_life",
    "posthoc_return_amount": "return_amount",
    "return_amount": "return_amount",
    "posthoc_shortfall": "shortfall_qty",
    "shortfall_qty": "shortfall_qty",
    "posthoc_shortfall_qty": "shortfall_qty",
    "posthoc_unit_price": "unit_price",
    "unit_price": "unit_price",
}
POST_HOC_LOGICAL_NAMES = (
    "shelf_life",
    "return_amount",
    "shortfall_qty",
    "unit_price",
)


class AuditBlockedError(RuntimeError):
    """Аудит не пропускает прогноз или приёмку."""


def _resolve_run_id(run_id: str | None, paths: dict[str, Any]) -> str:
    """Берёт явный run_id или последнюю обученную модель."""
    if run_id:
        return run_id
    latest = read_json(str(paths["latest_model"]))
    value = latest.get("run_id") if isinstance(latest, dict) else None
    if not value:
        raise ValueError("В latest_model.json нет run_id")
    return str(value)


def _parse_date(value: Any) -> date | None:
    """Разбирает дату подтверждения или прогноза."""
    if value in (None, ""):
        return None
    try:
        return pd.Timestamp(value).date()
    except (ValueError, TypeError):
        return None


def _logical_post_hoc(feature: str, source: str) -> str | None:
    """Сопоставляет имя признака или источника с логическим post-hoc полем."""
    if feature in POST_HOC_LOGICAL:
        return POST_HOC_LOGICAL[feature]
    if source in POST_HOC_LOGICAL:
        return POST_HOC_LOGICAL[source]
    for name in POST_HOC_LOGICAL_NAMES:
        if name in feature:
            return name
    return None


def _confirmation_candidates(
    run_id: str,
    paths: dict[str, Any],
    config: dict[str, Any],
    confirmations_path: str | None,
) -> list[str]:
    """Формирует порядок поиска файла письменных подтверждений."""
    if confirmations_path:
        return [confirmations_path]
    post_hoc = config.get("features", {}).get("post_hoc", {})
    candidates: list[str] = []
    configured = post_hoc.get("confirmation_file")
    if configured:
        candidates.append(str(configured))
    candidates.extend(
        [
            f"{paths['models']}/{run_id}/post_hoc_confirmation.json",
            f"{paths['audits']}/{run_id}_post_hoc_confirmation.json",
        ]
    )
    return candidates


def _normalize_confirmations(
    payload: Any,
    as_of: str | None,
) -> dict[str, dict[str, Any]]:
    """Проверяет письменные подтверждения и возвращает валидные записи."""
    if not isinstance(payload, dict):
        return {}
    raw = payload.get("features", payload.get("confirmations", payload))
    entries: list[tuple[str, Any]] = []
    if isinstance(raw, dict):
        entries = [(str(name), value) for name, value in raw.items()]
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                name = item.get("feature") or item.get("name")
                if name:
                    entries.append((str(name), item))
    forecast_date = _parse_date(payload.get("forecast_date") or as_of)
    confirmations: dict[str, dict[str, Any]] = {}
    for name, value in entries:
        if not isinstance(value, dict):
            continue
        logical = _logical_post_hoc(name, str(value.get("source", "")))
        if logical is None:
            continue
        confirmed = value.get("available_on_forecast_date")
        if confirmed is None:
            confirmed = value.get("available_at_forecast_date")
        if confirmed is None:
            confirmed = value.get("available_on_prediction_date")
        document = str(value.get("document") or value.get("document_ref") or "").strip()
        author = str(value.get("confirmed_by") or value.get("author") or "").strip()
        confirmed_at = _parse_date(value.get("confirmed_at"))
        item_forecast = _parse_date(value.get("forecast_date") or forecast_date)
        reasons: list[str] = []
        if value.get("confirmed") is False or confirmed is not True:
            reasons.append("нет подтверждения доступности на дату прогноза")
        if not document:
            reasons.append("не указан письменный документ")
        if not author:
            reasons.append("не указан автор подтверждения")
        if confirmed_at is None:
            reasons.append("не указана дата подтверждения")
        if as_of and item_forecast and item_forecast != _parse_date(as_of):
            reasons.append("дата прогноза в подтверждении не совпадает с run")
        confirmations[logical] = {
            "confirmed": not reasons,
            "document": document,
            "confirmed_by": author,
            "confirmed_at": confirmed_at.isoformat() if confirmed_at else None,
            "forecast_date": item_forecast.isoformat() if item_forecast else None,
            "reasons": reasons,
        }
    return confirmations


def _load_confirmations(
    run_id: str,
    paths: dict[str, Any],
    config: dict[str, Any],
    as_of: str | None,
    confirmations_path: str | None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Находит и читает файл подтверждений; его отсутствие не является ошибкой."""
    for candidate in _confirmation_candidates(run_id, paths, config, confirmations_path):
        target = resolve_input(candidate)
        if target.is_file():
            payload = (
                json.loads(target.read_text(encoding="utf-8"))
                if Path(candidate).is_absolute()
                else read_json(candidate)
            )
            return _normalize_confirmations(payload, as_of), candidate
        if confirmations_path:
            raise ValueError(f"Файл подтверждений не найден: {confirmations_path}")
    return {}, None


def _active_features(
    registry: list[dict[str, Any]],
    columns: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Возвращает реестр активных признаков и признаки без реестра."""
    active = [entry for entry in registry if entry.get("feature") in columns]
    registered = {str(entry.get("feature")) for entry in active}
    missing = [column for column in columns if column not in registered]
    return active, missing


def _point_in_time(
    registry: list[dict[str, Any]],
    columns: list[str],
    metadata: dict[str, Any],
    confirmations: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Проверяет доступность каждого признака до момента прогноза."""
    active, missing = _active_features(registry, columns)
    errors = [f"признак без записи в реестре: {name}" for name in missing]
    warnings: list[str] = []
    target = str(metadata.get("target_column", TARGET))
    if target in columns:
        errors.append(f"целевая переменная попала в признаки: {target}")
    if "Сумма с НДС" in columns:
        errors.append("запрещённый признак: Сумма с НДС")
    confirmed: list[str] = []
    unconfirmed: list[str] = []
    for entry in active:
        feature = str(entry.get("feature"))
        source = str(entry.get("source", ""))
        available_at = str(entry.get("available_at", ""))
        lag = int(entry.get("max_source_lag_days", 0))
        post_hoc = entry.get("scope") == "post_hoc" or available_at == "observed_after_shipment"
        if post_hoc:
            logical = _logical_post_hoc(feature, source)
            if logical and confirmations.get(logical, {}).get("confirmed"):
                confirmed.append(feature)
            else:
                unconfirmed.append(feature)
            if lag < 0:
                errors.append(f"{feature}: отрицательный лаг источника")
            continue
        if available_at not in SAFE_AVAILABILITY:
            errors.append(f"{feature}: неизвестная доступность {available_at or 'не указана'}")
        if lag < 0:
            errors.append(f"{feature}: отрицательный лаг источника ({lag})")
        if source == target and lag <= 0:
            errors.append(f"{feature}: target без временного сдвига")
        if "Сумма с НДС" in source:
            errors.append(f"{feature}: источник содержит Сумма с НДС")
    if unconfirmed:
        warnings.append(
            "Post-hoc признаки проверяются отдельно; до подтверждения: "
            + ", ".join(unconfirmed)
        )
    return {
        "status": "FAIL" if errors else "PASS",
        "features": len(active),
        "confirmed_post_hoc": confirmed,
        "unconfirmed_post_hoc": unconfirmed,
        "errors": errors,
        "warnings": warnings,
    }


def _group_overlap(
    features: pd.DataFrame,
    folds: list[dict[str, Any]],
    keys: list[str],
    embargo_days: int,
    expected_folds: int,
) -> dict[str, Any]:
    """Проверяет изоляцию групп, embargo и порядок rolling-origin."""
    errors: list[str] = []
    if len(folds) != expected_folds:
        errors.append(f"фолдов {len(folds)}, требуется {expected_folds}")
    for fold in folds:
        train, test = select_fold(features, fold)
        try:
            assert_no_entity_date_overlap(train, test, keys)
        except ValueError as exc:
            errors.append(f"fold {fold.get('fold')}: {exc}")
        train_start = pd.Timestamp(fold["train_start"])
        train_end = pd.Timestamp(fold["train_end"])
        test_start = pd.Timestamp(fold["test_start"])
        test_end = pd.Timestamp(fold["test_end"])
        if train_start > train_end:
            errors.append(f"fold {fold.get('fold')}: train_start позже train_end")
        if test_start > test_end:
            errors.append(f"fold {fold.get('fold')}: test_start позже test_end")
        if train_end >= test_start:
            errors.append(f"fold {fold.get('fold')}: train_end не раньше test_start")
        gap = (test_start - train_end).days - 1
        if gap < embargo_days:
            errors.append(f"fold {fold.get('fold')}: embargo {gap} < {embargo_days}")
        if int(fold.get("embargo_days", embargo_days)) < embargo_days:
            errors.append(f"fold {fold.get('fold')}: embargo в фолде меньше конфигурации")
    return {
        "status": "FAIL" if errors else "PASS",
        "folds": len(folds),
        "keys": keys,
        "embargo_days": embargo_days,
        "errors": errors,
    }


def _post_hoc(
    registry: list[dict[str, Any]],
    columns: list[str],
    confirmations: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Проверяет письменные подтверждения для четырёх post-hoc признаков."""
    active, _ = _active_features(registry, columns)
    post_hoc = [
        entry
        for entry in active
        if entry.get("scope") == "post_hoc"
        or entry.get("available_at") == "observed_after_shipment"
    ]
    confirmed: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    errors: list[str] = []
    for entry in post_hoc:
        feature = str(entry.get("feature"))
        source = str(entry.get("source", ""))
        logical = _logical_post_hoc(feature, source) or feature
        confirmation = confirmations.get(logical)
        if confirmation and confirmation.get("confirmed"):
            confirmed.append(
                {
                    "feature": feature,
                    "logical": logical,
                    "document": confirmation.get("document"),
                    "confirmed_by": confirmation.get("confirmed_by"),
                    "confirmed_at": confirmation.get("confirmed_at"),
                }
            )
            continue
        reasons = confirmation.get("reasons", []) if confirmation else [
            "письменное подтверждение отсутствует"
        ]
        excluded.append(
            {
                "feature": feature,
                "logical": logical,
                "status": POST_HOC_STATUS,
                "reasons": reasons,
            }
        )
        errors.append(f"{feature}: {POST_HOC_STATUS} ({'; '.join(reasons)})")
    return {
        "status": "FAIL" if excluded else "PASS",
        "features": [str(entry.get("feature")) for entry in post_hoc],
        "confirmed": confirmed,
        "excluded_features": excluded,
        "errors": errors,
    }


def run_audit(
    run_id: str | None = None,
    config_path: str = "configs/model.yaml",
    confirmations_path: str | None = None,
) -> dict[str, Any]:
    """Выполняет три обязательные проверки и сохраняет leakage-отчёт.

    Post-hoc признаки допускаются только при наличии письменного подтверждения
    доступности на дату прогноза. Неподтверждённые признаки получают статус
    ``EXCLUDED_PENDING_AUDIT`` и блокируют downstream-задачи.

    Args:
        run_id: идентификатор обученного run; по умолчанию последний.
        config_path: конфигурация с validation и post_hoc.
        confirmations_path: явный JSON с письменными подтверждениями.

    Returns:
        Отчёт со статусами PASS/FAIL по каждой проверке.

    Raises:
        ValueError: run или обязательные артефакты не найдены.
    """
    config = load_yaml_config(
        config_path,
        required=("paths", "validation", "features"),
    )
    paths = config["paths"]
    selected = _resolve_run_id(run_id, paths)
    metadata = read_json(f"{paths['models']}/{selected}/metadata.json")
    registry_payload = read_json(f"{paths['models']}/{selected}/feature_registry.json")
    folds_payload = read_json(f"{paths['models']}/{selected}/folds.json")
    features = read_parquet(f"{paths['models']}/{selected}/features.parquet")
    registry = list(registry_payload.get("features", []))
    folds = list(folds_payload.get("folds", []))
    columns = list(metadata.get("feature_columns", []))
    as_of = metadata.get("as_of")
    confirmations, confirmation_file = _load_confirmations(
        selected,
        paths,
        config,
        as_of,
        confirmations_path,
    )
    keys = list(config["validation"].get("group_key", ENTITY_KEYS))
    embargo = int(config["validation"].get("embargo_days", 7))
    expected_folds = int(config["validation"].get("n_folds", 4))
    checks = {
        "point-in-time": _point_in_time(registry, columns, metadata, confirmations),
        "group-overlap": _group_overlap(
            features,
            folds,
            keys,
            embargo,
            expected_folds,
        ),
        "post-hoc": _post_hoc(registry, columns, confirmations),
    }
    status = "PASS" if all(item["status"] == "PASS" for item in checks.values()) else "FAIL"
    excluded = checks["post-hoc"]["excluded_features"]
    blocking = [
        name
        for name, item in checks.items()
        if item["status"] == "FAIL"
    ]
    report = {
        "run_id": selected,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "as_of": as_of,
        "status": status,
        "checks": checks,
        "blocking_checks": blocking,
        "excluded_features": excluded,
        "excluded_status": POST_HOC_STATUS if excluded else None,
        "confirmation_file": confirmation_file,
        "downstream_blocked": status == "FAIL",
        "acceptance_blocked": status == "FAIL",
        "warnings": checks["point-in-time"].get("warnings", []),
    }
    write_json_atomic(f"{paths['audits']}/{selected}_leakage.json", report)
    return report


def assert_downstream_allowed(report: dict[str, Any]) -> None:
    """Блокирует прогноз и приёмку при FAIL любой обязательной проверки."""
    if report.get("status") != "PASS" or report.get("downstream_blocked"):
        blocking = ", ".join(report.get("blocking_checks", [])) or "audit"
        raise AuditBlockedError(
            f"Аудит утечек не пройден ({blocking}); downstream-задачи заблокированы"
        )
