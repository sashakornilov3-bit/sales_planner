from __future__ import annotations

"""Проверки качества данных и сборка отчёта валидации."""

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from storage import (
    datetime_series,
    numeric_series,
    read_json,
    required_columns,
    resolve_metric,
)


def metric_values(frame: pd.DataFrame, config: dict[str, Any], metric: str) -> pd.Series:
    """Возвращает числовую серию метрики, считая пустые значения нулями."""
    column = resolve_metric(metric, config)
    return numeric_series(frame[column]).fillna(0.0).astype(float)


def check_required_columns(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Проверяет наличие всех обязательных колонок из конфигурации."""
    absent = [name for name in required_columns(config) if name not in frame.columns]
    return {
        "name": "required_columns",
        "status": "fail" if absent else "pass",
        "issues": [{"column": name} for name in absent],
        "message": "Все обязательные колонки присутствуют" if not absent else "Отсутствуют колонки",
    }


def find_duplicates(frame: pd.DataFrame, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Ищет дубли по ключу клиент × номенклатура × адрес доставки × дата."""
    columns = config["columns"]
    key_columns = [
        columns["client"],
        columns["sku"],
        columns["delivery_address"],
        columns["date"],
    ]
    counts = frame.groupby(key_columns, dropna=False).size()
    repeated = counts[counts > 1]
    issues = []
    for key, count in repeated.items():
        values = key if isinstance(key, tuple) else (key,)
        issues.append({"key": " | ".join(str(value) for value in values), "count": int(count)})
    return issues[:20]


def find_time_gaps(frame: pd.DataFrame, config: dict[str, Any], metric: str) -> list[dict[str, Any]]:
    """Ищет разрывы более порога дней в рядах с положительным объёмом."""
    columns = config["columns"]
    limit = int(config["validation"]["max_gap_days"])
    values = metric_values(frame, config, metric)
    positive = frame.loc[values > 0]
    if positive.empty:
        return []
    key_columns = [columns["client"], columns["sku"], columns["delivery_address"]]
    issues: list[dict[str, Any]] = []
    for key, group in positive.groupby(key_columns, dropna=False):
        dates = (
            datetime_series(group[columns["date"]])
            .dropna()
            .sort_values()
            .reset_index(drop=True)
        )
        differences = dates.diff().dt.days
        for position in differences[differences > limit].index:
            before = dates.loc[:position].iloc[-2]
            after = dates.loc[position]
            issues.append(
                {
                    "series": " | ".join(str(part) for part in (key if isinstance(key, tuple) else (key,))),
                    "from": before.strftime("%Y-%m-%d"),
                    "to": after.strftime("%Y-%m-%d"),
                    "days": int((after - before).days),
                }
            )
    return issues[:20]


def check_hierarchy(
    frame: pd.DataFrame, config: dict[str, Any], metric: str
) -> list[dict[str, Any]]:
    """Проверяет согласованность иерархических сумм по уровням."""
    values = metric_values(frame, config, metric)
    tolerance = float(config["validation"]["tolerance"]["hierarchy"])
    issues: list[dict[str, Any]] = []
    for chain_name, chain in config["hierarchy"].items():
        for parent, child in zip(chain, chain[1:]):
            missing = (
                frame[parent].astype(str).str.strip().eq("")
                | frame[child].astype(str).str.strip().eq("")
            )
            difference = round(float(values.loc[missing].sum()), 2)
            if abs(difference) > tolerance:
                issues.append(
                    {
                        "hierarchy": chain_name,
                        "parent": parent,
                        "child": child,
                        "difference": difference,
                    }
                )
    return issues


def check_nonnegative(
    frame: pd.DataFrame, config: dict[str, Any], metric: str
) -> list[dict[str, Any]]:
    """Находит отрицательные значения проверяемой метрики."""
    values = metric_values(frame, config, metric)
    negative = values[values < 0]
    return [
        {"row": int(position), "value": round(float(value), 2)}
        for position, value in negative.items()
    ][:20]


def check_plan_sums(config: dict[str, Any]) -> dict[str, Any]:
    """Сравнивает сумму 6-нед прогноза и сумму дезагрегированного плана."""
    tolerance = float(config["validation"]["tolerance"]["sum"])
    paths = config["paths"]
    try:
        forecast = read_json(paths["forecast"])
        plan = read_json(paths["plan"])
    except ValueError as exc:
        return {
            "name": "sums",
            "status": "warning",
            "issues": [{"reason": str(exc)}],
            "message": "Нет данных плана для контроля сумм",
        }
    source_total = round(sum(float(row["value"]) for row in forecast.get("rows", [])), 2)
    target_total = round(sum(float(bucket["total"]) for bucket in plan.get("buckets", [])), 2)
    difference = round(source_total - target_total, 2)
    return {
        "name": "sums",
        "status": "fail" if abs(difference) > tolerance else "pass",
        "issues": [{"difference": difference}] if abs(difference) > tolerance else [],
        "message": f"План 6w: {source_total}, план 3w: {target_total}",
    }


def build_validation_report(
    frame: pd.DataFrame, config: dict[str, Any], metric: str = "units"
) -> dict[str, Any]:
    """Собирает все проверки в единый отчёт с итоговым статусом."""
    duplicate_issues = find_duplicates(frame, config)
    gap_issues = find_time_gaps(frame, config, metric)
    hierarchy_issues = check_hierarchy(frame, config, metric)
    negative_issues = check_nonnegative(frame, config, metric)
    required = check_required_columns(frame, config)
    checks = [
        required,
        {
            "name": "duplicates",
            "status": "fail" if duplicate_issues else "pass",
            "issues": duplicate_issues,
            "message": "Дубли отсутствуют" if not duplicate_issues else "Найдены дубли",
        },
        {
            "name": "continuity",
            "status": "warning" if gap_issues else "pass",
            "issues": gap_issues,
            "message": "Разрывы не обнаружены" if not gap_issues else "Есть разрывы > 7 дней",
        },
        {
            "name": "hierarchy",
            "status": "warning" if hierarchy_issues else "pass",
            "issues": hierarchy_issues,
            "message": "Суммы согласованы" if not hierarchy_issues else "Расхождение сумм",
        },
        {
            "name": "nonnegative",
            "status": "fail" if negative_issues else "pass",
            "issues": negative_issues,
            "message": "Отрицательных значений нет" if not negative_issues else "Есть отрицательные значения",
        },
        check_plan_sums(config),
    ]
    statuses = {check["status"] for check in checks}
    overall = "fail" if "fail" in statuses else "warning" if "warning" in statuses else "pass"
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metric": resolve_metric(metric, config),
        "status": overall,
        "checks": checks,
        "summary": {
            "total_checks": len(checks),
            "failed": sum(check["status"] == "fail" for check in checks),
            "warnings": sum(check["status"] == "warning" for check in checks),
        },
    }
