from __future__ import annotations

"""Самодостаточный Markdown/HTML-отчёт по артефактам ML-запуска."""

import argparse
import json
import math
import platform
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

import storage
from src import dashboard_data, dashboard_view, registry

DEFAULT_CONFIG = "configs/model.yaml"
DEFAULT_REPORTS = "data/reports"
DEFAULT_DASHBOARD = "dashboard.html"
UNVERIFIED = "[НЕ ПРОВЕРЕНО]"
ILLUSTRATIVE = "[ИЛЛЮСТРАТИВНО]"
METRIC_COLUMNS = {
    "units": ("Отгружено шт", "Прогноз шт", "Нижняя граница 80%", "Верхняя граница 80%"),
    "kg": ("Отгружено кг", "Прогноз кг", "Нижняя граница 80%", "Верхняя граница 80%"),
    "amount": (
        "Сумма без НДС",
        "Прогноз сумма без НДС",
        "Нижняя граница 80%",
        "Верхняя граница 80%",
    ),
}
TEMPLATE_ROOT = Path(storage.resource_root()) / "src" / "templates"


def _jinja_environment(*, autoescape_html: bool = False) -> Any:
    """Создаёт Jinja2-окружение с ленивым импортом шаблонизатора.

    Контекст GUI-дашборда не требует шаблонов, поэтому отсутствие jinja2
    не должно блокировать вкладки. Импорт выполняется только при рендере.

    Args:
        autoescape_html: включить экранирование для HTML/XML-шаблонов.

    Returns:
        Настроенное окружение Jinja2.

    Raises:
        ValueError: пакет jinja2 не установлен.
    """
    try:
        from jinja2 import Environment, FileSystemLoader, select_autoescape
    except ImportError as exc:
        raise ValueError(
            "Для генерации HTML/Markdown установите jinja2: "
            "py -3 -m pip install jinja2"
        ) from exc
    loader = FileSystemLoader(str(TEMPLATE_ROOT))
    options: dict[str, Any] = {"trim_blocks": True, "lstrip_blocks": True}
    if autoescape_html:
        options["autoescape"] = select_autoescape(["html", "xml"])
    return Environment(loader=loader, **options)


def _utc_now() -> str:
    """Возвращает текущее UTC-время в ISO 8601."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(relative: str | None) -> dict[str, Any] | None:
    """Читает JSON-словарь или возвращает None, если файла нет."""
    if not relative:
        return None
    try:
        payload = storage.read_json(relative)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _read_parquet(relative: str | None, columns: list[str] | None = None) -> pd.DataFrame | None:
    """Читает Parquet-таблицу или возвращает None для отсутствующего файла."""
    if not relative:
        return None
    try:
        frame = storage.read_parquet(relative)
    except (ValueError, KeyError):
        return None
    if columns:
        absent = [name for name in columns if name not in frame.columns]
        if absent:
            return None
        return frame.loc[:, columns]
    return frame


def _read_csv(relative: str | None) -> pd.DataFrame | None:
    """Читает CSV-таблицу или возвращает None для отсутствующего файла."""
    if not relative:
        return None
    try:
        path = storage.resolve_writable(relative)
        if not path.is_file():
            return None
        return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return None


def _finite(value: Any) -> float | None:
    """Приводит значение к конечному float или None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _fmt(value: Any, digits: int = 3) -> str:
    """Форматирует число; отсутствие значения помечает как непроверенное."""
    number = _finite(value)
    if number is None:
        return UNVERIFIED
    if digits == 0:
        return f"{number:.0f}"
    return f"{number:.{digits}f}"


def _pct(value: Any) -> str:
    """Форматирует долю в процентах."""
    number = _finite(value)
    return UNVERIFIED if number is None else f"{number:.1%}"


def _sci(value: Any, digits: int = 3) -> str:
    """Форматирует малое отклонение в научной нотации."""
    number = _finite(value)
    return UNVERIFIED if number is None else f"{number:.{digits}e}"


def _tag(sampled: bool) -> str:
    """Возвращает пометку иллюстративного значения."""
    return ILLUSTRATIVE if sampled else ""


def _resolve_run_id(run_id: str | None, paths: dict[str, Any]) -> str:
    """Берёт явный run_id или последнюю обученную модель."""
    if run_id:
        return run_id
    try:
        latest = storage.read_json(str(paths["latest_model"]))
    except ValueError as exc:
        raise ValueError("Нет обученной модели: сначала выполните ml-train") from exc
    value = latest.get("run_id") if isinstance(latest, dict) else None
    if not value:
        raise ValueError("В latest_model.json нет run_id")
    return str(value)


def _load_manifest(run_id: str, paths: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Читает манифест запуска из реестра."""
    relative = registry.manifest_relative(run_id, paths)
    return _read_json(relative), relative


def _sampling(metadata: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """Объединяет сведения о сэмплировании из метаданных и параметров."""
    value = metadata.get("sampling") or params.get("sampling") or {}
    if not isinstance(value, dict):
        value = {}
    return {
        "illustrative": bool(value.get("illustrative") or params.get("sampling_flag")),
        "fraction": value.get("fraction"),
        "entities_before": value.get("entities_before"),
        "entities_after": value.get("entities_after"),
    }


def _hash_rows(
    manifest: dict[str, Any] | None,
    ingest: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Формирует паспортные хеши с честной пометкой отсутствующих данных."""
    hashes = manifest.get("hashes", {}) if manifest else {}
    ingest = ingest or {}
    values = {
        "src_sha256": hashes.get("src_sha256") or ingest.get("source_sha256"),
        "cleaned_sha256": hashes.get("cleaned_sha256") or ingest.get("cleaned_sha256"),
        "excluded_sha256": ingest.get("excluded_sha256"),
        "config_sha256": hashes.get("config_sha256"),
        "env_lock_sha256": hashes.get("env_lock_sha256"),
        "code_git_hash": hashes.get("code_git_hash"),
    }
    return [
        {"name": name, "value": str(value) if value else UNVERIFIED}
        for name, value in values.items()
    ]


def _environment_rows(manifest: dict[str, Any] | None, relative: str) -> list[dict[str, str]]:
    """Формирует сведения об окружении и манифесте."""
    if manifest:
        packages = manifest.get("pip_freeze", [])
        values = {
            "Python": manifest.get("python") or UNVERIFIED,
            "Платформа": manifest.get("platform") or UNVERIFIED,
            "Пакетов в pip freeze": str(len(packages)) if packages else UNVERIFIED,
            "Манифест": relative,
            "Приёмка в реестре": manifest.get("acceptance_status") or UNVERIFIED,
        }
    else:
        values = {
            "Python (текущий)": sys.version.split()[0],
            "Платформа (текущая)": platform.platform(),
            "Пакетов в pip freeze": UNVERIFIED,
            "Манифест": f"{relative} (отсутствует)",
            "Приёмка в реестре": UNVERIFIED,
        }
    return [{"name": name, "value": str(value)} for name, value in values.items()]


def _history_context(ingest: dict[str, Any] | None) -> dict[str, Any]:
    """Описывает достаточность истории."""
    history = (ingest or {}).get("history", {})
    if not isinstance(history, dict):
        history = {}
    available = _finite(history.get("available_days"))
    required = _finite(history.get("required_days"))
    deficit = _finite(history.get("deficit"))
    sufficient = available is not None and required is not None and deficit == 0
    return {
        "available": _fmt(available, 0),
        "required": _fmt(required, 0),
        "deficit": _fmt(deficit, 0),
        "min_train_weeks": history.get("min_train_weeks"),
        "n_folds": history.get("n_folds"),
        "basis": history.get("basis") or UNVERIFIED,
        "sufficient": sufficient,
        "available_num": available,
        "required_num": required,
        "deficit_num": deficit,
    }


def _mean(values: list[float | None]) -> float | None:
    """Считает среднее конечных значений."""
    clean = [value for value in values if value is not None]
    return float(sum(clean) / len(clean)) if clean else None


def _fold_rows(
    metadata: dict[str, Any],
    evaluation: dict[str, Any] | None,
    ets: dict[str, Any] | None,
    sampled: bool,
) -> list[dict[str, Any]]:
    """Собирает метрики LightGBM, ETS и наивного прогноза по фолдам."""
    dates = {
        int(item.get("fold")): item
        for item in metadata.get("folds", [])
        if isinstance(item, dict) and item.get("fold") is not None
    }
    splits = {
        int(item.get("fold")): item
        for item in (evaluation or {}).get("splits", [])
        if isinstance(item, dict) and item.get("fold") is not None
    }
    ets_folds = {
        int(item.get("fold")): item
        for item in (ets or {}).get("folds", [])
        if isinstance(item, dict) and item.get("fold") is not None
    }
    rows: list[dict[str, Any]] = []
    for fold in sorted(set(splits) | set(ets_folds) | set(dates)):
        split = splits.get(fold, {})
        metrics = split.get("metrics", {}) if isinstance(split, dict) else {}
        baseline = split.get("baseline", {}) if isinstance(split, dict) else {}
        ets_item = ets_folds.get(fold, {})
        ets_metrics = ets_item.get("metrics", {}) if isinstance(ets_item, dict) else {}
        window = dates.get(fold, {})
        notes = [_tag(sampled)] if sampled else []
        if not ets_item:
            notes.append(f"ETS {UNVERIFIED}")
        rows.append(
            {
                "fold": fold,
                "train": window.get("train_start") or UNVERIFIED,
                "test": window.get("test_end") or UNVERIFIED,
                "lgbm_wape": _pct(metrics.get("wape")),
                "ets_wape": _pct(ets_metrics.get("wape")),
                "naive_wape": _pct(baseline.get("wape")),
                "lgbm_wape_value": _finite(metrics.get("wape")),
                "ets_wape_value": _finite(ets_metrics.get("wape")),
                "naive_wape_value": _finite(baseline.get("wape")),
                "lgbm_mase": _fmt(metrics.get("mase")),
                "ets_mase": _fmt(ets_metrics.get("mase")),
                "naive_mase": _fmt(baseline.get("mase")),
                "coverage": _pct(split.get("coverage")),
                "coverage_value": _finite(split.get("coverage")),
                "note": " ".join(item for item in notes if item),
            }
        )
    return rows


def _overall_metrics(
    evaluation: dict[str, Any] | None,
    ets: dict[str, Any] | None,
) -> dict[str, dict[str, float | None]]:
    """Считает средние метрики LightGBM, ETS и наивного прогноза."""
    splits = (evaluation or {}).get("splits", [])
    lgbm = {
        name: _mean([_finite(item.get("metrics", {}).get(name)) for item in splits])
        for name in ("wape", "mase", "mae", "rmse")
    }
    naive = {
        name: _mean([_finite(item.get("baseline", {}).get(name)) for item in splits])
        for name in ("wape", "mase", "mae", "rmse")
    }
    ets_values = (ets or {}).get("metrics", {})
    ets_metrics = {
        name: _finite(ets_values.get(name))
        for name in ("wape", "mase", "mae", "rmse")
    }
    if ets_metrics["wape"] is None:
        folds = (ets or {}).get("folds", [])
        ets_metrics = {
            name: _mean([_finite(item.get("metrics", {}).get(name)) for item in folds])
            for name in ("wape", "mase", "mae", "rmse")
        }
    for values in (lgbm, ets_metrics, naive):
        for name, value in list(values.items()):
            values[f"{name}_display"] = _pct(value) if name == "wape" else _fmt(value)
    return {"lightgbm": lgbm, "ets": ets_metrics, "naive": naive}


def _segment_rows(
    evaluation: dict[str, Any] | None,
    sampled: bool,
    limit: int = 40,
) -> dict[str, Any]:
    """Агрегирует WAPE LightGBM и наивного прогноза по сегментам."""
    buckets: dict[str, dict[str, Any]] = {}
    for row in (evaluation or {}).get("rows", []):
        split = str(row.get("разбиение", ""))
        if row.get("метрика") != "wape" or " / " not in split:
            continue
        label = split.split(" / ", 1)[1]
        bucket = buckets.setdefault(
            label,
            {"lightgbm": [], "naive": [], "folds": set(), "coverage": []},
        )
        value = _finite(row.get("значение"))
        delta = _finite(row.get("Δ к baseline"))
        if value is not None:
            bucket["lightgbm"].append(value)
        if value is not None and delta is not None:
            bucket["naive"].append(value - delta)
        if row.get("покрытие 80%") is not None:
            bucket["coverage"].append(_finite(row.get("покрытие 80%")))
        match = split.split(" / ", 1)[0]
        if match.startswith("fold "):
            bucket["folds"].add(match)
    rows: list[dict[str, Any]] = []
    for label, bucket in buckets.items():
        lgbm = _mean(bucket["lightgbm"])
        naive = _mean(bucket["naive"])
        coverage = _mean(bucket["coverage"])
        rows.append(
            {
                "label": label,
                "lgbm_value": lgbm,
                "naive_value": naive,
                "lgbm_wape": _pct(lgbm),
                "naive_wape": _pct(naive),
                "ets_wape": UNVERIFIED,
                "coverage": _pct(coverage),
                "folds": len(bucket["folds"]),
                "note": _tag(sampled),
            }
        )
    rows.sort(
        key=lambda item: (
            item["lgbm_value"] is None,
            -(item["lgbm_value"] or 0.0),
        )
    )
    return {"rows": rows[:limit], "total": len(rows), "truncated": max(0, len(rows) - limit)}


def _feature_importance_context(
    frame: pd.DataFrame | None,
    limit: int = 20,
) -> dict[str, Any]:
    """Готовит топ признаков по важности для GUI и статического отчёта."""
    if frame is None or frame.empty:
        return {
            "rows": [],
            "total": 0,
            "shown": 0,
            "reason": "Файл важности признаков отсутствует",
        }
    lookup = {str(name).lower(): name for name in frame.columns}
    feature_column = lookup.get("feature") or frame.columns[0]
    importance_column = lookup.get("importance")
    if importance_column is None:
        if len(frame.columns) < 2:
            return {
                "rows": [],
                "total": 0,
                "shown": 0,
                "reason": "В файле важности нет колонки importance",
            }
        importance_column = frame.columns[1]
    work = frame.loc[:, [feature_column, importance_column]].copy()
    work[importance_column] = pd.to_numeric(
        work[importance_column], errors="coerce"
    )
    work = work.dropna(subset=[feature_column, importance_column])
    if work.empty:
        return {
            "rows": [],
            "total": 0,
            "shown": 0,
            "reason": "Файл важности не содержит числовых значений",
        }
    total = float(work[importance_column].sum())
    maximum = float(work[importance_column].max())
    work = work.sort_values(importance_column, ascending=False)
    rows = [
        {
            "feature": str(row[feature_column]),
            "importance": _fmt(row[importance_column], 3),
            "share": _pct(float(row[importance_column]) / total) if total else UNVERIFIED,
            "raw": float(row[importance_column]),
            "width": dashboard_view.bar_width(
                float(row[importance_column]), maximum
            ),
        }
        for _, row in work.head(limit).iterrows()
    ]
    return {
        "rows": rows,
        "total": int(len(work)),
        "shown": len(rows),
        "reason": "",
    }


def _post_hoc_context(audit: dict[str, Any] | None) -> dict[str, Any]:
    """Разбирает подтверждение post-hoc признаков из отчёта аудита."""
    if not audit:
        return {
            "status": UNVERIFIED,
            "status_display": dashboard_view.status_label(UNVERIFIED),
            "rows": [],
            "errors": [],
            "note": "Отчёт аудита отсутствует",
        }
    checks = audit.get("checks", {})
    if not isinstance(checks, dict):
        checks = {}
    post = checks.get("post-hoc", {})
    point = checks.get("point-in-time", {})
    post = post if isinstance(post, dict) else {}
    point = point if isinstance(point, dict) else {}
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(scope: str, names: Any, status: str) -> None:
        """Добавляет признак в таблицу без дублей."""
        if not isinstance(names, list):
            return
        for name in names:
            value = str(name)
            key = (scope, value)
            if not value or key in seen:
                continue
            seen.add(key)
            rows.append({"scope": scope, "feature": value, "status": status})

    add("post-hoc", post.get("confirmed"), "подтверждён")
    add("post-hoc", post.get("unconfirmed_post_hoc"), "не подтверждён")
    add("post-hoc", post.get("features"), "активен")
    add("post-hoc", post.get("excluded_features"), "исключён")
    add("point-in-time", point.get("confirmed_post_hoc"), "подтверждён")
    add("point-in-time", point.get("unconfirmed_post_hoc"), "не подтверждён")
    errors: list[str] = []
    for value in (post.get("errors"), point.get("errors")):
        if isinstance(value, list):
            errors.extend(str(item) for item in value)
    note = ""
    if not rows:
        note = "Активных post-hoc признаков нет"
    status = str(
        post.get("status")
        or point.get("status")
        or audit.get("status")
        or UNVERIFIED
    )
    return {
        "status": status,
        "status_display": dashboard_view.status_label(status),
        "rows": rows,
        "errors": errors,
        "note": note,
    }


def _data_quality_context(
    ingest: dict[str, Any] | None,
    run: dict[str, Any],
    exclusions: dict[str, Any],
) -> dict[str, Any]:
    """Собирает паспорт источника и показатели качества данных."""
    ingest = ingest or {}
    history = ingest.get("history", {})
    history = history if isinstance(history, dict) else {}
    sampling = run.get("sampling", {})
    sampling = sampling if isinstance(sampling, dict) else {}
    read = _finite(ingest.get("rows_read"))
    excluded = _finite(ingest.get("rows_excluded"))
    kept = _finite(ingest.get("rows_kept"))
    if kept is None and read is not None and excluded is not None:
        kept = max(read - excluded, 0.0)
    fraction = _finite(sampling.get("fraction"))
    rows = [
        {
            "name": "Источник",
            "value": str(run.get("source") or ingest.get("source") or UNVERIFIED),
        },
        {
            "name": "Срез as_of",
            "value": str(run.get("as_of") or ingest.get("as_of") or UNVERIFIED),
        },
        {"name": "Строк прочитано", "value": _fmt(read, 0)},
        {"name": "Строк оставлено", "value": _fmt(kept, 0)},
        {"name": "Строк исключено", "value": _fmt(excluded, 0)},
        {"name": "Доля выборки", "value": _pct(fraction)},
        {
            "name": "Сущностей до",
            "value": _fmt(sampling.get("entities_before"), 0),
        },
        {
            "name": "Сущностей после",
            "value": _fmt(sampling.get("entities_after"), 0),
        },
        {
            "name": "Дней истории",
            "value": _fmt(history.get("available_days"), 0),
        },
        {
            "name": "Эмбарго, дней",
            "value": _fmt(history.get("embargo_days"), 0),
        },
    ]
    return {
        "rows": rows,
        "read": _fmt(read, 0),
        "kept": _fmt(kept, 0),
        "excluded": _fmt(excluded, 0),
        "sampled": bool(sampling.get("illustrative")),
        "fraction": _pct(fraction),
        "exclusions": exclusions,
        "info": str(exclusions.get("info") or ""),
        "excluded_sha256": str(ingest.get("excluded_sha256") or UNVERIFIED),
    }


def _audit_context(audit: dict[str, Any] | None) -> dict[str, Any]:
    """Описывает статус аудита утечек."""
    if not audit:
        return {
            "status": UNVERIFIED,
            "status_display": dashboard_view.status_label(UNVERIFIED),
            "blocking": [],
            "checks": [],
            "reason": "Отчёт аудита утечек отсутствует",
        }
    checks = audit.get("checks", {})
    rows = [
        {
            "name": name,
            "name_display": dashboard_view.parameter_label("ml_check", name),
            "status": str(value.get("status", UNVERIFIED)),
            "status_display": dashboard_view.status_label(value.get("status", UNVERIFIED)),
        }
        for name, value in checks.items()
        if isinstance(value, dict)
    ]
    status = str(audit.get("status") or UNVERIFIED)
    return {
        "status": status,
        "status_display": dashboard_view.status_label(status),
        "blocking": list(audit.get("blocking_checks", [])),
        "checks": rows,
        "reason": "",
    }


def _coverage_context(
    evaluation: dict[str, Any] | None,
    acceptance: dict[str, Any],
) -> dict[str, Any]:
    """Собирает покрытие интервалов по фолдам."""
    splits = (evaluation or {}).get("splits", [])
    by_fold = []
    for item in splits:
        raw = _finite(item.get("coverage"))
        by_fold.append(
            {
                "fold": item.get("fold", UNVERIFIED),
                "value": _pct(raw),
                "raw": raw,
                "width": dashboard_view.bar_width(raw, 1.0) if raw is not None else 0.0,
            }
        )
    overall = _mean([item["raw"] for item in by_fold])
    target = _finite(acceptance.get("coverage_min"))
    return {
        "by_fold": by_fold,
        "overall": _pct(overall),
        "overall_raw": overall,
        "overall_width": (
            dashboard_view.bar_width(overall, 1.0) if overall is not None else 0.0
        ),
        "target": _pct(target),
        "target_raw": target,
    }


def _reconciliation_context(reconciliation: dict[str, Any] | None) -> dict[str, Any]:
    """Описывает результат согласования иерархии и отклонения по метрикам."""
    if not reconciliation:
        return {
            "status": UNVERIFIED,
            "status_display": dashboard_view.status_label(UNVERIFIED),
            "method": UNVERIFIED,
            "method_display": UNVERIFIED,
            "tolerance": UNVERIFIED,
            "tolerance_raw": None,
            "max_deviation": UNVERIFIED,
            "max_deviation_raw": None,
            "deviations": [],
            "violations": UNVERIFIED,
            "reason": "Отчёт согласования отсутствует",
        }
    tolerance_raw = _finite(reconciliation.get("tolerance"))
    deviations = reconciliation.get("max_relative_deviation", {})
    rows: list[dict[str, Any]] = []
    if isinstance(deviations, dict):
        for name, value in deviations.items():
            raw = _finite(value)
            passed = (
                raw is not None
                and tolerance_raw is not None
                and abs(raw) <= tolerance_raw
            )
            rows.append(
                {
                    "name": str(name),
                    "name_display": dashboard_view.metric_label(name),
                    "deviation": _sci(raw),
                    "raw": raw,
                    "status": "PASS" if passed else ("FAIL" if raw is not None else UNVERIFIED),
                    "status_display": dashboard_view.status_label(
                        "PASS" if passed else ("FAIL" if raw is not None else UNVERIFIED)
                    ),
                }
            )
    else:
        raw = _finite(deviations)
        passed = (
            raw is not None
            and tolerance_raw is not None
            and abs(raw) <= tolerance_raw
        )
        rows.append(
            {
                "name": "максимум",
                "name_display": "максимум",
                "deviation": _sci(raw),
                "raw": raw,
                "status": "PASS" if passed else UNVERIFIED,
                "status_display": dashboard_view.status_label(
                    "PASS" if passed else UNVERIFIED
                ),
            }
        )
    values = [_finite(row["raw"]) for row in rows]
    finite_values = [abs(value) for value in values if value is not None]
    max_raw = max(finite_values) if finite_values else None
    method = str(reconciliation.get("method") or UNVERIFIED)
    status = str(reconciliation.get("status") or UNVERIFIED)
    return {
        "status": status,
        "status_display": dashboard_view.status_label(status),
        "method": method,
        "method_display": dashboard_view.parameter_label(
            "reconciliation_method", method
        ),
        "tolerance": _pct(tolerance_raw),
        "tolerance_raw": tolerance_raw,
        "max_deviation": _sci(max_raw),
        "max_deviation_raw": max_raw,
        "deviations": rows,
        "violations": str(reconciliation.get("violations", UNVERIFIED)),
        "reason": "",
    }


def _append_check(
    checks: list[dict[str, Any]],
    reasons: list[str],
    name: str,
    actual: str,
    target: str,
    passed: bool,
    reason: str,
) -> None:
    """Добавляет проверку приёмки и причину её провала."""
    status = "PASS" if passed else "FAIL"
    checks.append(
        {
            "name": name,
            "actual": actual,
            "target": target,
            "status": status,
            "status_display": dashboard_view.status_label(status),
        }
    )
    if not passed:
        reasons.append(reason)


def _threshold_checks(
    config: dict[str, Any],
    overall: dict[str, dict[str, float | None]],
    coverage: dict[str, Any],
    folds: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Проверяет числовые пороги WAPE, MASE, покрытия и числа фолдов."""
    limits = config.get("acceptance", {})
    lgbm = overall["lightgbm"]
    checks: list[dict[str, Any]] = []
    reasons: list[str] = []
    wape_max = _finite(limits.get("wape_max"))
    wape = lgbm.get("wape")
    _append_check(
        checks,
        reasons,
        "WAPE",
        _pct(wape),
        f"≤ {_pct(wape_max)}",
        wape is not None and (wape_max is None or wape <= wape_max),
        f"WAPE {_pct(wape)} > {_pct(wape_max)}",
    )
    mase_max = _finite(limits.get("mase_max"))
    mase = lgbm.get("mase")
    _append_check(
        checks,
        reasons,
        "MASE",
        _fmt(mase),
        f"≤ {_fmt(mase_max)}",
        mase is not None and (mase_max is None or mase <= mase_max),
        f"MASE {_fmt(mase)} > {_fmt(mase_max)}",
    )
    coverage_min = _finite(limits.get("coverage_min"))
    coverage_value = coverage.get("overall_raw")
    _append_check(
        checks,
        reasons,
        "Покрытие 80%",
        _pct(coverage_value),
        f"≥ {_pct(coverage_min)}",
        coverage_value is not None
        and (coverage_min is None or coverage_value >= coverage_min),
        f"покрытие {_pct(coverage_value)} < {_pct(coverage_min)}",
    )
    minimum = int(_finite(limits.get("min_folds")) or 0)
    _append_check(
        checks,
        reasons,
        "Фолды",
        str(folds),
        f"≥ {minimum}",
        folds >= minimum,
        f"фолдов {folds} < {minimum}",
    )
    return checks, reasons


def _acceptance_context(
    config: dict[str, Any],
    overall: dict[str, dict[str, float | None]],
    coverage: dict[str, Any],
    folds: int,
    audit: dict[str, Any],
    reconciliation: dict[str, Any],
    sampled: bool,
    forecast_present: bool,
    manifest_present: bool,
) -> dict[str, Any]:
    """Считает вердикт приёмки по порогам конфигурации."""
    checks, reasons = _threshold_checks(config, overall, coverage, folds)
    _append_check(
        checks,
        reasons,
        "Аудит утечек",
        str(audit.get("status")),
        "PASS",
        audit.get("status") == "PASS",
        f"аудит утечек: {audit.get('status')}",
    )
    _append_check(
        checks,
        reasons,
        "Согласование иерархии",
        str(reconciliation.get("status")),
        "PASS",
        reconciliation.get("status") == "PASS",
        f"согласование иерархии: {reconciliation.get('status')}",
    )
    _append_check(
        checks,
        reasons,
        "Выборка",
        "иллюстративная" if sampled else "полная",
        "полная",
        not sampled,
        "использована иллюстративная выборка",
    )
    _append_check(
        checks,
        reasons,
        "Манифест реестра",
        "есть" if manifest_present else "отсутствует",
        "есть",
        manifest_present,
        "манифест реестра отсутствует",
    )
    if reasons:
        status = "FAIL"
    elif not forecast_present:
        status = "PENDING"
        reasons.append("прогноз ещё не финализирован")
    else:
        status = "PASS"
    return {
        "status": status,
        "status_display": dashboard_view.status_label(status),
        "checks": checks,
        "reasons": reasons,
    }


def _exclusion_rows(
    ingest: dict[str, Any] | None,
    excluded: pd.DataFrame | None,
) -> dict[str, Any]:
    """Готовит список исключённых строк по причинам."""
    ingest = ingest or {}
    exclusions = ingest.get("exclusions", {})
    total_read = _finite(ingest.get("rows_read"))
    rows: list[dict[str, str]] = []
    info = ""
    if isinstance(exclusions, dict):
        for key, value in exclusions.items():
            if key == "promo_kept_for_ml":
                promo = _finite(value)
                info = f"Промо-строки сохранены для ML: {_fmt(promo, 0)}"
                continue
            if key in {"total_excluded", "total_kept", "rows_excluded", "rows_kept"}:
                continue
            count = _finite(value)
            if count is None:
                continue
            censored = key == "censor_excluded_from_train"
            reason = "цензурирование: последние 7 дней" if censored else key
            scope = "обучение" if censored else "факт"
            share = (count / total_read) if total_read else None
            rows.append(
                {
                    "reason": reason,
                    "scope": scope,
                    "count": _fmt(count, 0),
                    "share": _pct(share),
                }
            )
    if not rows and excluded is not None and not excluded.empty:
        column = "Примечание" if "Примечание" in excluded.columns else "_exclude"
        counts = excluded[column].fillna("без причины").value_counts()
        for reason, count in counts.items():
            share = (float(count) / total_read) if total_read else None
            rows.append(
                {
                    "reason": str(reason),
                    "scope": "факт",
                    "count": _fmt(count, 0),
                    "share": _pct(share),
                }
            )
    return {
        "rows": rows,
        "total": _fmt(ingest.get("rows_excluded"), 0),
        "read": _fmt(total_read, 0),
        "info": info,
    }


def _limitations(
    context: dict[str, Any],
    ets: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
) -> list[str]:
    """Формирует перечень ограничений отчёта."""
    values: list[str] = []
    if context["run"]["sampled"]:
        values.append(f"Использована иллюстративная выборка {ILLUSTRATIVE}")
    if not manifest:
        values.append(f"Манифест реестра отсутствует: паспорт окружения {UNVERIFIED}")
    if not ets:
        values.append(f"ETS-бенчмарк не рассчитан: сравнение с ETS {UNVERIFIED}")
    if context["audit"]["status"] != "PASS":
        values.append(f"Аудит утечек: {context['audit']['status']}")
    if context["reconciliation"]["status"] != "PASS":
        values.append(f"Согласование иерархии: {context['reconciliation']['status']}")
    if context["acceptance"]["status"] != "PASS":
        values.append(f"Приёмка: {context['acceptance']['status']}")
    if context["run"]["forecast_status"] == "draft":
        values.append("Прогноз имеет статус draft и не утверждён")
    for warning in (context["run"].get("warnings") or []):
        values.append(str(warning))
    return list(dict.fromkeys(values))


def _open_questions(context: dict[str, Any]) -> list[str]:
    """Формирует открытые вопросы для ответственного аналитика."""
    questions: list[str] = []
    if context["audit"]["blocking"]:
        questions.append(
            "Предоставить письменное подтверждение post-hoc или исключить "
            "post-hoc признаки из обучения."
        )
    if context["audit"]["status"] == UNVERIFIED:
        questions.append("Запустить аудит утечек и зафиксировать отчёт.")
    if context["overall"]["ets"]["wape"] is None:
        questions.append("Запустить ETS-бенчмарк на тех же фолдах.")
    if context["acceptance"]["status"] == "FAIL":
        questions.append(
            "Улучшить модель либо оформить письменное решение о причинах "
            "отклонения от acceptance."
        )
    if context["run"]["sampled"]:
        questions.append("Повторить прогон на полной выборке до управленческого использования.")
    if context["reconciliation"]["status"] != "PASS":
        questions.append("Проверить иерархические доли и допуск согласования.")
    if context["history"]["deficit_num"] and context["history"]["deficit_num"] > 0:
        questions.append("Расширить историю до минимально требуемой длины.")
    if context["exclusions"]["rows"]:
        questions.append("Подтвердить корректность причин исключения строк.")
    return questions


def _promo_marker_column() -> str:
    """Возвращает колонку признака промо из конфигурации горизонтов."""
    try:
        columns = storage.load_config().get("columns", {})
        return str(columns.get("promo_operation", "Вид операции (промо)"))
    except (ValueError, KeyError, OSError):
        return "Вид операции (промо)"


def _forecast_entity_keys(forecast: pd.DataFrame) -> pd.DataFrame | None:
    """Возвращает ключи сущностей прогноза, если они не агрегированы в ``Все``."""
    keys = ["Клиент", "Номенклатура", "Адрес доставки"]
    if not all(name in forecast.columns for name in keys):
        return None
    unique = forecast[keys].drop_duplicates()
    if unique.isin(["Все"]).any().any():
        return None
    return unique


def _ets_forecast_totals(
    ets: dict[str, Any] | None,
    metric: str,
    expected_as_of: Any = None,
) -> tuple[list[dict[str, Any]], str]:
    """Возвращает недельные итоги ETS, если они сопоставимы с прогнозом."""
    if not isinstance(ets, dict) or not ets:
        return [], "ETS не рассчитан"
    ets_metric = str(ets.get("metric") or "").strip()
    if ets_metric and ets_metric != metric:
        return [], (
            "ETS рассчитан для метрики "
            f"{dashboard_view.metric_label(ets_metric)}, а не "
            f"{dashboard_view.metric_label(metric)}"
        )
    ets_as_of = pd.to_datetime(ets.get("as_of"), errors="coerce")
    expected = pd.to_datetime(expected_as_of, errors="coerce")
    if not pd.isna(ets_as_of) and not pd.isna(expected):
        ets_as_of = pd.Timestamp(ets_as_of).normalize()
        expected = pd.Timestamp(expected).normalize()
        if ets_as_of != expected:
            return [], (
                "ETS рассчитан на другую дату среза: "
                f"{ets_as_of.date()} вместо {expected.date()}"
            )
    totals = ets.get("totals")
    if not isinstance(totals, list) or not totals:
        return [], "В ETS нет недельных итогов"
    rows: list[dict[str, Any]] = []
    for item in totals:
        if not isinstance(item, dict):
            continue
        week_end = pd.to_datetime(item.get("week_end"), errors="coerce")
        week_start = pd.to_datetime(item.get("week_start"), errors="coerce")
        value = _finite(item.get("forecast"))
        if pd.isna(week_end) or value is None:
            continue
        if pd.isna(week_start):
            week_start = week_end - pd.Timedelta(days=6)
        week = item.get("неделя") or item.get("week")
        try:
            week_number = int(week)
        except (TypeError, ValueError):
            week_number = len(rows) + 1
        rows.append(
            {
                "week": week_number,
                "week_start": pd.Timestamp(week_start).normalize(),
                "week_end": pd.Timestamp(week_end).normalize(),
                "value": float(value),
            }
        )
    if not rows:
        return [], "В ETS нет корректных недельных итогов"
    rows.sort(key=lambda row: (row["week_end"], row["week"]))
    return rows, ""


def _weekly_comparison_rows(
    forecast_frame: pd.DataFrame,
    forecast_col: str,
    ets_totals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Сопоставляет недельные итоги ETS с суммами LightGBM за те же дни."""
    if not ets_totals:
        return []
    dates = pd.to_datetime(forecast_frame["Дата"], errors="coerce")
    values = pd.to_numeric(forecast_frame[forecast_col], errors="coerce").fillna(0.0)
    rows: list[dict[str, Any]] = []
    for item in ets_totals:
        mask = (dates >= item["week_start"]) & (dates <= item["week_end"])
        lgbm_value = float(values[mask].sum()) if bool(mask.any()) else None
        rows.append(
            {
                "week": item["week"],
                "week_start": item["week_start"],
                "week_end": item["week_end"],
                "ets_value": item["value"],
                "lgbm_value": lgbm_value,
            }
        )
    return rows


def _empty_ets_context(reason: str) -> dict[str, Any]:
    """Возвращает единый пустой ETS-блок для таблиц дашборда."""
    return {
        "ets_weekly": [],
        "ets_total": UNVERIFIED,
        "ets_total_value": None,
        "ets_reason": reason,
        "ensemble_enabled": False,
        "ensemble_weight": "—",
    }


def _ensemble_weekly_rows(forecast_meta: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Возвращает недельные итоги LightGBM, ETS и ансамбля из метаданных."""
    block = (forecast_meta or {}).get("ensemble")
    if not isinstance(block, dict) or not bool(block.get("enabled", False)):
        return []
    rows = block.get("weekly")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _actual_forecast_data(
    paths: dict[str, Any],
    metadata: dict[str, Any],
    forecast_meta: dict[str, Any] | None,
    ets: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Готовит aligned-ряды факта, факта после среза и прогноза."""
    metric = str(metadata.get("metric") or "units")
    actual_col, forecast_col, lower_col, upper_col = METRIC_COLUMNS.get(
        metric, METRIC_COLUMNS["units"]
    )
    source = str(paths.get("cleaned_fact", "data/cleaned_fact.parquet"))
    forecast = _read_parquet(str(forecast_meta.get("file"))) if forecast_meta else None
    if forecast is None or "Дата" not in forecast or forecast_col not in forecast:
        return None
    future = forecast.copy()
    future["Дата"] = pd.to_datetime(future["Дата"], errors="coerce")
    future[forecast_col] = pd.to_numeric(
        future[forecast_col], errors="coerce"
    ).fillna(0.0)
    forecast_daily = (
        future.dropna(subset=["Дата"]).groupby("Дата")[forecast_col].sum()
    )
    if forecast_daily.empty:
        return None
    scenario = str(
        (forecast_meta or {}).get("promo_scenario")
        or metadata.get("promo_scenario")
        or "historical"
    ).strip().lower()
    as_of_raw = (forecast_meta or {}).get("as_of") or metadata.get("as_of")
    as_of = pd.to_datetime(as_of_raw, errors="coerce")
    if pd.isna(as_of):
        as_of = forecast_daily.index.min() - pd.Timedelta(days=1)
    as_of = pd.Timestamp(as_of).normalize()
    ets_totals, ets_reason = _ets_forecast_totals(ets, metric, as_of)
    ets_weekly = _weekly_comparison_rows(future, forecast_col, ets_totals)
    ets_total_value = (
        sum(row["ets_value"] for row in ets_weekly) if ets_weekly else None
    )

    daily = pd.Series(dtype="float64")
    promo_filtered = scenario != "none"
    if scenario == "none":
        promo_filtered = False
    facts = _read_parquet(source)
    if facts is not None and not facts.empty:
        facts = facts.copy()
        facts["Дата"] = pd.to_datetime(facts["Дата"], errors="coerce")
        facts[actual_col] = pd.to_numeric(
            facts[actual_col], errors="coerce"
        ).fillna(0.0)
        entity_keys = _forecast_entity_keys(future)
        if entity_keys is not None:
            facts = facts.merge(entity_keys, on=list(entity_keys.columns), how="inner")
        if scenario == "none":
            promo_col = _promo_marker_column()
            if promo_col in facts.columns:
                promo = (
                    facts[promo_col]
                    .astype("string")
                    .fillna("")
                    .str.strip()
                    .ne("")
                )
                facts = facts[~promo]
                promo_filtered = True
        daily = facts.dropna(subset=["Дата"]).groupby("Дата")[actual_col].sum()
    window = int((forecast_meta or {}).get("history_window_days", 120))
    start = as_of - pd.Timedelta(days=window)
    history = daily[(daily.index >= start) & (daily.index <= as_of)]
    actual_future = daily[
        (daily.index > as_of) & (daily.index <= forecast_daily.index.max())
    ]
    actual_label = "Факт non-promo" if scenario == "none" else "Факт"
    return {
        "history": history,
        "actual_future": actual_future,
        "forecast_daily": forecast_daily,
        "forecast": future,
        "actual_col": actual_col,
        "forecast_col": forecast_col,
        "lower_col": lower_col,
        "upper_col": upper_col,
        "as_of": as_of,
        "scenario": scenario,
        "actual_label": actual_label,
        "promo_filtered": promo_filtered,
        "ets_weekly": ets_weekly,
        "ets_total_value": ets_total_value,
        "ets_reason": ets_reason,
        "ensemble_weekly": _ensemble_weekly_rows(forecast_meta),
        "ensemble_weight": _finite(
            ((forecast_meta or {}).get("ensemble") or {}).get("weight")
        ),
    }


def _actual_forecast_comparison(data: dict[str, Any] | None) -> dict[str, Any]:
    """Считает KPI сравнения прогноза с фактом после среза."""
    if data is None:
        return {"available": False, "reason": "Нет данных прогноза"}
    if data["scenario"] == "none" and not data["promo_filtered"]:
        return {
            "available": False,
            "reason": "Нет колонки промо для сравнения с non-promo фактом",
        }
    actual = data["actual_future"]
    forecast = data["forecast_daily"]
    dates = actual.index.intersection(forecast.index)
    if len(dates) == 0:
        return {"available": False, "reason": "Нет совпадающих дат факта и прогноза"}
    actual_values = actual.loc[dates].to_numpy(dtype=float)
    forecast_values = forecast.loc[dates].to_numpy(dtype=float)
    denominator = float(abs(actual_values).sum())
    wape = (
        float(abs(actual_values - forecast_values).sum() / denominator)
        if denominator > 0
        else None
    )
    mae = float(abs(actual_values - forecast_values).mean())
    bias = (
        float((forecast_values.sum() - actual_values.sum()) / denominator)
        if denominator > 0
        else None
    )
    return {
        "available": True,
        "scenario": data["scenario"],
        "as_of": data["as_of"].strftime("%Y-%m-%d"),
        "dates": int(len(dates)),
        "actual": _fmt(actual_values.sum(), 0),
        "forecast": _fmt(forecast_values.sum(), 0),
        "wape": _pct(wape),
        "mae": _fmt(mae, 0),
        "bias": _pct(bias),
        "actual_label": data["actual_label"],
    }


def _actual_forecast_figure(
    paths: dict[str, Any],
    metadata: dict[str, Any],
    forecast_meta: dict[str, Any] | None,
) -> Any:
    """Строит график факта и прогноза с интервалом 80%."""
    import plotly.graph_objects as go

    data = _actual_forecast_data(paths, metadata, forecast_meta)
    if data is None:
        return None
    history = data["history"]
    actual_future = data["actual_future"]
    forecast_daily = data["forecast_daily"]
    forecast = data["forecast"]
    actual_col = data["actual_col"]
    lower_col = data["lower_col"]
    upper_col = data["upper_col"]
    band = pd.DataFrame()
    if {lower_col, upper_col}.issubset(forecast.columns):
        lower = pd.to_numeric(forecast[lower_col], errors="coerce").fillna(0.0)
        upper = pd.to_numeric(forecast[upper_col], errors="coerce").fillna(0.0)
        band = pd.DataFrame(
            {"Дата": forecast["Дата"], "low": lower, "high": upper}
        ).dropna()
        band = band.groupby("Дата")[["low", "high"]].sum()
        band = band.reindex(forecast_daily.index).fillna(0.0)

    visible: list[float] = []
    for series in (history, actual_future, forecast_daily):
        if not series.empty:
            visible.extend(series.astype(float).tolist())
    if not band.empty:
        visible.extend(band["low"].astype(float).tolist())
    y_max = max(visible) if visible else 0.0
    upper_max = float(band["high"].max()) if not band.empty else y_max
    clip_upper = upper_max > y_max * 4 if y_max > 0 else False
    y_limit = y_max * 1.25 if clip_upper and y_max > 0 else None
    display_high = band["high"].clip(upper=y_limit) if clip_upper and y_limit else None

    figure = go.Figure()
    if not band.empty:
        figure.add_trace(
            go.Scatter(
                x=band.index,
                y=band["low"],
                mode="lines",
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=band.index,
                y=display_high if display_high is not None else band["high"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(31,95,139,0.14)",
                name="80% интервал",
                hoverinfo="skip",
            )
        )
    if not history.empty:
        figure.add_trace(
            go.Scatter(
                x=history.index,
                y=history.values,
                name=data["actual_label"],
                mode="lines",
                line={"color": "#6b7785", "width": 2},
                hovertemplate=f"{data['actual_label']}: %{{y:,.0f}}<extra></extra>",
            )
        )
    if not actual_future.empty:
        figure.add_trace(
            go.Scatter(
                x=actual_future.index,
                y=actual_future.values,
                name=f"{data['actual_label']} после среза",
                mode="lines+markers",
                line={"color": "#2f855a", "width": 2, "dash": "dash"},
                marker={"size": 5},
                hovertemplate=f"{data['actual_label']}: %{{y:,.0f}}<extra></extra>",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=forecast_daily.index,
            y=forecast_daily.values,
            name="Прогноз",
            mode="lines+markers",
            line={"color": "#1f5f8b", "width": 3, "shape": "spline"},
            marker={"size": 6, "line": {"color": "white", "width": 1}},
            hovertemplate="Прогноз: %{y:,.0f}<extra></extra>",
        )
    )
    as_of = data["as_of"]
    figure.add_shape(
        type="line",
        xref="x",
        yref="paper",
        x0=as_of,
        x1=as_of,
        y0=0,
        y1=1,
        line={"color": "#9a6700", "width": 2, "dash": "dot"},
    )
    figure.add_annotation(
        x=as_of,
        y=1,
        xref="x",
        yref="paper",
        text="Срез",
        showarrow=False,
        yanchor="bottom",
        font={"color": "#9a6700", "size": 11},
    )
    title = f"{data['actual_label']} и прогноз на 6 недель"
    if clip_upper:
        title += " (верх интервала обрезан по шкале)"
    figure.update_layout(
        title=title,
        xaxis_title="Дата",
        yaxis_title=actual_col,
        template="plotly_white",
        height=450,
        margin={"l": 72, "r": 28, "t": 60, "b": 48},
        hovermode="x unified",
        hoverlabel={"bgcolor": "white", "font": {"size": 12}},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "center",
            "x": 0.5,
        },
        xaxis={"showgrid": False, "showline": True, "linecolor": "#d9e1e8"},
        yaxis={
            "tickformat": ",.0f",
            "rangemode": "tozero",
            "gridcolor": "#e8eef3",
            "zeroline": False,
        },
    )
    if y_limit is not None:
        figure.update_yaxes(range=[0, y_limit])
    return figure


def _weekly_comparison_series(
    data: dict[str, Any],
) -> tuple[list[str], list[float], list[float], list[float], bool, str]:
    """Готовит недельные ряды прогноза, ETS и ансамбля."""
    weekly = data.get("ets_weekly") or []
    ensemble_by_date = {
        str(row.get("week_end")): row for row in data.get("ensemble_weekly") or []
    }
    dates = [row["week_end"].strftime("%Y-%m-%d") for row in weekly]
    lgbm_values = [
        _finite(ensemble_by_date.get(date, {}).get("lgbm")) or row["lgbm_value"]
        for date, row in zip(dates, weekly, strict=True)
    ]
    ets_values = [
        _finite(ensemble_by_date.get(date, {}).get("ets")) or row["ets_value"]
        for date, row in zip(dates, weekly, strict=True)
    ]
    if ensemble_by_date:
        final_values = [
            _finite(ensemble_by_date.get(date, {}).get("ensemble")) or value
            for date, value in zip(dates, lgbm_values, strict=True)
        ]
        title = "Недельный прогноз: LightGBM, ETS и ансамбль"
    else:
        final_values = lgbm_values
        title = "Недельное сравнение прогноза и ETS"
    return dates, lgbm_values, ets_values, final_values, bool(ensemble_by_date), title


def _comparison_trace(
    go: Any,
    dates: list[str],
    values: list[float],
    name: str,
    color: str,
    width: int,
    dash: str,
    marker_size: int,
    hover: str,
    *,
    fill: bool = False,
) -> Any:
    """Создаёт аккуратную линию сравнения с подписью при наведении."""
    trace = go.Scatter(
        x=dates,
        y=values,
        name=name,
        mode="lines+markers",
        line={"color": color, "width": width, "dash": dash, "shape": "spline"},
        marker={"size": marker_size, "line": {"color": "white", "width": 1}},
        hovertemplate=f"{hover}: %{{y:,.0f}}<extra></extra>",
    )
    if fill:
        trace.fill = "tozeroy"
        trace.fillcolor = "rgba(31, 95, 139, 0.10)"
    return trace


def _style_weekly_figure(figure: Any, title: str, y_title: str) -> None:
    """Применяет единый визуальный стиль к недельному графику."""
    figure.update_layout(
        title=title,
        xaxis_title="Конец недели",
        yaxis_title=y_title,
        template="plotly_white",
        height=440,
        margin={"l": 70, "r": 28, "t": 60, "b": 48},
        hovermode="x unified",
        hoverlabel={"bgcolor": "white", "font": {"size": 12}},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "center",
            "x": 0.5,
        },
        xaxis={"showgrid": False, "showline": True, "linecolor": "#d9e1e8"},
        yaxis={
            "tickformat": ",.0f",
            "rangemode": "tozero",
            "gridcolor": "#e8eef3",
            "zeroline": False,
        },
    )


def _weekly_comparison_figure(
    paths: dict[str, Any],
    metadata: dict[str, Any],
    forecast_meta: dict[str, Any] | None,
    ets: dict[str, Any] | None,
) -> Any:
    """Строит недельный график LightGBM, ETS и итогового ансамбля."""
    import plotly.graph_objects as go

    data = _actual_forecast_data(paths, metadata, forecast_meta, ets=ets)
    if data is None:
        return None
    dates, lgbm, ets_values, final, ensemble_on, title = _weekly_comparison_series(
        data
    )
    if not dates:
        return None
    figure = go.Figure()
    final_name = "Итоговый прогноз (ансамбль)" if ensemble_on else "Прогноз"
    final_hover = "Ансамбль" if ensemble_on else "Прогноз"
    figure.add_trace(
        _comparison_trace(
            go, dates, final, final_name, "#1f5f8b", 4, "solid", 9, final_hover, fill=True
        )
    )
    if ensemble_on:
        figure.add_trace(
            _comparison_trace(
                go, dates, lgbm, "LightGBM до ансамбля", "#6f8495", 2, "dash", 6, "LightGBM"
            )
        )
    figure.add_trace(
        _comparison_trace(
            go, dates, ets_values, "ETS, бенчмарк", "#c26b1b", 2, "dashdot", 6, "ETS"
        )
    )
    _style_weekly_figure(figure, title, data["forecast_col"])
    return figure


def _fold_figure(folds: list[dict[str, Any]]) -> Any:
    """Строит WAPE LightGBM, ETS и naive по фолдам."""
    import plotly.graph_objects as go

    if not folds:
        return None
    labels = [f"fold {row.get('fold')}" for row in folds]
    figure = go.Figure()
    series = (
        ("LightGBM", "lgbm_wape_value", "#1f5f8b"),
        ("ETS", "ets_wape_value", "#c26b1b"),
        ("Naive", "naive_wape_value", "#7a869a"),
    )
    for name, key, color in series:
        values = [row.get(key) for row in folds]
        if all(value is None for value in values):
            continue
        figure.add_trace(
            go.Bar(
                x=labels,
                y=values,
                name=name,
                marker_color=color,
                hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>",
            )
        )
    if not figure.data:
        return None
    figure.update_layout(
        title="WAPE по фолдам: ниже — лучше",
        xaxis_title="Фолд",
        yaxis_title="WAPE",
        yaxis_tickformat=".0%",
        barmode="group",
        template="plotly_white",
        height=380,
        margin={"l": 56, "r": 24, "t": 50, "b": 44},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    return figure


def _segment_figure(segments: dict[str, Any]) -> Any:
    """Строит WAPE LightGBM и наивного прогноза по худшим сегментам."""
    import plotly.graph_objects as go

    rows = [
        row
        for row in segments.get("rows", [])
        if row.get("lgbm_value") is not None
    ][:12]
    if not rows:
        return None
    rows = list(reversed(rows))
    labels = [str(row["label"]) for row in rows]
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            y=labels,
            x=[row["lgbm_value"] for row in rows],
            name="LightGBM",
            orientation="h",
            marker_color="#1f5f8b",
            hovertemplate="LightGBM: %{x:.1%}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            y=labels,
            x=[row.get("naive_value") for row in rows],
            name="Наивный прогноз",
            orientation="h",
            marker_color="#7a869a",
            hovertemplate="Naive: %{x:.1%}<extra></extra>",
        )
    )
    figure.update_layout(
        title="WAPE по худшим сегментам: ниже — лучше",
        xaxis_title="WAPE",
        yaxis_title="Сегмент",
        xaxis_tickformat=".0%",
        barmode="group",
        template="plotly_white",
        height=max(360, len(rows) * 42 + 130),
        margin={"l": 190, "r": 24, "t": 50, "b": 44},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    return figure


def _coverage_figure(coverage: dict[str, Any]) -> Any:
    """Строит покрытие интервалов по фолдам с порогом приёмки."""
    import plotly.graph_objects as go

    rows = [
        row
        for row in coverage.get("by_fold", [])
        if row.get("raw") is not None
    ]
    if not rows:
        return None
    target = coverage.get("target_raw")
    colors = [
        "#b42318"
        if target is not None and float(row["raw"]) < float(target)
        else "#17663a"
        for row in rows
    ]
    figure = go.Figure(
        go.Bar(
            x=[f"fold {row['fold']}" for row in rows],
            y=[row["raw"] for row in rows],
            name="Покрытие 80%",
            marker_color=colors,
            text=[f"{float(row['raw']):.0%}" for row in rows],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="Покрытие: %{y:.1%}<extra></extra>",
        )
    )
    if target is not None:
        figure.add_hline(
            y=target,
            line_dash="dash",
            line_color="#9a6700",
            annotation_text=f"Цель {float(target):.0%}",
            annotation_position="top right",
        )
    figure.update_layout(
        title="Покрытие 80% интервала по фолдам",
        xaxis_title="Фолд",
        yaxis_title="Доля наблюдений в интервале",
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1.05],
        template="plotly_white",
        height=380,
        margin={"l": 60, "r": 24, "t": 50, "b": 44},
    )
    return figure


def _importance_figure(feature_importance: dict[str, Any]) -> Any:
    """Строит горизонтальную диаграмму топ-признаков LightGBM."""
    import plotly.graph_objects as go

    rows = [
        row
        for row in feature_importance.get("rows", [])
        if row.get("raw") is not None
    ][:15]
    if not rows:
        return None
    rows = list(reversed(rows))
    figure = go.Figure(
        go.Bar(
            x=[row["raw"] for row in rows],
            y=[str(row.get("feature") or "—") for row in rows],
            orientation="h",
            name="Важность",
            marker_color="#2f7d67",
            text=[str(row.get("share") or "") for row in rows],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Важность: %{x:,.4g}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Топ-15 признаков LightGBM",
        xaxis_title="Важность",
        yaxis_title="Признак",
        template="plotly_white",
        height=max(360, len(rows) * 32 + 120),
        margin={"l": 210, "r": 54, "t": 50, "b": 44},
    )
    return figure


@lru_cache(maxsize=1)
def _plotly_js() -> str:
    """Возвращает встроенный plotly.js без обращения к CDN."""
    from plotly.offline import get_plotlyjs

    return get_plotlyjs()


def _figure_html(figure: Any, div_id: str) -> str:
    """Сериализует фигуру без внешних script src."""
    return figure.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id=div_id,
        config={"displayModeBar": False, "responsive": True},
    )


def _charts(
    paths: dict[str, Any],
    metadata: dict[str, Any],
    forecast_meta: dict[str, Any] | None,
    segments: dict[str, Any],
    coverage: dict[str, Any],
    folds: list[dict[str, Any]] | None = None,
    feature_importance: dict[str, Any] | None = None,
    ets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Готовит inline-графики Plotly или честные пометки об их отсутствии."""
    payload = {
        "actual_vs_forecast": "",
        "weekly_comparison": "",
        "folds": "",
        "segments": "",
        "importance": "",
        "coverage": "",
        "reason": "",
    }
    try:
        actual = _actual_forecast_figure(paths, metadata, forecast_meta)
        weekly = _weekly_comparison_figure(paths, metadata, forecast_meta, ets)
        fold = _fold_figure(folds or [])
        segment = _segment_figure(segments)
        importance = _importance_figure(feature_importance or {})
        coverage_figure = _coverage_figure(coverage)
        payload.update(
            {
                "actual_vs_forecast": (
                    _figure_html(actual, "chart-actual-forecast") if actual else ""
                ),
                "weekly_comparison": (
                    _figure_html(weekly, "chart-weekly-comparison")
                    if weekly
                    else ""
                ),
                "folds": _figure_html(fold, "chart-folds") if fold else "",
                "segments": (
                    _figure_html(segment, "chart-segments") if segment else ""
                ),
                "importance": (
                    _figure_html(importance, "chart-importance")
                    if importance
                    else ""
                ),
                "coverage": (
                    _figure_html(coverage_figure, "chart-coverage")
                    if coverage_figure
                    else ""
                ),
            }
        )
    except ImportError:
        payload["reason"] = "Plotly не установлен"
    except (KeyError, TypeError, ValueError) as exc:
        payload["reason"] = f"Не удалось построить графики: {exc}"
    payload["has_charts"] = any(
        payload[key]
        for key in (
            "actual_vs_forecast",
            "weekly_comparison",
            "folds",
            "segments",
            "importance",
            "coverage",
        )
    )
    if not payload["has_charts"] and not payload["reason"]:
        payload["reason"] = "Нет данных для графиков"
    payload["plotly_js"] = _plotly_js() if payload["has_charts"] else ""
    return payload


def _render(context: dict[str, Any]) -> tuple[str, str]:
    """Рендерит Markdown и HTML из Jinja2-шаблонов."""
    markdown_env = _jinja_environment()
    html_env = _jinja_environment(autoescape_html=True)
    markdown = markdown_env.get_template("report.md.j2").render(**context)
    html = html_env.get_template("report.html.j2").render(**context)
    return markdown, html


def _load_artifacts(
    selected: str,
    paths: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Загружает артефакты запуска, допуская отсутствие необязательных файлов."""
    models = str(paths.get("models", "data/models"))
    evaluations = str(paths.get("evaluations", "data/evaluations"))
    audits = str(paths.get("audits", "data/audits"))
    forecasts = str(paths.get("forecasts", "data/forecasts"))
    manifest, manifest_path = _load_manifest(selected, paths)
    return {
        "metadata": _read_json(f"{models}/{selected}/metadata.json") or {},
        "params": _read_json(f"{models}/{selected}/params.json") or {},
        "evaluation": _read_json(f"{evaluations}/{selected}.json"),
        "ets": _read_json(f"{evaluations}/{selected}_ets.json"),
        "audit": _read_json(f"{audits}/{selected}_leakage.json"),
        "forecast": _read_json(f"{forecasts}/{selected}/forecast_6w_metadata.json"),
        "reconciliation": _read_json(
            f"{forecasts}/{selected}/reconciliation_check.json"
        ),
        "ingest": _read_json(str(paths.get("ingest_log", "data/ingest_log.json"))),
        "manifest": manifest,
        "manifest_path": manifest_path,
        "excluded": _read_parquet(
            str(paths.get("excluded_rows", "data/excluded_rows.parquet"))
        ),
        "feature_importance": _read_csv(
            f"{models}/{selected}/feature_importance.csv"
        ),
    }


def _run_block(
    selected: str,
    artifacts: dict[str, Any],
    config: dict[str, Any],
    flow_run_id: str | None,
) -> dict[str, Any]:
    """Собирает паспорт запуска."""
    metadata = artifacts["metadata"]
    ingest = artifacts["ingest"]
    forecast_meta = artifacts["forecast"]
    manifest = artifacts["manifest"]
    sampling = _sampling(metadata, artifacts["params"])
    warnings: list[str] = []
    if isinstance(metadata.get("warnings"), list):
        warnings.extend(metadata["warnings"])
    warnings.extend((forecast_meta or {}).get("warnings", []) or [])
    launch_status = (
        "completed" if forecast_meta else ("trained" if metadata else UNVERIFIED)
    )
    forecast_status = (forecast_meta or {}).get("status") or UNVERIFIED
    metric = (
        metadata.get("metric")
        or config.get("data", {}).get("metric")
        or UNVERIFIED
    )
    candidate = metadata.get("candidate") or UNVERIFIED
    return {
        "run_id": selected,
        "flow_run_id": (manifest or {}).get("flow_run_id") or flow_run_id or UNVERIFIED,
        "launch_status": launch_status,
        "launch_status_display": dashboard_view.status_label(launch_status),
        "forecast_status": forecast_status,
        "forecast_status_display": dashboard_view.status_label(forecast_status),
        "as_of": metadata.get("as_of") or (ingest or {}).get("as_of") or UNVERIFIED,
        "metric": metric,
        "metric_display": dashboard_view.metric_label(metric),
        "candidate": candidate,
        "candidate_display": dashboard_view.parameter_label("candidate", candidate),
        "created_at": (
            metadata.get("created_at")
            or (manifest or {}).get("started_at")
            or UNVERIFIED
        ),
        "source": str(
            metadata.get("data_input") or (ingest or {}).get("source") or UNVERIFIED
        ),
        "sampled": bool(sampling["illustrative"]),
        "sampling": sampling,
        "warnings": warnings,
    }


def _build_context(
    selected: str,
    artifacts: dict[str, Any],
    config: dict[str, Any],
    flow_run_id: str | None,
) -> dict[str, Any]:
    """Собирает контекст шаблонов и вердикт приёмки."""
    metadata = artifacts["metadata"]
    evaluation = artifacts["evaluation"]
    ets = artifacts["ets"]
    ingest = artifacts["ingest"]
    manifest = artifacts["manifest"]
    forecast_meta = artifacts["forecast"]
    run = _run_block(selected, artifacts, config, flow_run_id)
    folds = _fold_rows(metadata, evaluation, ets, run["sampled"])
    overall = _overall_metrics(evaluation, ets)
    segments = _segment_rows(evaluation, run["sampled"])
    audit = _audit_context(artifacts["audit"])
    post_hoc = _post_hoc_context(artifacts["audit"])
    feature_importance = _feature_importance_context(artifacts["feature_importance"])
    coverage = _coverage_context(evaluation, config.get("acceptance", {}))
    reconciliation = _reconciliation_context(artifacts["reconciliation"])
    exclusions = _exclusion_rows(ingest, artifacts["excluded"])
    data_quality = _data_quality_context(ingest, run, exclusions)
    acceptance = _acceptance_context(
        config,
        overall,
        coverage,
        len(folds),
        audit,
        reconciliation,
        run["sampled"],
        forecast_meta is not None,
        manifest is not None,
    )
    context = {
        "title": f"ML-отчёт {selected}",
        "run": run,
        "generated_at": _utc_now(),
        "hashes": _hash_rows(manifest, ingest),
        "environment": _environment_rows(manifest, artifacts["manifest_path"]),
        "history": _history_context(ingest),
        "folds": folds,
        "overall": overall,
        "segments": segments,
        "audit": audit,
        "post_hoc": post_hoc,
        "feature_importance": feature_importance,
        "coverage": coverage,
        "reconciliation": reconciliation,
        "acceptance": acceptance,
        "exclusions": exclusions,
        "data_quality": data_quality,
        "manifest": manifest or {},
        "manifest_path": artifacts["manifest_path"],
        "limitations": [],
        "questions": [],
        "forecast_ensemble": {
            "enabled": bool(_ensemble_weekly_rows(forecast_meta)),
            "weight": (
                _fmt(((forecast_meta or {}).get("ensemble") or {}).get("weight"), 3)
            ),
        },
        "charts": {},
        "unverified": UNVERIFIED,
        "illustrative": ILLUSTRATIVE,
    }
    context["limitations"] = _limitations(context, ets, manifest)
    context["questions"] = _open_questions(context)
    return context


def generate_report(
    run_id: str | None = None,
    config_path: str = DEFAULT_CONFIG,
    *,
    output_dir: str | None = None,
    flow_run_id: str | None = None,
) -> dict[str, Any]:
    """Создаёт Markdown и self-contained HTML-отчёт по артефактам запуска.

    Args:
        run_id: идентификатор модели; по умолчанию последняя обученная.
        config_path: конфигурация путей и порогов acceptance.
        output_dir: необязательный каталог отчётов вместо ``paths.reports``.
        flow_run_id: необязательный идентификатор Prefect-flow.

    Returns:
        Пути отчётов, статус приёмки и список ограничений.
    """
    config = storage.load_yaml_config(config_path, required=("paths",))
    paths = config["paths"]
    selected = _resolve_run_id(run_id, paths)
    artifacts = _load_artifacts(selected, paths, config)
    context = _build_context(selected, artifacts, config, flow_run_id)
    metadata = artifacts["metadata"]
    context["charts"] = _charts(
        paths,
        metadata,
        artifacts["forecast"],
        context["segments"],
        context["coverage"],
        ets=artifacts["ets"],
    )
    markdown, html = _render(context)
    reports = output_dir or str(paths.get("reports", DEFAULT_REPORTS))
    markdown_relative = f"{reports}/{selected}.md"
    html_relative = f"{reports}/{selected}.html"
    storage.write_text_atomic(markdown_relative, markdown)
    storage.write_text_atomic(html_relative, html)
    return {
        "run_id": selected,
        "markdown": markdown_relative,
        "html": html_relative,
        "acceptance_status": context["acceptance"]["status"],
        "acceptance_reasons": context["acceptance"]["reasons"],
        "manifest": artifacts["manifest_path"],
        "charts": {
            key: bool(context["charts"].get(key))
            for key in (
                "actual_vs_forecast",
                "weekly_comparison",
                "segments",
                "coverage",
            )
        },
    }


def _run_status_rows(runs: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Готовит строки реестра для статического dashboard."""
    rows = []
    for run in runs:
        acceptance = str(run.get("acceptance_status") or UNVERIFIED)
        status = str(run.get("status") or UNVERIFIED)
        rows.append(
            {
                "run_id": str(run.get("run_id") or UNVERIFIED),
                "started": str(run.get("started_at") or UNVERIFIED),
                "finished": str(run.get("finished_at") or UNVERIFIED),
                "status": status,
                "status_label": dashboard_view.status_label(status),
                "status_tone": dashboard_view.status_tone(status),
                "acceptance": acceptance,
                "acceptance_label": dashboard_view.status_label(acceptance),
                "acceptance_tone": dashboard_view.status_tone(acceptance),
                "sampled": "да" if run.get("sampled_flag") else "нет",
                "days": _fmt(run.get("days_available"), 0),
                "rows": _fmt(run.get("rows_used"), 0),
            }
        )
    return rows


def _forecast_rows(
    paths: dict[str, Any],
    selected: str | None,
    metric: str = "units",
    ets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Суммирует прогноз по датам и клиентам для статического dashboard."""
    if not selected:
        return {
            "by_date": [],
            "by_client": [],
            "reason": "Запуск не выбран",
            "comparison": {"available": False, "reason": "Запуск не выбран"},
            **_empty_ets_context("Запуск не выбран"),
        }
    forecasts = str(paths.get("forecasts", "data/forecasts"))
    frame = _read_parquet(f"{forecasts}/{selected}/forecast_6w.parquet")
    if frame is None or frame.empty:
        return {
            "by_date": [],
            "by_client": [],
            "reason": "Файл прогноза отсутствует",
            "comparison": {"available": False, "reason": "Файл прогноза отсутствует"},
            **_empty_ets_context("Файл прогноза отсутствует"),
        }
    columns = METRIC_COLUMNS.get(metric, METRIC_COLUMNS["units"])
    date_column, target = "Дата", columns[1]
    lower, upper = columns[2], columns[3]
    required = [date_column, target, lower, upper]
    if any(name not in frame.columns for name in required):
        return {
            "by_date": [],
            "by_client": [],
            "reason": "Нет колонок прогноза",
            **_empty_ets_context("Нет колонок прогноза"),
        }
    work = frame.loc[:, required + (["Клиент"] if "Клиент" in frame else [])].copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce")
    work = work.dropna(subset=[date_column])
    by_date = (
        work.groupby(date_column, as_index=False)[[target, lower, upper]]
        .sum()
        .sort_values(date_column)
    )
    dates = [
        {
            "date": row[date_column].strftime("%Y-%m-%d"),
            "forecast": _fmt(row[target], 0),
            "lower": _fmt(row[lower], 0),
            "upper": _fmt(row[upper], 0),
        }
        for _, row in by_date.iterrows()
    ]
    clients: list[dict[str, str]] = []
    if "Клиент" in work.columns:
        top = (
            work.groupby("Клиент", as_index=False)[target]
            .sum()
            .sort_values(target, ascending=False)
            .head(10)
        )
        clients = [
            {"client": str(row["Клиент"]), "forecast": _fmt(row[target], 0)}
            for _, row in top.iterrows()
        ]
    forecast_meta = _read_json(
        f"{forecasts}/{selected}/forecast_6w_metadata.json"
    ) or {}
    if "file" not in forecast_meta:
        forecast_meta["file"] = f"{forecasts}/{selected}/forecast_6w.parquet"
    model_meta = _read_json(
        f"{paths.get('models', 'data/models')}/{selected}/metadata.json"
    ) or {}
    expected_as_of = forecast_meta.get("as_of") or model_meta.get("as_of")
    ets_totals, ets_reason = _ets_forecast_totals(ets, metric, expected_as_of)
    weekly = _weekly_comparison_rows(work, target, ets_totals)
    ensemble_rows = _ensemble_weekly_rows(forecast_meta)
    ensemble_by_date = {str(row.get("week_end")): row for row in ensemble_rows}
    ets_weekly = [
        {
            "week": row["week"],
            "week_start": row["week_start"].strftime("%Y-%m-%d"),
            "week_end": row["week_end"].strftime("%Y-%m-%d"),
            "lgbm": _fmt(
                ensemble_by_date.get(row["week_end"].strftime("%Y-%m-%d"), {}).get(
                    "lgbm", row["lgbm_value"]
                ),
                0,
            ),
            "ets": _fmt(row["ets_value"], 0),
            "ensemble": _fmt(
                ensemble_by_date.get(row["week_end"].strftime("%Y-%m-%d"), {}).get(
                    "ensemble", row["lgbm_value"]
                ),
                0,
            ),
            "lgbm_value": row["lgbm_value"],
            "ets_value": row["ets_value"],
        }
        for row in weekly
    ]
    ets_total_value = (
        sum(row["ets_value"] for row in weekly) if weekly else None
    )
    comparison = _actual_forecast_comparison(
        _actual_forecast_data(paths, model_meta, forecast_meta, ets=ets)
    )
    return {
        "by_date": dates,
        "by_client": clients,
        "reason": "",
        "comparison": comparison,
        "ets_weekly": ets_weekly,
        "ets_total": _fmt(ets_total_value, 0),
        "ets_total_value": ets_total_value,
        "ets_reason": ets_reason,
        "ensemble_enabled": bool(ensemble_rows),
        "ensemble_weight": _fmt(
            (forecast_meta.get("ensemble") or {}).get("weight"), 3
        ) if isinstance(forecast_meta.get("ensemble"), dict) else "—",
    }


def build_dashboard_context(
    config_path: str = DEFAULT_CONFIG,
    *,
    run_id: str | None = None,
    output_dir: str | None = None,
    include_charts: bool = False,
) -> dict[str, Any]:
    """Собирает данные дашборда для HTML-отчёта и Tkinter-окна.

    Args:
        config_path: конфигурация путей и параметров дашборда.
        run_id: идентификатор запуска; по умолчанию latest-запуск из реестра
            (latest-модель — только при пустом реестре).
        output_dir: необязательный каталог отчётов.
        include_charts: добавить inline-графики Plotly для HTML-снимка.

    Returns:
        Контекст с реестром, метриками, прогнозом, аудитом и манифестом.

    Raises:
        ValueError: конфигурация или артефакты запуска повреждены.
        OSError: файлы конфигурации или артефактов недоступны.
    """
    config = storage.load_yaml_config(config_path, required=("paths",))
    paths = config["paths"]
    metric = str(config.get("data", {}).get("metric") or "units")
    runs = dashboard_data.read_runs(paths)
    selected = dashboard_data.resolve_run(runs, run_id)
    if not selected:
        try:
            selected = _resolve_run_id(None, paths)
        except ValueError:
            selected = None
    context: dict[str, Any] = {
        "title": "ML dashboard",
        "generated_at": _utc_now(),
        "runs": _run_status_rows(runs),
        "selected": selected or UNVERIFIED,
        "report_link": "",
        "metric": metric,
        "metric_label": dashboard_view.metric_label(metric),
        "forecast": {
            "by_date": [],
            "by_client": [],
            "reason": "Запуск не выбран",
            "comparison": {"available": False, "reason": "Запуск не выбран"},
            **_empty_ets_context("Запуск не выбран"),
        },
        "run": {},
        "folds": [],
        "overall": {},
        "segments": {"rows": [], "total": 0, "truncated": 0},
        "audit": _audit_context(None),
        "post_hoc": _post_hoc_context(None),
        "feature_importance": _feature_importance_context(None),
        "coverage": _coverage_context(None, {}),
        "reconciliation": _reconciliation_context(None),
        "exclusions": _exclusion_rows(None, None),
        "data_quality": _data_quality_context(None, {}, _exclusion_rows(None, None)),
        "history": _history_context(None),
        "acceptance": {
            "status": UNVERIFIED,
            "status_display": dashboard_view.status_label(UNVERIFIED),
            "checks": [],
            "reasons": [],
        },
        "hashes": [],
        "environment": _environment_rows(None, ""),
        "manifest": {},
        "manifest_json": "",
        "manifest_path": UNVERIFIED,
        "limitations": [],
        "questions": [],
        "wape_causes": [],
        "error_contribution": {"dimensions": [], "priority_ranking": [], "WAPE_total_pp": math.nan, "acceptance_wape_pp": math.nan},
        "charts": {
            "has_charts": False,
            "reason": "Запуск не выбран",
            "plotly_js": "",
        },
        "artifacts": [],
        "decisions": [],
        "metrics": [],
        "unverified": UNVERIFIED,
        "illustrative": ILLUSTRATIVE,
    }
    if selected:
        artifacts = _load_artifacts(selected, paths, config)
        built = _build_context(selected, artifacts, config, None)
        children = dashboard_data.read_children(selected, paths)
        context.update(
            {
                "run": built["run"],
                "folds": built["folds"],
                "overall": built["overall"],
                "segments": built["segments"],
                "audit": built["audit"],
                "post_hoc": built["post_hoc"],
                "feature_importance": built["feature_importance"],
                "coverage": built["coverage"],
                "reconciliation": built["reconciliation"],
                "exclusions": built["exclusions"],
                "data_quality": built["data_quality"],
                "history": built["history"],
                "acceptance": built["acceptance"],
                "hashes": built["hashes"],
                "environment": built["environment"],
                "manifest": built["manifest"],
                "manifest_json": (
                    json.dumps(built["manifest"], ensure_ascii=False, indent=2)
                    if built["manifest"]
                    else ""
                ),
                "manifest_path": built["manifest_path"],
                "limitations": built["limitations"],
                "questions": built["questions"],
                "artifacts": children["artifacts"],
                "decisions": children["decisions"],
                "metrics": children["metrics"],
                "report_link": f"{selected}.html",
                "forecast": _forecast_rows(
                    paths, selected, metric, ets=artifacts["ets"]
                ),
            }
        )
        evals = str(paths.get('evaluations', 'data/evaluations'))
        dust_path = storage.resolve_writable(f'{evals}/{selected}_dust.json')
        bias_path = storage.resolve_writable(f'{evals}/{selected}_bias_after_asof.json')
        ec_path = storage.resolve_writable(f'{evals}/{selected}_error_contribution.json')
        context['dust'] = storage.read_json(str(dust_path)) if dust_path.is_file() else {}
        context['bias_after'] = storage.read_json(str(bias_path)) if bias_path.is_file() else {}
        error_contribution = (
            storage.read_json(str(ec_path)) if ec_path.is_file() else {}
        )
        if not error_contribution:
            evaluation = artifacts.get("evaluation") or {}
            embedded = evaluation.get("error_contribution")
            if isinstance(embedded, dict):
                error_contribution = embedded
        context['error_contribution'] = error_contribution or {"dimensions": [], "priority_ranking": [], "WAPE_total_pp": math.nan, "acceptance_wape_pp": math.nan}

    # Horizon passport (v2)
    context['horizon_passport'] = {"rows": [], "identity": "", "schema": None}
    if selected:
        hp_path = storage.resolve_writable(f"{evals}/{selected}_horizon_passport.json")
        hp = None
        if hp_path.is_file():
            hp = storage.read_json(str(hp_path))
        else:
            # fallback to known report location
            for cand in [storage.resolve_writable(f"reports/{selected}/baseline_v2_passport.json"), storage.resolve_writable("reports/baseline_v2_passport.json")]:
                if cand.is_file():
                    hp = storage.read_json(str(cand))
                    break
        if isinstance(hp, dict):
            context['horizon_passport'] = hp

        if include_charts:
            context["charts"] = _charts(
                paths,
                artifacts["metadata"],
                artifacts["forecast"],
                built["segments"],
                built["coverage"],
                built["folds"],
                built["feature_importance"],
                artifacts["ets"],
            )
    else:
        context['dust'] = {}
        context['bias_after'] = {}
    context["wape_causes"] = dashboard_view.wape_cause_rows(context)

    # Noise floor diagnostic (M1/M2/M3 proxy) - read-only
    context["noise_floor"] = {}
    if selected:
        nf_path = storage.resolve_writable(f"{evals}/{selected}_noise_floor_v3.json")
        nf = None
        if nf_path.is_file():
            nf = storage.read_json(str(nf_path))
        else:
            for cand in [storage.resolve_writable(f"reports/{selected}/noise_floor_v3.json"), storage.resolve_writable("reports/noise_floor_v3.json")]:
                if cand.is_file():
                    nf = storage.read_json(str(cand))
                    break
        if isinstance(nf, dict):
            context["noise_floor"] = nf
    context["reports"] = str(output_dir or paths.get("reports", DEFAULT_REPORTS))
    return context


def generate_static_dashboard(
    config_path: str = DEFAULT_CONFIG,
    *,
    output_dir: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Создаёт автономный ``dashboard.html`` без Streamlit и сети."""
    context = build_dashboard_context(
        config_path,
        run_id=run_id,
        output_dir=output_dir,
        include_charts=True,
    )
    env = _jinja_environment(autoescape_html=True)
    html = env.get_template("dashboard.html.j2").render(**context)
    relative = f"{context['reports']}/{DEFAULT_DASHBOARD}"
    storage.write_text_atomic(relative, html)
    return {
        "selected": context["selected"],
        "html": relative,
        "runs": len(context["runs"]),
        "acceptance_status": context["acceptance"]["status"],
        "charts": {
            key: bool(context["charts"].get(key))
            for key in (
                "actual_vs_forecast",
                "weekly_comparison",
                "folds",
                "segments",
                "importance",
                "coverage",
            )
        },
    }


def build_parser() -> argparse.ArgumentParser:
    """Собирает CLI отчёта."""
    parser = argparse.ArgumentParser(description="Markdown/HTML-отчёт по ML-запуску")
    parser.add_argument("--run-id", default=None, help="run_id модели; по умолчанию latest")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="конфигурация модели")
    parser.add_argument("--output-dir", default=None, help="каталог отчётов")
    parser.add_argument(
        "--static-dashboard",
        action="store_true",
        help="собрать data/reports/dashboard.html без веб-сервера",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа ``python -m src.report``."""
    args = build_parser().parse_args(argv)
    try:
        if args.static_dashboard:
            result = generate_static_dashboard(
                config_path=args.config,
                output_dir=args.output_dir,
                run_id=args.run_id,
            )
            print(f"Dashboard: {result['html']}")
            print(f"Запусков: {result['runs']}; выбран: {result['selected']}")
            print(f"Приёмка: {result['acceptance_status']}")
            return 0
        result = generate_report(
            args.run_id,
            config_path=args.config,
            output_dir=args.output_dir,
        )
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Markdown: {result['markdown']}")
    print(f"HTML: {result['html']}")
    print(f"Приёмка: {result['acceptance_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
