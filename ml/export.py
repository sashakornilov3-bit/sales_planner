from __future__ import annotations

"""Экспорт ML-артефактов и прогноза в многостраничный Excel."""

import io
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from ml.progress import ProgressCallback, report_progress
from storage import (
    load_config,
    load_yaml_config,
    read_json,
    read_parquet,
    resolve_metric,
    resolve_writable,
    write_excel_book,
)

HORIZON_PATTERN = re.compile(r"^\d+w$")
RUN_PATTERN = re.compile(r"^[\w-]+$")


def _flat(value: Any) -> Any:
    """Приводит вложенные структуры к строке для Excel-таблицы."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _rows_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Создаёт таблицу из списка словарей с явной заглушкой для пустого списка."""
    if not rows:
        return pd.DataFrame([{"статус": "нет данных"}])
    return pd.DataFrame([{key: _flat(value) for key, value in row.items()} for row in rows])


def _optional_json(relative: str, warnings: list[str], label: str) -> dict[str, Any]:
    """Читает необязательный JSON и сообщает о его отсутствии в предупреждениях."""
    try:
        payload = read_json(relative)
    except ValueError:
        warnings.append(f"{label} не найден или повреждён")
        return {}
    if not isinstance(payload, dict):
        warnings.append(f"{label} имеет неожиданную структуру")
        return {}
    return payload


def _read_text(relative: str) -> str | None:
    """Читает текстовый артефакт, если он существует."""
    path = resolve_writable(relative)
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _resolve_run_id(run_id: str | None, paths: dict[str, Any]) -> str:
    """Берёт явный run_id или последнюю обученную модель."""
    selected = str(run_id) if run_id else ""
    if not selected:
        latest = read_json(str(paths["latest_model"]))
        value = latest.get("run_id") if isinstance(latest, dict) else None
        selected = str(value or "")
    if not selected or not RUN_PATTERN.fullmatch(selected):
        raise ValueError("Не удалось определить корректный run_id для экспорта")
    return selected


def _resolve_output(output: str | None, selected: str, settings: dict[str, Any]) -> str:
    """Формирует относительный путь XLSX внутри каталога данных."""
    relative = str(output or settings["output_template"]).strip()
    if "{run_id}" in relative:
        relative = relative.format(run_id=selected)
    if not relative.lower().endswith(".xlsx"):
        raise ValueError("Путь ML-экспорта должен заканчиваться на .xlsx")
    return relative


def _horizon_token(value: str | None) -> str:
    """Проверяет, что горизонт прогноза имеет вид 1w, 3w, 6w."""
    token = str(value or "").strip()
    if not HORIZON_PATTERN.fullmatch(token):
        raise ValueError(f"Некорректный горизонт прогноза: {token}")
    return token


def _resolve_forecast(
    paths: dict[str, Any],
    selected: str,
    horizon: str | None,
    warnings: list[str],
) -> Path | None:
    """Находит Parquet-прогноз для run_id с учётом запрошенного горизонта."""
    folder = resolve_writable(f"{paths['forecasts']}/{selected}")
    if not folder.is_dir():
        warnings.append("ML-прогноз не найден: выполните ml-predict")
        return None
    token = _horizon_token(horizon)
    requested = folder / f"forecast_{token}.parquet"
    if requested.is_file():
        return requested
    available = sorted(folder.glob("forecast_*w.parquet"))
    if not available:
        warnings.append("ML-прогноз не найден: выполните ml-predict")
        return None
    chosen = max(available, key=lambda path: path.stat().st_mtime_ns)
    warnings.append(
        f"Прогноз {token} не найден; для экспорта взят {chosen.name}"
    )
    return chosen


def _read_forecast(
    paths: dict[str, Any],
    selected: str,
    horizon: str | None,
    warnings: list[str],
) -> tuple[pd.DataFrame, Path | None]:
    """Читает найденный Parquet-прогноз."""
    chosen = _resolve_forecast(paths, selected, horizon, warnings)
    if chosen is None:
        return pd.DataFrame(), None
    relative = f"{paths['forecasts']}/{selected}/{chosen.name}"
    try:
        return read_parquet(relative), chosen
    except ValueError as exc:
        warnings.append(f"Не удалось прочитать ML-прогноз: {exc}")
        return pd.DataFrame(), None


def _blank_fact_frame(
    fact_header: list[str],
    length: int,
    index: Any = None,
) -> pd.DataFrame:
    """Создаёт таблицу с точной шапкой факта и пустыми ячейками."""
    target_index = pd.RangeIndex(length) if index is None else index
    data = {
        name: pd.Series([""] * length, index=target_index, dtype=object)
        for name in dict.fromkeys(fact_header)
    }
    return pd.DataFrame(data).loc[:, fact_header]


def _fact_frame_from_ml(frame: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """Переименовывает поля ML-прогноза в колонки исходной выгрузки."""
    result = _blank_fact_frame(settings["fact_header"], len(frame), frame.index)
    for target, source in settings["fact_map_ml"].items():
        if source in frame.columns:
            result.loc[:, target] = frame[source].to_numpy()
    return result


def _metric_header(metric: str, config: dict[str, Any]) -> str:
    """Возвращает название метрики в формате исходной выгрузки."""
    aliases = config.get("column_aliases", {})
    if metric in aliases:
        return aliases[metric][0]
    for target, variants in aliases.items():
        if metric in variants:
            return variants[0]
    return metric


def _fact_frame_from_classic(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    metric: str,
    date_field: str,
) -> pd.DataFrame:
    """Переименовывает строки классического плана в колонки исходной выгрузки."""
    header = _metric_header(metric, config)
    records: list[dict[str, Any]] = []
    for row in rows:
        record: dict[str, Any] = {
            name: "" for name in dict.fromkeys(config["export"]["fact_header"])
        }
        for name, value in row.items():
            if name in record and name != date_field:
                record[name] = value
        record[date_field] = row.get(date_field, "")
        record[header] = row.get("value", 0)
        records.append(record)
    return pd.DataFrame(records, columns=config["export"]["fact_header"])


def _flatten_plan(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Разворачивает интервалы трёхнедельного плана в плоские строки."""
    rows: list[dict[str, Any]] = []
    for bucket in payload.get("buckets", []):
        for row in bucket.get("rows", []):
            item = dict(row)
            item["start"] = bucket.get("start", "")
            item["end"] = bucket.get("end", "")
            item["bucket"] = bucket.get("bucket", "")
            rows.append(item)
    return rows


def _fold_metrics_frame(metadata: dict[str, Any]) -> pd.DataFrame:
    """Форматирует метрики фолдов и параметры модели для Excel."""
    rows: list[dict[str, Any]] = []
    for item in metadata.get("fold_metrics", []):
        row = {key: value for key, value in item.items() if key != "params"}
        for key, value in dict(item.get("params", {})).items():
            row[f"param:{key}"] = value
        rows.append(row)
    return _rows_frame(rows)


def _folds_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """Собирает внешние и внутренние фолды в одну таблицу."""
    rows: list[dict[str, Any]] = []
    for fold in payload.get("folds", []):
        rows.append({"тип": "rolling-origin", **fold})
    for inner in payload.get("inner", []):
        for candidate in inner.get("candidates", []):
            rows.append({
                "тип": "inner",
                "fold": inner.get("fold"),
                "candidate": candidate.get("candidate"),
                "params": candidate.get("params"),
                "inner_wape": candidate.get("inner_wape"),
            })
    return _rows_frame(rows)


def _evaluation_frames(report: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает таблицы метрик и агрегатов по фолдам."""
    if not report:
        missing = _rows_frame([{"статус": "ml-evaluate не выполнялся"}])
        return missing, missing
    splits: list[dict[str, Any]] = []
    for item in report.get("splits", []):
        metrics = item.get("metrics", {})
        baseline = item.get("baseline", {})
        splits.append({
            "fold": item.get("fold"),
            "wape": metrics.get("wape"),
            "mase": metrics.get("mase"),
            "mae": metrics.get("mae"),
            "rmse": metrics.get("rmse"),
            "coverage": item.get("coverage"),
            "baseline_wape": baseline.get("wape"),
            "delta_wape_ci": item.get("delta_wape_ci"),
        })
    return _rows_frame(list(report.get("rows", []))), _rows_frame(splits)


def _audit_frame(report: dict[str, Any]) -> pd.DataFrame:
    """Форматирует отчёт аудита утечек для отдельного листа."""
    if not report:
        return _rows_frame([{"статус": "ml-audit не выполнялся"}])
    rows = [
        {"проверка": name, "статус": value.get("status"), "детали": value}
        for name, value in report.get("checks", {}).items()
    ]
    return _rows_frame(rows)


def _registry_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """Форматирует реестр признаков для Excel."""
    features = payload.get("features", [])
    return _rows_frame(list(features)) if features else _rows_frame([{"статус": "реестр пуст"}])


def _importance_frame(text: str | None) -> pd.DataFrame:
    """Читает CSV важности признаков, сохраняя табличный вид."""
    if not text:
        return _rows_frame([{"статус": "важность признаков не сохранена"}])
    try:
        return pd.read_csv(io.StringIO(text))
    except pd.errors.ParserError:
        return _rows_frame([{"статус": "важность признаков повреждена"}])


def _config_frame(text: str | None) -> pd.DataFrame:
    """Представляет снимок конфигурации как построчное описание."""
    if not text:
        return _rows_frame([{"статус": "снимок конфигурации не сохранён"}])
    return pd.DataFrame({"строка": text.splitlines()})


def _weekly_frame(paths: dict[str, Any], selected: str, forecast: Path | None) -> pd.DataFrame:
    """Читает недельную сводку прогноза, если она сохранена."""
    if forecast is None:
        return _rows_frame([{"статус": "прогноз не найден"}])
    relative = (
        f"{paths['forecasts']}/{selected}/{forecast.stem}_summary.csv"
    )
    text = _read_text(relative)
    if not text:
        return _rows_frame([{"статус": "недельная сводка не сохранена"}])
    try:
        return pd.read_csv(io.StringIO(text))
    except pd.errors.ParserError:
        return _rows_frame([{"статус": "недельная сводка повреждена"}])


def _limitations_frame(
    metadata: dict[str, Any],
    warnings: list[str],
) -> pd.DataFrame:
    """Собирает допущения, предупреждения и ограничения экспорта."""
    rows: list[dict[str, str]] = []
    for item in metadata.get("assumptions", []):
        rows.append({"тип": "допущение", "сообщение": str(item)})
    sampling = metadata.get("sampling", {})
    if sampling.get("illustrative"):
        rows.append({
            "тип": "выборка",
            "сообщение": f"Иллюстративная выборка: {sampling}",
        })
    for item in metadata.get("warnings", []):
        rows.append({"тип": "предупреждение модели", "сообщение": str(item)})
    for item in warnings:
        rows.append({"тип": "предупреждение экспорта", "сообщение": str(item)})
    rows.append({
        "тип": "экспорт",
        "сообщение": "Отсутствующие в прогнозе колонки факта оставлены пустыми",
    })
    rows.append({
        "тип": "ограничение",
        "сообщение": "ML-прогноз является черновиком и требует проверки планировщика",
    })
    return _rows_frame(rows)


def _summary_frame(
    metadata: dict[str, Any],
    selected: str,
    relative: str,
    forecast: Path | None,
    warnings: list[str],
) -> pd.DataFrame:
    """Формирует сводную таблицу экспорта."""
    pairs = [
        ("run_id", selected),
        ("создана", metadata.get("created_at", "")),
        ("метрика", metadata.get("metric", "")),
        ("seed", metadata.get("seed", "")),
        ("дата среза", metadata.get("as_of", "")),
        ("источник данных", metadata.get("data_input", "")),
        ("модель", metadata.get("candidate", "")),
        ("версия библиотеки", metadata.get("library_version", "")),
        ("excel", relative),
        ("прогноз", forecast.name if forecast else "не найден"),
        ("предупреждений", len(warnings)),
    ]
    return pd.DataFrame(pairs, columns=["поле", "значение"])


def _cap(frame: pd.DataFrame, limit: int, name: str, warnings: list[str]) -> pd.DataFrame:
    """Ограничивает число строк детализационного листа."""
    if len(frame) <= limit:
        return frame
    warnings.append(f"Лист {name}: показаны первые {limit} из {len(frame)} строк")
    return frame.head(limit)


def _read_model_artifacts(
    paths: dict[str, Any],
    selected: str,
    warnings: list[str],
) -> dict[str, Any]:
    """Читает дополнительные артефакты обученного run."""
    run_dir = f"{paths['models']}/{selected}"
    try:
        predictions = read_parquet(f"{run_dir}/fold_predictions.parquet")
    except ValueError as exc:
        predictions = pd.DataFrame()
        warnings.append(f"Fold-прогнозы не прочитаны: {exc}")
    return {
        "evaluation": _optional_json(f"{paths['evaluations']}/{selected}.json", warnings, "ML-оценка"),
        "audit": _optional_json(f"{paths['audits']}/{selected}_leakage.json", warnings, "ML-аудит"),
        "folds": _optional_json(f"{run_dir}/folds.json", warnings, "Описание фолдов"),
        "registry": _optional_json(f"{run_dir}/feature_registry.json", warnings, "Реестр признаков"),
        "importance": _read_text(f"{run_dir}/feature_importance.csv"),
        "config": _read_text(f"{run_dir}/config_snapshot.yaml"),
        "predictions": predictions,
    }


def _build_sheets(
    horizons: dict[str, Any],
    model_config: dict[str, Any],
    selected: str,
    metadata: dict[str, Any],
    relative: str,
    horizon: str | None,
    limit: int,
    warnings: list[str],
) -> dict[str, pd.DataFrame]:
    """Формирует все листы итоговой Excel-книги."""
    paths = model_config["paths"]
    artifacts = _read_model_artifacts(paths, selected, warnings)
    forecast, forecast_path = _read_forecast(
        paths, selected, horizon or horizons["export"]["forecast_horizon"], warnings
    )
    classic = _optional_json(horizons["paths"]["forecast"], warnings, "План 6w")
    plan = _optional_json(horizons["paths"]["plan"], warnings, "План 3w")
    metric = str(
        classic.get("metric") or resolve_metric(horizons["defaults"]["metric"], horizons)
    )
    evaluation_rows, split_rows = _evaluation_frames(artifacts["evaluation"])
    frames: dict[str, pd.DataFrame] = {
        "Сводка": _summary_frame(metadata, selected, relative, forecast_path, warnings),
        "Прогноз fact": _fact_frame_from_ml(forecast, horizons["export"]),
        "Прогноз ML": _rows_frame(forecast.to_dict("records")),
        "Прогноз неделя": _weekly_frame(paths, selected, forecast_path),
        "План 6w fact": _fact_frame_from_classic(
            list(classic.get("rows", [])), horizons, metric, "week_start"
        ),
        "План 3w fact": _fact_frame_from_classic(
            _flatten_plan(plan), horizons, metric, "start"
        ),
        "План 6w": _rows_frame(list(classic.get("rows", []))),
        "План 3w": _rows_frame(_flatten_plan(plan)),
        "Метрики фолдов": _fold_metrics_frame(metadata),
        "Оценка": evaluation_rows,
        "Fold агрегат": split_rows,
        "Fold детализация": _rows_frame(artifacts["predictions"].to_dict("records")),
        "Важность признаков": _importance_frame(artifacts["importance"]),
        "Реестр признаков": _registry_frame(artifacts["registry"]),
        "Фолды": _folds_frame(artifacts["folds"]),
        "Аудит": _audit_frame(artifacts["audit"]),
        "Конфиг": _config_frame(artifacts["config"]),
        "Ограничения": _limitations_frame(metadata, warnings),
    }
    detailed = {"Fold детализация", "Прогноз ML", "План 6w", "План 3w"}
    return {
        name: _cap(frame, limit, name, warnings) if name in detailed else frame
        for name, frame in frames.items()
    }


def export_run(
    run_id: str | None = None,
    config_path: str = "configs/model.yaml",
    output: str | None = None,
    horizon: str | None = None,
    max_rows: int | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Экспортирует артефакты ML-обучения и прогноз в Excel.

    Args:
        run_id: идентификатор модели; пустое значение берёт последнюю модель.
        config_path: путь к ML-конфигурации.
        output: относительный путь XLSX внутри каталога данных.
        horizon: горизонт Parquet-прогноза, например 6w.
        max_rows: ограничение строк на детализационных листах.
        progress: необязательный получатель процента выполнения.

    Returns:
        Сводка для CLI и GUI с путём файла и предупреждениями.

    Raises:
        ValueError: модель, артефакты или параметры экспорта некорректны.
    """
    report_progress(progress, 0, "ML-экспорт: подготовка")
    horizons = load_config()
    model_config = load_yaml_config(config_path, required=("paths",))
    settings = horizons["export"]
    paths = model_config["paths"]
    selected = _resolve_run_id(run_id, paths)
    relative = _resolve_output(output, selected, settings)
    limit = int(max_rows if max_rows is not None else settings["max_rows_per_sheet"])
    if limit <= 0:
        raise ValueError("max_rows должен быть положительным числом")
    metadata = read_json(f"{paths['models']}/{selected}/metadata.json")
    if not isinstance(metadata, dict):
        raise ValueError("Метаданные модели имеют неожиданную структуру")
    warnings: list[str] = []
    from ml.recovery import PROTOCOL
    if metadata.get("validation_protocol") == PROTOCOL:
        from ml.predict import _load_run_config
        model_config = _load_run_config(paths, selected, metadata)
        paths = model_config["paths"]
        token = _horizon_token(horizon or "6w")
        forecast_relative = f"{paths['forecasts']}/{selected}/forecast_{token}.parquet"
        if not resolve_writable(forecast_relative).is_file():
            raise ValueError(f"Recovery: отсутствует точный прогноз {token} для {selected}; другой горизонт не подставляется")
        forecast_meta = read_json(f"{paths['forecasts']}/{selected}/forecast_{token}_metadata.json")
        if forecast_meta.get("run_id") != selected or forecast_meta.get("config_hash") != metadata.get("config_hash"):
            raise ValueError("Recovery: метаданные прогноза не соответствуют модели")
        warnings.append("Recovery: экспорт исследовательского прогноза, статус HOLD")
    report_progress(progress, 10, "ML-экспорт: сбор листов Excel")
    sheets = _build_sheets(
        horizons, model_config, selected, metadata, relative, horizon, limit, warnings
    )
    report_progress(progress, 78, "ML-экспорт: запись Excel")
    target = write_excel_book(relative, sheets)
    report_progress(progress, 97, "ML-экспорт: подготовка сводки")
    rows = [{
        "run_id": selected,
        "файл": str(target),
        "листов": len(sheets),
        "предупреждений": len(warnings),
    }]
    report_progress(progress, 100, "ML-экспорт: готово")
    return {
        "title": "ML-экспорт",
        "rows": rows,
        "warnings": warnings,
        "notes": [f"Листы: {', '.join(sheets)}"],
        "run_id": selected,
        "output": relative,
    }
