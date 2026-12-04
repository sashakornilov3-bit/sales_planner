from __future__ import annotations

"""Point-in-time признаки для ML-контура с явной схемой прогрева."""

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

import ml.features as ml_features
import storage
from ml.progress import ProgressCallback, report_progress

EXPECTED_LAGS = [7, 14, 21, 28, 35, 42]
EXPECTED_WINDOWS = [7, 14, 28, 56]
EXPECTED_HIERARCHY = ["Группа", "Категория", "Торговая марка"]
FORBIDDEN_COLUMN = "Сумма с НДС"
ALLOWED_SUFFIXES = {".xlsx", ".parquet"}


def _load_configs(config_path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Читает конфигурации и проверяет обязательные параметры признаков."""
    model = storage.load_yaml_config(
        config_path,
        required=("data", "paths", "target", "features", "metric_columns"),
    )
    horizons = storage.load_config()
    features = model["features"]
    failures: list[str] = []
    if list(features.get("lags", [])) != EXPECTED_LAGS:
        failures.append(f"lags={features.get('lags')} вместо {EXPECTED_LAGS}")
    if list(features.get("rolling_windows", [])) != EXPECTED_WINDOWS:
        failures.append(
            f"rolling_windows={features.get('rolling_windows')} вместо {EXPECTED_WINDOWS}"
        )
    if features.get("calendar") is not True:
        failures.append("calendar должен быть включён")
    if str(features.get("holidays_country", "")).upper() != "RU":
        failures.append("holidays_country должен быть RU")
    if list(features.get("hierarchy_levels", [])) != EXPECTED_HIERARCHY:
        failures.append(
            f"hierarchy_levels={features.get('hierarchy_levels')} вместо {EXPECTED_HIERARCHY}"
        )
    promo = features.get("promo", {})
    if promo.get("enabled") is not True:
        failures.append("promo.enabled должен быть true")
    if int(promo.get("future_fill", -1)) != 0:
        failures.append("promo.future_fill должен быть 0")
    if features.get("no_global_aggregates") is not True:
        failures.append("no_global_aggregates должен быть true")
    if FORBIDDEN_COLUMN not in list(features.get("forbidden", [])):
        failures.append(f"features.forbidden должен содержать {FORBIDDEN_COLUMN}")
    if "features_schema" not in model["paths"]:
        failures.append("paths.features_schema отсутствует")
    if failures:
        raise ValueError("; ".join(failures))
    return model, horizons


def _source_path(path: str | Path) -> Path:
    """Проверяет локальный XLSX/Parquet-источник признаков."""
    source = storage.resolve_input(str(path))
    if not source.is_file():
        raise ValueError(f"Входной файл не найден: {path}")
    if source.stat().st_size == 0:
        raise ValueError(f"Входной файл пуст: {path}")
    if source.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(
            "Поддерживаются только локальные XLSX/Parquet-выгрузки; "
            f"получено: {source.suffix or 'без расширения'}"
        )
    return source


def _assert_feature_contract(
    training: pd.DataFrame,
    registry: list[dict[str, Any]],
    columns: list[str],
) -> None:
    """Запрещает НДС, глобальные агрегаты и признаки без временного сдвига."""
    for name in training.columns:
        if FORBIDDEN_COLUMN in str(name):
            raise ValueError(f"Запрещённая колонка в признаках: {name}")
    for name in columns:
        if FORBIDDEN_COLUMN in str(name):
            raise ValueError(f"Запрещённый признак: {name}")
        text = str(name).lower()
        if "global" in text or "всего" in text or "итого" in text:
            raise ValueError(f"Глобальный агрегат запрещён: {name}")
    for item in registry:
        if item.get("feature") not in columns:
            continue
        if item.get("scope") == "global":
            raise ValueError(f"Глобальный агрегат запрещён: {item['feature']}")
        if FORBIDDEN_COLUMN in str(item.get("source", "")):
            raise ValueError(f"Источник признака использует {FORBIDDEN_COLUMN}")
    for item in registry:
        feature = str(item.get("feature", ""))
        if not feature.startswith("hier_mean_28_"):
            continue
        level = feature.removeprefix("hier_mean_28_")
        if level not in EXPECTED_HIERARCHY:
            raise ValueError(f"Недопустимый уровень иерархии: {level}")
    for item in registry:
        feature = str(item.get("feature", ""))
        if feature not in columns:
            continue
        lag = int(item.get("max_source_lag_days", 0) or 0)
        window = int(item.get("window_days", 0) or 0)
        available = str(item.get("available_at", ""))
        if available in {"before_prediction", "observed_after_shipment"} and lag < 1:
            raise ValueError(f"Признак без сдвига от целевого дня: {feature}")
        if window > 0 and lag < 1:
            raise ValueError(f"Rolling-признак без сдвига: {feature}")


def _schema(
    training: pd.DataFrame,
    registry: list[dict[str, Any]],
    columns: list[str],
    *,
    source: Path,
    as_of: pd.Timestamp,
    metric: str,
) -> dict[str, Any]:
    """Формирует схему признаков с dtypes и окном прогрева."""
    by_name = {str(item["feature"]): item for item in registry}
    entries: list[dict[str, Any]] = []
    for name in columns:
        item = by_name.get(name, {})
        lag = int(item.get("max_source_lag_days", 0) or 0)
        window = int(item.get("window_days", 0) or 0)
        entries.append(
            {
                "name": name,
                "dtype": str(training[name].dtype),
                "warmup_days": max(lag, window, 0),
                "source": str(item.get("source", "")),
                "scope": str(item.get("scope", "temporal")),
                "available_at": str(item.get("available_at", "before_prediction")),
            }
        )
    names = [entry["name"] for entry in entries]
    return {
        "as_of": as_of.strftime("%Y-%m-%d"),
        "metric": metric,
        "source": str(source),
        "names": names,
        "dtypes": {entry["name"]: entry["dtype"] for entry in entries},
        "warmup_days": max((entry["warmup_days"] for entry in entries), default=0),
        "hierarchy_levels": list(EXPECTED_HIERARCHY),
        "forbidden": [FORBIDDEN_COLUMN],
        "features": entries,
    }


def run_features(
    path: str | Path,
    as_of: str | date,
    *,
    metric: str | None = None,
    config_path: str = "configs/model.yaml",
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Строит признаки строго из данных до даты среза и сохраняет Parquet.

    Args:
        path: локальный XLSX- или Parquet-файл очищенного факта.
        as_of: дата среза в формате YYYY-MM-DD или объект даты.
        metric: необязательная метрика; по умолчанию берётся из конфигурации.
        config_path: путь к конфигурации ML.
        progress: необязательный получатель процента выполнения.

    Returns:
        Словарь со сводкой, предупреждениями и путями к Parquet и схеме.

    Raises:
        ValueError: неверный источник, конфигурация, дата или контракт признаков.
        OSError: локальный файл недоступен для чтения или записи.
    """
    if as_of is None or str(as_of).strip() == "":
        raise ValueError("Дата среза as_of обязательна")
    report_progress(progress, 0, "ML-признаки: подготовка")
    model, horizons = _load_configs(config_path)
    report_progress(progress, 8, "ML-признаки: чтение факта")
    chosen_metric = metric or str(model["data"].get("metric", "units"))
    cutoff = ml_features.parse_as_of(as_of)
    source = _source_path(path)
    frame = ml_features.read_ml_fact(str(source), horizons, model, chosen_metric)
    report_progress(progress, 20, "ML-признаки: подготовка point-in-time признаков")
    training, registry, columns, categorical = ml_features.prepare_training_data(
        frame, horizons, model, chosen_metric, cutoff
    )
    report_progress(progress, 74, "ML-признаки: проверка контракта")
    if not columns:
        raise ValueError("Не удалось построить признаки: список признаков пуст")
    _assert_feature_contract(training, registry, columns)
    schema = _schema(
        training,
        registry,
        columns,
        source=source,
        as_of=cutoff,
        metric=chosen_metric,
    )

    features_dir = str(model["paths"]["features"])
    output_relative = f"{features_dir}/features.parquet"
    schema_relative = str(model["paths"]["features_schema"])
    report_progress(progress, 84, "ML-признаки: запись Parquet")
    storage.write_parquet_atomic(output_relative, training)
    report_progress(progress, 91, "ML-признаки: запись схемы")
    storage.write_json_atomic(schema_relative, schema)

    posthoc = [
        item["feature"]
        for item in registry
        if item.get("scope") == "post_hoc" and item["feature"] in columns
    ]
    warnings = []
    if posthoc:
        warnings.append("Post-hoc признаки требуют аудита: " + ", ".join(posthoc))

    metadata = {
        "as_of": cutoff.strftime("%Y-%m-%d"),
        "metric": chosen_metric,
        "rows": int(len(training)),
        "features": len(columns),
        "categorical": categorical,
        "post_hoc": posthoc,
        "sampling": {"fraction": 1.0, "illustrative": False},
        "warnings": warnings,
        "output": output_relative,
        "schema": schema_relative,
        "warmup_days": schema["warmup_days"],
    }
    storage.write_json_atomic(
        f"{features_dir}/feature_registry.json",
        {
            "as_of": metadata["as_of"],
            "metric": chosen_metric,
            "source": str(source),
            "features": registry,
            "feature_columns": columns,
            "categorical": categorical,
        },
    )
    storage.write_json_atomic(f"{features_dir}/metadata.json", metadata)
    report_progress(progress, 97, "ML-признаки: подготовка сводки")

    rows = [
        {
            "as_of": metadata["as_of"],
            "метрика": chosen_metric,
            "строк": metadata["rows"],
            "признаков": metadata["features"],
            "окно прогрева, дней": schema["warmup_days"],
            "файл": output_relative,
        }
    ]
    report_progress(progress, 100, "ML-признаки: готово")
    return {
        "title": "ML-признаки",
        "rows": rows,
        "warnings": warnings,
        "metadata": metadata,
        "schema": schema,
    }
