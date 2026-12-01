from __future__ import annotations

"""Загрузка конфигурации, чтение факта и атомарная запись результатов."""

import csv
import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

APP_FOLDER = "SalesPlanner"
CSV_ENCODINGS = ("utf-8-sig", "cp1251")
CSV_DELIMITERS = (",", ";", "\t", "|")


def is_frozen() -> bool:
    """Сообщает, запущено ли приложение как собранный PyInstaller-пакет."""
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Возвращает каталог неменяемых ресурсов: bundle в exe или корень исходников."""
    if is_frozen():
        bundle = getattr(sys, "_MEIPASS", None)
        if bundle:
            return Path(bundle).resolve()
    return Path(__file__).resolve().parent


def data_root() -> Path:
    """Возвращает каталог, куда разрешено писать данные приложения."""
    if is_frozen():
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        return (base / APP_FOLDER).resolve()
    return Path(__file__).resolve().parent


ROOT = resource_root()


def _inside(base: Path, relative: str) -> Path:
    """Проверяет, что относительный путь не выходит за пределы base."""
    candidate = (base / relative).resolve()
    # Ограничение пути — техническая мера: пользовательский ввод не должен
    # перезаписывать файлы за пределами разрешённого каталога данных.
    if candidate != base and base not in candidate.parents:
        raise ValueError(f"Путь вне разрешённого каталога: {relative}")
    return candidate


def resolve_resource(relative: str) -> Path:
    """Возвращает путь к файлу, поставляемому вместе с приложением."""
    return _inside(resource_root(), relative)


def resolve_writable(relative: str) -> Path:
    """Возвращает путь для записи внутри каталога данных пользователя."""
    return _inside(data_root(), relative)


def resolve_input(path: str) -> Path:
    """Разрешает абсолютный путь только для чтения, иначе ищет в данных."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return resolve_writable(path)


def project_path(relative: str) -> Path:
    """Обратная совместимость: путь для записи в каталог данных."""
    return resolve_writable(relative)


def load_config(relative: str = "configs/horizons.yaml") -> dict[str, Any]:
    """Читает JSON-совместимый YAML конфигурации горизонтов.

    Args:
        relative: путь к конфигу относительно каталога ресурсов.

    Returns:
        Словарь конфигурации.

    Raises:
        ValueError: файл отсутствует, повреждён или нет обязательных секций.
    """
    path = resolve_resource(relative)
    if not path.is_file():
        raise ValueError(f"Конфигурация не найдена: {relative}")
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Повреждённая конфигурация {relative}: {exc}") from exc
    required = (
        "horizons",
        "weeks",
        "validation",
        "columns",
        "paths",
        "version",
        "defaults",
        "gui",
    )
    absent = [key for key in required if key not in config]
    if absent:
        raise ValueError(f"В конфигурации отсутствуют секции: {', '.join(absent)}")
    return config


def load_yaml_config(
    relative: str,
    required: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Читает обычный YAML-конфиг и проверяет обязательные секции.

    Args:
        relative: путь к конфигу относительно каталога ресурсов.
        required: обязательные ключи верхнего уровня.

    Returns:
        Словарь конфигурации.

    Raises:
        ValueError: файл отсутствует, повреждён или нет обязательных секций.
    """
    path = resolve_resource(relative)
    if not path.is_file():
        raise ValueError(f"Конфигурация не найдена: {relative}")
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("Для configs/model.yaml требуется PyYAML") from exc
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Повреждённая конфигурация {relative}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Конфигурация {relative} должна быть объектом")
    absent = [key for key in required if key not in payload]
    if absent:
        raise ValueError(f"В конфигурации отсутствуют секции: {', '.join(absent)}")
    return payload


def resolve_metric(metric: str, config: dict[str, Any]) -> str:
    """Преобразует краткое имя метрики в каноническое название колонки."""
    aliases = config.get("metric_aliases", {})
    if metric in aliases:
        return aliases[metric][0]
    known = set(config["columns"].values())
    if metric in known:
        return metric
    raise ValueError(f"Неизвестная метрика: {metric}")


def required_columns(config: dict[str, Any]) -> list[str]:
    """Возвращает канонические колонки, обязательные для чтения факта."""
    optional = set(config.get("optional_columns", []))
    return [name for name in config["columns"].values() if name not in optional]


def missing_columns(frame: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Возвращает список обязательных колонок, отсутствующих во фрейме."""
    return [name for name in required_columns(config) if name not in frame.columns]


def _normalize_header(name: object) -> str:
    """Убирает BOM, неразрывные пробелы и лишние пробелы в заголовке."""
    text = str(name).replace("\ufeff", "").replace("\u200b", "").replace("\xa0", " ")
    return " ".join(text.split())


def normalize_columns(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Приводит названия колонок к каноническим по алиасам конфигурации."""
    renamed = frame.rename(columns=_normalize_header)
    for variants in config.get("metric_aliases", {}).values():
        target = variants[0]
        for variant in variants[1:]:
            if variant in renamed.columns and target not in renamed.columns:
                renamed = renamed.rename(columns={variant: target})
    for target, variants in config.get("column_aliases", {}).items():
        for variant in variants:
            if variant in renamed.columns and target not in renamed.columns:
                renamed = renamed.rename(columns={variant: target})
    return renamed


def numeric_series(values: pd.Series) -> pd.Series:
    """Разбирает числовую серию с пробелами тысяч, запятой и знаком процента."""
    text = values.astype(str).str.strip()
    text = text.str.replace("\xa0", "", regex=False)
    text = text.str.replace("\u202f", "", regex=False)
    text = text.str.replace(" ", "", regex=False)
    text = text.str.replace("%", "", regex=False)
    text = text.str.replace("\u2212", "-", regex=False)
    text = text.str.replace(",", ".", regex=False).replace({"": "0", "-": "0"})
    return pd.to_numeric(text, errors="coerce")


def datetime_series(values: pd.Series) -> pd.Series:
    """Разбирает ISO-даты и даты «день-месяц-год» без неоднозначности."""
    text = values.astype(str).str.strip()
    iso = text.str.match(r"^\d{4}-\d{2}-\d{2}")
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    if iso.any():
        result.loc[iso] = pd.to_datetime(text.loc[iso], errors="coerce")
    other = ~iso
    if other.any():
        result.loc[other] = pd.to_datetime(
            text.loc[other], errors="coerce", dayfirst=True
        )
    return result


def _decode_csv_sample(raw: bytes) -> tuple[str, str]:
    """Определяет кодировку заголовка CSV: UTF-8 с BOM или Windows-1251."""
    for encoding in CSV_ENCODINGS:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise ValueError(
        "не удалось определить кодировку CSV; используйте UTF-8 или Windows-1251"
    )


def _detect_delimiter(sample: str) -> str:
    """Выбирает разделитель, который даёт больше всего полей в заголовке."""
    best = ","
    best_fields = 0
    for delimiter in CSV_DELIMITERS:
        try:
            row = next(csv.reader(io.StringIO(sample), delimiter=delimiter), [])
        except csv.Error:
            continue
        if len(row) > best_fields:
            best = delimiter
            best_fields = len(row)
    return best


def _read_delimited(path: Path) -> pd.DataFrame:
    """Читает CSV с автоопределением кодировки и разделителя по первой строке."""
    try:
        with path.open("rb") as handle:
            raw = handle.readline(8192)
        sample, encoding = _decode_csv_sample(raw)
        delimiter = _detect_delimiter(sample)
        return pd.read_csv(
            path,
            sep=delimiter,
            dtype=str,
            keep_default_na=False,
            encoding=encoding,
        )
    except UnicodeDecodeError as exc:
        raise ValueError(
            "не удалось определить кодировку CSV; используйте UTF-8 или Windows-1251"
        ) from exc


def _select_sheet(book: pd.ExcelFile, sheet: str | int | None) -> str:
    """Выбирает лист XLSX по имени, 1-based номеру или первому листу."""
    names = list(book.sheet_names)
    if not names:
        raise ValueError("в книге XLSX нет листов")
    if sheet is None or str(sheet).strip() == "":
        return names[0]
    if isinstance(sheet, int) and not isinstance(sheet, bool):
        index = sheet - 1
        if 0 <= index < len(names):
            return names[index]
        raise ValueError(f"Лист не найден: {sheet}. Доступные листы: {', '.join(names)}")
    text = str(sheet).strip()
    if text in names:
        return text
    if text.isdigit():
        index = int(text) - 1
        if 0 <= index < len(names):
            return names[index]
    raise ValueError(f"Лист не найден: {sheet}. Доступные листы: {', '.join(names)}")


def _read_parquet(path: Path) -> pd.DataFrame:
    """Читает Parquet через локальный pyarrow; сеть не используется."""
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise ValueError("Для чтения Parquet требуется pyarrow") from exc
    return pd.read_parquet(path, engine="pyarrow")


def _read_excel(path: Path, sheet: str | int | None) -> pd.DataFrame:
    """Читает выбранный лист XLSX без преобразования значений."""
    with pd.ExcelFile(path, engine="openpyxl") as book:
        selected = _select_sheet(book, sheet)
    return pd.read_excel(
        path,
        sheet_name=selected,
        dtype=str,
        keep_default_na=False,
        engine="openpyxl",
    )


def read_fact(
    path_value: str,
    config: dict[str, Any],
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Читает факт отгрузок из CSV, XLSX или Parquet.

    Args:
        path_value: абсолютный путь пользователя или путь внутри каталога данных.
        config: конфигурация с описанием колонок.
        sheet: имя или 1-based номер листа XLSX; None — первый лист.

    Returns:
        DataFrame с нормализованными названиями колонок.

    Raises:
        ValueError: файл не найден, пуст, повреждён или нет обязательных колонок.
    """
    path = resolve_input(path_value)
    if not path.is_file():
        raise ValueError(f"Входной файл не найден: {path_value}")
    if path.stat().st_size == 0:
        raise ValueError(f"Входной файл пуст: {path_value}")
    suffix = path.suffix.lower()
    try:
        if suffix in {".csv", ".txt"}:
            if sheet is not None and str(sheet).strip() != "":
                raise ValueError("Параметр sheet применим только к XLSX")
            frame = _read_delimited(path)
        elif suffix in {".xlsx", ".xlsm"}:
            frame = _read_excel(path, sheet)
        elif suffix == ".parquet":
            if sheet is not None and str(sheet).strip() != "":
                raise ValueError("Параметр sheet применим только к XLSX")
            frame = _read_parquet(path)
        else:
            raise ValueError(f"Неподдерживаемый формат файла: {path.suffix}")
    except (
        OSError,
        ValueError,
        zipfile.BadZipFile,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as exc:
        raise ValueError(f"Не удалось прочитать {path_value}: {exc}") from exc
    frame = normalize_columns(frame, config)
    absent = missing_columns(frame, config)
    if absent:
        hint = ""
        if len(frame.columns) == 1:
            hint = (
                " (похоже, файл не разделён: проверьте разделитель CSV, "
                "строку заголовков или лист XLSX)"
            )
        raise ValueError(f"Отсутствуют обязательные колонки: {', '.join(absent)}{hint}")
    return frame


def read_json(relative: str) -> Any:
    """Читает JSON из каталога данных приложения.

    Raises:
        ValueError: файл отсутствует или содержит повреждённый JSON.
    """
    path = resolve_writable(relative)
    if not path.is_file():
        raise ValueError(f"Файл данных не найден: {relative}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Повреждённый JSON {relative}: {exc}") from exc


def write_text_atomic(relative: str, text: str) -> Path:
    """Пишет текст через временный файл и атомарную замену."""
    target = resolve_writable(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            dir=target.parent, prefix=".tmp_", suffix=target.suffix
        )
        os.close(descriptor)
        Path(temporary).write_text(text, encoding="utf-8")
        os.replace(temporary, target)
    except OSError as exc:
        if temporary is not None and Path(temporary).exists():
            Path(temporary).unlink()
        raise ValueError(f"Не удалось записать {relative}: {exc}") from exc
    return target


def read_parquet(relative: str) -> pd.DataFrame:
    """Читает Parquet из каталога данных приложения."""
    path = resolve_writable(relative)
    if not path.is_file():
        raise ValueError(f"Файл данных не найден: {relative}")
    try:
        return _read_parquet(path)
    except (OSError, ValueError, ImportError) as exc:
        raise ValueError(f"Не удалось прочитать {relative}: {exc}") from exc


def write_parquet_atomic(relative: str, frame: pd.DataFrame) -> Path:
    """Пишет Parquet через временный файл и атомарную замену."""
    target = resolve_writable(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            dir=target.parent, prefix=".tmp_", suffix=".parquet"
        )
        os.close(descriptor)
        frame.to_parquet(temporary, index=False, engine="pyarrow")
        os.replace(temporary, target)
    except (OSError, ValueError, ImportError) as exc:
        if temporary is not None and Path(temporary).exists():
            Path(temporary).unlink()
        raise ValueError(f"Не удалось записать {relative}: {exc}") from exc
    return target


def write_json_atomic(relative: str, payload: Any) -> Path:
    """Пишет JSON через временный файл и атомарную замену.

    Причина такой реализации: прерванная запись не должна оставлять
    частично повреждённый файл данных.
    """
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    target = resolve_writable(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".tmp_", suffix=".json")
        os.close(descriptor)
        Path(temporary).write_text(text, encoding="utf-8")
        os.replace(temporary, target)
    except OSError as exc:
        if temporary is not None and Path(temporary).exists():
            Path(temporary).unlink()
        raise ValueError(f"Не удалось записать {relative}: {exc}") from exc
    return target


def next_version_id(config: dict[str, Any]) -> str:
    """Возвращает следующий локальный номер версии плана (v1, v2, ...)."""
    versions = resolve_writable(config["paths"]["versions"])
    versions.mkdir(parents=True, exist_ok=True)
    return f"v{len(list(versions.glob('v*.json'))) + 1}"


def save_version(payload: dict[str, Any], config: dict[str, Any]) -> Path:
    """Сохраняет версию плана в data/versions/<version_id>.json."""
    required = ("version_id", "created_at", "horizon", "level", "status")
    absent = [key for key in required if key not in payload]
    if absent:
        raise ValueError(f"В версии плана отсутствуют поля: {', '.join(absent)}")
    status = str(payload["status"])
    if status not in config["version"]["statuses"]:
        raise ValueError(f"Недопустимый статус версии: {status}")
    relative = f"{config['paths']['versions']}/{payload['version_id']}.json"
    return write_json_atomic(relative, payload)


def load_version(version_id: str, config: dict[str, Any]) -> dict[str, Any]:
    """Загружает версию плана по её локальному идентификатору."""
    relative = f"{config['paths']['versions']}/{version_id}.json"
    payload = read_json(relative)
    if payload.get("version_id") != version_id:
        raise ValueError(f"Несовпадение version_id в {relative}")
    return payload


def write_excel(relative: str, frame: pd.DataFrame) -> Path:
    """Записывает таблицу в XLSX через openpyxl."""
    target = resolve_writable(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_excel(target, index=False, engine="openpyxl")
    except OSError as exc:
        raise ValueError(f"Не удалось записать XLSX {relative}: {exc}") from exc
    return target


def write_excel_book(relative: str, sheets: dict[str, pd.DataFrame]) -> Path:
    """Записывает несколько листов в XLSX через атомарную замену."""
    if not sheets:
        raise ValueError("Нечего записывать: список листов пуст")
    forbidden = set('[]:*?/\\')
    for name in sheets:
        if not name or len(name) > 31 or forbidden.intersection(name):
            raise ValueError(f"Недопустимое имя листа XLSX: {name!r}")
    target = resolve_writable(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            dir=target.parent, prefix=".tmp_", suffix=".xlsx"
        )
        os.close(descriptor)
        with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=name, index=False)
        os.replace(temporary, target)
    except (OSError, ValueError, ImportError) as exc:
        if temporary is not None and Path(temporary).exists():
            Path(temporary).unlink()
        raise ValueError(f"Не удалось записать XLSX {relative}: {exc}") from exc
    return target
