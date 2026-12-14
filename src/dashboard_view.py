from __future__ import annotations

"""Единые представления статусов, метрик и сводок для дашбордов."""

from typing import Any

STATUS_LABELS = {
    "PASS": "Пройдено (PASS)",
    "FAIL": "Не пройдено (FAIL)",
    "PENDING": "Ожидает (PENDING)",
    "COMPLETED": "Завершён (completed)",
    "TRAINED": "Обучен (trained)",
    "DRAFT": "Черновик (draft)",
    "OK": "Успешно (ok)",
    "SUCCESS": "Успешно (success)",
    "BLOCKED": "Заблокировано (BLOCKED)",
}

STATUS_TONES = {
    "PASS": "pass",
    "OK": "pass",
    "COMPLETED": "pass",
    "SUCCESS": "pass",
    "FAIL": "fail",
    "FAILED": "fail",
    "ERROR": "fail",
    "BLOCKED": "fail",
    "PENDING": "pending",
    "DRAFT": "pending",
    "TRAINED": "pending",
    "RUNNING": "pending",
    "QUEUED": "pending",
    "EXCLUDED_PENDING_AUDIT": "pending",
}

METRIC_LABELS = {
    "units": "шт",
    "kg": "кг",
    "amount": "сумма без НДС",
}

METRIC_UNITS = {
    "units": "шт",
    "kg": "кг",
    "amount": "сумма без НДС",
}

PARAMETER_LABELS: dict[str, dict[str, str]] = {
    "metric": {
        "units": "Штуки",
        "kg": "Килограммы",
        "amount": "Сумма без НДС",
    },
    "horizon": {
        "1w": "1 неделя",
        "3w": "3 недели",
        "6w": "6 недель",
        "15w": "15 недель",
        "18m": "18 месяцев",
        "5y": "5 лет",
    },
    "level": {
        "sku": "Номенклатура",
        "client": "Клиент",
        "address": "Адрес доставки",
    },
    "ml_level": {
        "sku": "Номенклатура",
        "client": "Клиент",
        "delivery_point": "Адрес доставки",
        "category": "Категория",
        "super_category": "Супер категория",
        "region": "Область",
        "channel": "Канал продаж",
        "format": "Формат ТТ",
        "brand": "Торговая марка",
        "group": "Группа",
    },
    "method": {"ratio": "Отношение к средней"},
    "period": {"weekly": "По неделям"},
    "disagg_method": {
        "proportional": "Пропорционально",
        "uniform": "Равномерно",
    },
    "reconciliation_method": {
        "top_down_proportional": "Сверху вниз, пропорционально",
    },
    "check": {
        "hierarchy": "Иерархия",
        "sums": "Суммы",
        "duplicates": "Дубли",
        "continuity": "Непрерывность",
        "nonnegative": "Неотрицательность",
    },
    "ml_check": {
        "point-in-time": "Данные на момент прогноза",
        "group-overlap": "Пересечение групп",
        "post-hoc": "Post-hoc признаки",
        "near-duplicate": "Почти-дубликаты",
        "target": "Целевая переменная",
    },
    "segment": {
        "client": "Клиент",
        "category": "Категория",
        "region": "Область",
        "super_category": "Супер категория",
        "channel": "Канал продаж",
        "format": "Формат ТТ",
        "zero_share": "Доля нулей",
    },
    "candidate": {
        "lightgbm": "LightGBM",
        "ets": "ETS",
        "naive": "Наивный прогноз",
    },
    "export_format": {"xlsx": "Excel (XLSX)"},
    "ml_promo_mode": {
        "legacy": "Одна модель (legacy)",
        "separate_models": "Раздельные promo/non-promo (D1)",
    },
    "ml_promo_profile": {
        "historical": "Исторический",
        "zero": "Нулевой (без промо)",
        "none": "Отключён",
    },
}

UNVERIFIED_LABEL = "Не проверено"


def _parameter_items(value: Any) -> list[str]:
    """Разбирает строку с запятыми или список на отдельные токены."""
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def parameter_label(kind: str, value: Any) -> str:
    """Возвращает русскую подпись параметра, сохраняя неизвестные значения."""
    key = str(value or "").strip()
    return PARAMETER_LABELS.get(kind, {}).get(key, key)


def parameter_display(kind: str, value: Any) -> str:
    """Возвращает русскую подпись с техническим токеном в скобках."""
    key = str(value or "").strip()
    label = PARAMETER_LABELS.get(kind, {}).get(key)
    if label and label != key:
        return f"{label} ({key})"
    return key


def canonical_parameter(kind: str, value: Any) -> str:
    """Преобразует русскую подпись или токен обратно в канонический токен."""
    text = str(value or "").strip()
    if not text:
        return text
    mapping = PARAMETER_LABELS.get(kind, {})
    if text in mapping:
        return text
    lowered = {key.lower(): key for key in mapping}
    if text.lower() in lowered:
        return lowered[text.lower()]
    for key, label in mapping.items():
        if text.lower() in (label.lower(), f"{label} ({key})".lower()):
            return key
    return text


def parameter_csv(kind: str, value: Any) -> str:
    """Переводит список токенов в русские подписи через запятую."""
    return ", ".join(parameter_label(kind, item) for item in _parameter_items(value))


def parameter_display_csv(kind: str, value: Any) -> str:
    """Переводит список токенов в подписи с техническими токенами."""
    return ", ".join(parameter_display(kind, item) for item in _parameter_items(value))


def canonical_csv(kind: str, value: Any) -> str:
    """Переводит русские подписи через запятую обратно в токены."""
    return ",".join(canonical_parameter(kind, item) for item in _parameter_items(value))


def _status_token(status: Any) -> str:
    """Нормализует статус для сравнения без изменения отображаемого текста."""
    if status is None:
        return ""
    text = str(status).strip()
    if text in ("", "[НЕ ПРОВЕРЕНО]"):
        return ""
    return text.upper()


def status_tone(status: Any) -> str:
    """Возвращает тон статуса: pass, fail, pending или unknown."""
    token = _status_token(status)
    return STATUS_TONES.get(token, "unknown")


def status_label(status: Any) -> str:
    """Возвращает русскую подпись статуса с техническим токеном."""
    token = _status_token(status)
    if not token:
        return UNVERIFIED_LABEL
    if token in STATUS_LABELS:
        return STATUS_LABELS[token]
    return str(status).strip()


def metric_label(metric: Any) -> str:
    """Возвращает пользовательскую подпись метрики."""
    key = str(metric or "").strip()
    return METRIC_LABELS.get(key, key or "значение")


def metric_unit(metric: Any) -> str:
    """Возвращает единицу измерения метрики."""
    key = str(metric or "").strip()
    return METRIC_UNITS.get(key, "")


def run_option_label(run: dict[str, Any]) -> str:
    """Формирует подпись запуска для выпадающего списка."""
    run_id = str(run.get("run_id") or "без run_id")
    started = str(run.get("started") or run.get("created_at") or "").strip()
    date = started[:10] if started else ""
    acceptance = status_label(run.get("acceptance"))
    parts = [run_id]
    if date:
        parts.append(date)
    if acceptance and acceptance != UNVERIFIED_LABEL:
        parts.append(acceptance)
    return " · ".join(parts)


def summary_kpis(context: dict[str, Any]) -> list[dict[str, str]]:
    """Собирает компактные KPI выбранного запуска для верхней панели."""
    run = context.get("run") or {}
    acceptance = context.get("acceptance") or {}
    overall = context.get("overall") or {}
    coverage = context.get("coverage") or {}
    lightgbm = overall.get("lightgbm") or {}
    sampled = bool(run.get("sampled"))
    coverage_tone = "unknown"
    overall_raw = coverage.get("overall_raw")
    target_raw = coverage.get("target_raw")
    if overall_raw is not None:
        coverage_tone = (
            "fail"
            if target_raw is not None and float(overall_raw) < float(target_raw)
            else "pass"
        )
    return [
        {
            "label": "Приёмка",
            "value": status_label(acceptance.get("status")),
            "hint": "Итоговый статус запуска",
            "tone": status_tone(acceptance.get("status")),
        },
        {
            "label": "WAPE LightGBM",
            "value": str(lightgbm.get("wape_display") or "—"),
            "hint": "Ниже — лучше",
            "tone": "neutral",
        },
        {
            "label": "Покрытие 80%",
            "value": str(coverage.get("overall") or "—"),
            "hint": f"Цель: {coverage.get('target') or '—'}",
            "tone": coverage_tone,
        },
        {
            "label": "Срез as_of",
            "value": str(run.get("as_of") or "—"),
            "hint": "Дата среза данных",
            "tone": "neutral",
        },
        {
            "label": "Выборка",
            "value": "Иллюстративная" if sampled else "Полная",
            "hint": "Режим входных данных",
            "tone": "fail" if sampled else "pass",
        },
    ]


def bar_width(value: Any, maximum: float = 1.0) -> float:
    """Переводит значение в ширину CSS-полосы 0–100%."""
    try:
        number = float(value)
        limit = float(maximum)
    except (TypeError, ValueError):
        return 0.0
    if limit <= 0:
        return 0.0
    share = min(1.0, max(0.0, number / limit))
    return round(share * 100.0, 1)


def interval_display_max(
    values: list[Any], upper_values: list[Any] | None = None
) -> float | None:
    """Возвращает верхнюю границу шкалы, если интервал искажает масштаб."""
    base_values = []
    for value in values:
        number = number_value(value)
        if number is not None and number >= 0:
            base_values.append(number)
    if not base_values:
        return None
    base_max = max(base_values)
    if base_max <= 0:
        return None
    if not upper_values:
        return None
    upper = []
    for value in upper_values:
        number = number_value(value)
        if number is not None and number >= 0:
            upper.append(number)
    if not upper:
        return None
    upper_max = max(upper)
    if upper_max <= base_max * 4:
        return None
    return base_max * 1.25


def number_value(value: Any) -> float | None:
    """Извлекает число из значения с пробелами, запятой или знаком процента."""
    text = str(value if value is not None else "").strip()
    normalized = (
        text.replace("\u00a0", "")
        .replace(" ", "")
        .replace("%", "")
        .replace(",", ".")
    )
    if not normalized:
        return None
    try:
        return float(normalized)
    except ValueError:
        return None


def coverage_chart(coverage: dict[str, Any]) -> dict[str, Any]:
    """Готовит данные столбчатой диаграммы покрытия 80% по фолдам."""

    def share(value: Any) -> float | None:
        """Приводит долю 0–1 или процент 0–100 к доле."""
        number = number_value(value)
        if number is None:
            return None
        return number / 100.0 if number > 1.0 else number

    target = share(coverage.get("target"))
    rows: list[dict[str, Any]] = []
    for item in coverage.get("by_fold") or []:
        raw = share(item.get("raw") if item.get("raw") is not None else item.get("value"))
        tone = "unknown"
        if raw is not None:
            tone = "fail" if target is not None and raw < target else "pass"
        rows.append(
            {
                "label": f"fold {item.get('fold') or '—'}",
                "value": str(item.get("value") or "—"),
                "width": bar_width(raw, 1.0) if raw is not None else 0.0,
                "tone": tone,
            }
        )
    return {
        "title": "Покрытие 80% по фолдам",
        "rows": rows,
        "target": bar_width(target, 1.0) if target is not None else None,
        "overall": str(coverage.get("overall") or "—"),
    }


def importance_chart(
    feature_importance: dict[str, Any],
    limit: int = 10,
) -> dict[str, Any]:
    """Готовит горизонтальные полосы топ-признаков по важности."""
    source = (feature_importance.get("rows") or [])[:limit]
    values = [
        number_value(row.get("raw"))
        for row in source
        if number_value(row.get("raw")) is not None
    ]
    maximum = max(values) if values else 0.0
    rows = []
    for row in source:
        raw = number_value(row.get("raw"))
        rows.append(
            {
                "label": str(row.get("feature") or "—"),
                "value": str(row.get("importance") or "—"),
                "width": bar_width(raw, maximum) if raw is not None else 0.0,
                "tone": "neutral",
            }
        )
    return {
        "title": "Топ признаков модели",
        "rows": rows,
        "target": None,
        "overall": str(feature_importance.get("total") or ""),
    }


def folds_wape_chart(folds: list[dict[str, Any]], limit: int = 12) -> dict[str, Any]:
    """Готовит диаграмму WAPE LightGBM по фолдам."""
    rows: list[dict[str, Any]] = []
    values: list[float] = []
    for item in (folds or [])[:limit]:
        raw = number_value(item.get("lgbm_wape"))
        if raw is None:
            continue
        values.append(raw)
        rows.append(
            {
                "label": f"fold {item.get('fold') or '—'}",
                "value": str(item.get("lgbm_wape") or "—"),
                "raw": raw,
            }
        )
    maximum = max(values) if values else 0.0
    for row in rows:
        raw = float(row.pop("raw"))
        row["width"] = bar_width(raw, maximum)
        row["tone"] = "pass" if maximum > 0 and raw <= maximum * 0.7 else "neutral"
    return {"title": "WAPE LightGBM по фолдам (ниже лучше)", "rows": rows, "target": None, "overall": ""}


def segments_wape_chart(segments: dict[str, Any], limit: int = 10) -> dict[str, Any]:
    """Готовит диаграмму проблемных сегментов по WAPE LightGBM."""
    source = (segments.get("rows") or [])[:limit]
    values = [
        number_value(row.get("lgbm_wape"))
        for row in source
        if number_value(row.get("lgbm_wape")) is not None
    ]
    maximum = max(values) if values else 0.0
    rows = []
    for row in source:
        raw = number_value(row.get("lgbm_wape"))
        if raw is None:
            continue
        rows.append(
            {
                "label": str(row.get("segment") or "—"),
                "value": str(row.get("lgbm_wape") or "—"),
                "width": bar_width(raw, maximum),
                "tone": "fail" if maximum > 0 and raw >= maximum * 0.85 else "pending",
            }
        )
    return {"title": "Топ сегментов по WAPE (проблемные зоны)", "rows": rows, "target": None, "overall": ""}


def forecast_volume_chart(forecast: dict[str, Any], limit: int = 12) -> dict[str, Any]:
    """Готовит диаграмму суммарного прогноза по датам."""
    source = (forecast.get("by_date") or [])[:limit]
    values = [row.get("forecast") for row in source]
    upper_values = [row.get("upper") for row in source]
    scale_max = interval_display_max(values, upper_values)
    scale_values = [
        number_value(row.get("forecast"))
        for row in source
        if number_value(row.get("forecast")) is not None
    ]
    maximum = scale_max or (max(scale_values) if scale_values else 0.0)
    rows = []
    for row in source:
        raw = number_value(row.get("forecast"))
        upper = number_value(row.get("upper"))
        clipped = scale_max is not None and upper is not None and upper > scale_max
        value = str(row.get("forecast") or "—")
        if clipped:
            value = f"{value} (верх {row.get('upper')})"
        rows.append(
            {
                "label": str(row.get("date") or "—"),
                "value": value,
                "width": bar_width(raw, maximum) if raw is not None else 0.0,
                "tone": "neutral",
            }
        )
    caption = ""
    if scale_max is not None:
        caption = "Шкала подобрана по прогнозу; верх интервала показан числом."
    return {
        "title": "Прогноз по датам (сумма)",
        "rows": rows,
        "target": None,
        "overall": "",
        "caption": caption,
    }


def forecast_ets_chart(forecast: dict[str, Any], limit: int = 6) -> dict[str, Any]:
    """Готовит диаграмму недельных итогов прогноза и ETS."""
    source = (forecast.get("ets_weekly") or [])[:limit]
    ensemble_on = any(
        row.get("ensemble") not in (None, "", "—") for row in source
    )
    values = []
    for row in source:
        for key in ("ets", "ensemble"):
            raw = number_value(row.get(key))
            if raw is not None:
                values.append(raw)
    maximum = max(values) if values else 0.0
    rows = []
    for row in source:
        ets_raw = number_value(row.get("ets"))
        final_raw = (
            number_value(row.get("ensemble")) if ensemble_on else ets_raw
        )
        final_text = (
            str(row.get("ensemble") or "—") if ensemble_on else str(row.get("ets") or "—")
        )
        ets_text = str(row.get("ets") or "—")
        rows.append(
            {
                "label": str(row.get("week_end") or f"нед {row.get('week')}"),
                "value": (
                    f"Итог {final_text} · ETS {ets_text}"
                    if ensemble_on
                    else ets_text
                ),
                "width": bar_width(final_raw, maximum) if final_raw is not None else 0.0,
                "tone": "neutral",
                "secondary_width": bar_width(ets_raw, maximum) if ets_raw is not None else 0.0,
                "secondary_tone": "ets",
            }
        )
    caption = ""
    if ensemble_on:
        caption = f"Вес ETS: {forecast.get('ensemble_weight') or '—'}"
    return {
        "title": (
            "Прогноз по неделям: ансамбль и ETS"
            if ensemble_on
            else "ETS, недельные итоги"
        ),
        "rows": rows,
        "target": None,
        "overall": "",
        "caption": caption,
    }


def forecast_clients_chart(forecast: dict[str, Any], limit: int = 10) -> dict[str, Any]:
    """Готовит диаграмму топ-клиентов по объёму прогноза."""
    source = (forecast.get("by_client") or [])[:limit]
    values = [
        number_value(row.get("forecast"))
        for row in source
        if number_value(row.get("forecast")) is not None
    ]
    maximum = max(values) if values else 0.0
    rows = []
    for row in source:
        raw = number_value(row.get("forecast"))
        rows.append(
            {
                "label": str(row.get("client") or "—"),
                "value": str(row.get("forecast") or "—"),
                "width": bar_width(raw, maximum) if raw is not None else 0.0,
                "tone": "neutral",
            }
        )
    return {"title": "Топ клиентов по прогнозу", "rows": rows, "target": None, "overall": ""}


def registry_metric_rows(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Приводит реестровые метрики к таблице для дашбордов."""
    return [
        {
            "Метрика": str(row.get("metric") or "—"),
            "Значение": str(row.get("value") if row.get("value") is not None else "—"),
            "Сегмент": str(row.get("segment") or "—"),
            "Фолд": str(row.get("fold") if row.get("fold") is not None else "—"),
        }
        for row in metrics
        if isinstance(row, dict)
    ]


def limitation_rows(limitations: list[Any]) -> list[dict[str, str]]:
    """Приводит ограничения запуска к таблице."""
    return [{"Ограничение": str(item)} for item in limitations or []]


def question_rows(questions: list[Any]) -> list[dict[str, str]]:
    """Приводит открытые вопросы запуска к таблице."""
    return [{"Вопрос": str(item)} for item in questions or []]


def filter_rows(rows: list[dict[str, Any]], query: Any) -> list[dict[str, Any]]:
    """Фильтрует строки таблицы по подстроке в любом значении."""
    text = str(query or "").strip().casefold()
    if not text:
        return list(rows)
    return [
        row
        for row in rows
        if any(text in str(value).casefold() for value in row.values())
    ]


def _sort_key(value: Any) -> tuple[int, Any]:
    """Сортирует числа как числа, остальные значения — как текст."""
    number = number_value(value)
    if number is not None:
        return (0, number)
    return (1, str(value if value is not None else "").strip().casefold())


def sort_rows(
    rows: list[dict[str, Any]],
    column: str,
    *,
    reverse: bool = False,
) -> list[dict[str, Any]]:
    """Сортирует строки таблицы по выбранной колонке без изменения исходника."""
    return sorted(rows, key=lambda row: _sort_key(row.get(column)), reverse=reverse)


def column_width(column: str, rows: list[dict[str, Any]]) -> int:
    """Подбирает ширину колонки по заголовку и первым строкам."""
    longest = len(str(column))
    for row in rows[:50]:
        longest = max(longest, len(str(row.get(column) or "")))
    return max(90, min(260, longest * 8 + 24))


def wrap_length(width: int) -> int:
    """Возвращает безопасную длину переноса текста для текущей ширины."""
    return max(280, int(width) - 80)
