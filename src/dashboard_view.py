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
        "legacy": "Обычный расчёт (без отдельного учёта промо)",
        "separate_models": "Учитывать промо отдельно (по истории)",
    },
    "ml_promo_profile": {
        "historical": "Брать промо из истории",
        "zero": "Считать будущие промо нулевыми",
        "none": "Не использовать промо-профиль",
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


def _percent(value: Any, *, signed: bool = False) -> str:
    """Форматирует долю как процент; непригодные значения дают «—»."""
    number = number_value(value)
    if number is None:
        return "—"
    return f"{number:+.1%}" if signed else f"{number:.1%}"


def _metric_value(values: dict[str, Any], name: str) -> float | None:
    """Читает метрику из контекста с сырым или отформатированным ключом."""
    value = number_value(values.get(f"{name}_raw"))
    if value is None:
        value = number_value(values.get(name))
    return value


def _cause_row(
    reason: str, evidence: str, impact: str, action: str
) -> dict[str, str]:
    """Создаёт строку таблицы объяснения высокого WAPE."""
    return {
        "Причина": reason,
        "Что видно в данных": evidence,
        "Почему растёт WAPE": impact,
        "Что проверить": action,
    }


def _wape_cause_zero_actual(dust: dict[str, Any]) -> dict[str, str] | None:
    """Описывает вклад нулевых фактов в общий WAPE."""
    zeros = number_value(dust.get("zero_actual_rows"))
    rows = number_value(dust.get("rows"))
    if zeros is None or rows is None or zeros <= 0 or rows <= 0:
        return None
    evidence = f"{zeros:.0f} из {rows:.0f} точек ({zeros / rows:.1%}) с фактом 0"
    total = number_value(dust.get("wape_total"))
    nonzero = number_value(dust.get("wape_nonzero_actual"))
    if total is not None and nonzero is not None:
        evidence += f"; WAPE по строкам {total:.1%} → {nonzero:.1%} без нулей"
    impact = "Часть ошибки приходится на прогноз в дни без отгрузок"
    share = number_value(dust.get("dust_share_of_forecast"))
    if share is not None:
        impact += f" ({share:.1%} массы прогноза)"
    return _cause_row(
        "Много нулевых фактов (прерывистый спрос)",
        evidence,
        impact,
        "Проверить модель для нулей: hurdle/интермитентность и порог отсечения.",
    )


def _wape_cause_bias(
    dust: dict[str, Any], bias_after: dict[str, Any]
) -> dict[str, str] | None:
    """Описывает смещение прогноза по сумме на фолдах и после среза."""
    total = number_value(dust.get("bias_total"))
    nonzero = number_value(dust.get("bias_nonzero_actual"))
    post = number_value(bias_after.get("bias"))
    values = [total, nonzero, post]
    if not any(value is not None and abs(value) >= 0.05 for value in values):
        return None
    parts: list[str] = []
    if total is not None or nonzero is not None:
        parts.append(
            f"фолды: общий {_percent(total, signed=True)}, "
            f"на ненулевых {_percent(nonzero, signed=True)}"
        )
    if post is not None:
        parts.append(
            f"после среза {_percent(post, signed=True)}, "
            f"WAPE {_percent(bias_after.get('wape'))}"
        )
    dominant = total if total is not None else post
    direction = "Недопрогноз" if dominant is not None and dominant < 0 else "Перепрогноз"
    return _cause_row(
        "Систематическое смещение прогноза",
        "; ".join(parts) + ".",
        f"{direction} по сумме напрямую увеличивает WAPE на агрегированном уровне.",
        "Проверить коррекцию смещения на валидационных фолдах, без данных после среза.",
    )


def _wape_cause_fold_spread(folds: list[dict[str, Any]]) -> dict[str, str] | None:
    """Находит период с заметно худшим WAPE относительно остальных."""
    pairs: list[tuple[Any, float]] = []
    for item in folds:
        value = number_value(item.get("lgbm_wape_value"))
        if value is not None:
            pairs.append((item.get("fold"), value))
    if len(pairs) < 2:
        return None
    worst = max(pairs, key=lambda pair: pair[1])
    best = min(pairs, key=lambda pair: pair[1])
    spread = worst[1] - best[1]
    if spread < 0.08:
        return None
    return _cause_row(
        "Нестабильность по периодам",
        (
            f"fold {worst[0]}: {worst[1]:.1%}, fold {best[0]}: {best[1]:.1%} "
            f"(разброс {spread:.1%})"
        ),
        "Средний WAPE скрывает отдельные периоды сильной ошибки.",
        f"Разобрать fold {worst[0]}: промо, праздники, изменение ассортимента.",
    )


def _wape_cause_segments(
    segments: dict[str, Any], overall: dict[str, Any]
) -> dict[str, str] | None:
    """Находит сегменты с аномально высоким WAPE."""
    mean = _metric_value(overall.get("lightgbm") or {}, "wape")
    threshold = max(1.0, mean * 2) if mean is not None else 1.0
    candidates: list[tuple[dict[str, Any], float]] = []
    for row in segments.get("rows") or []:
        value = number_value(row.get("lgbm_value"))
        if value is not None and value >= threshold:
            candidates.append((row, value))
    if not candidates:
        return None
    top = sorted(candidates, key=lambda pair: pair[1], reverse=True)[:2]
    evidence = "; ".join(
        f"{row.get('label') or '—'}: {value:.1%}" for row, value in top
    )
    if mean is not None:
        evidence += f" при среднем {mean:.1%}"
    return _cause_row(
        "Ошибка сосредоточена в сегментах",
        evidence,
        "Редкие сегменты с большой ошибкой поднимают общий WAPE.",
        "Проверить их объём, промо и полноту категорийных признаков.",
    )


def _wape_cause_grain(overall: dict[str, Any]) -> dict[str, str] | None:
    """Объясняет высокий WAPE при MASE лучше наивного прогноза."""
    lgbm = overall.get("lightgbm") or {}
    wape = _metric_value(lgbm, "wape")
    mase = _metric_value(lgbm, "mase")
    if wape is None or mase is None or mase >= 1.0 or wape <= 0.2:
        return None
    naive = _metric_value(overall.get("naive") or {}, "wape")
    evidence = f"MASE {mase:.3f} < 1 (лучше наивного lag 7), но WAPE {wape:.1%}"
    if naive is not None:
        evidence += f" против {naive:.1%} у наивного"
    return _cause_row(
        "Сложность уровня клиент × SKU × неделя",
        evidence,
        "Ошибка велика в абсолютном выражении, хотя модель обыгрывает простой прогноз.",
        "Для управления смотреть агрегированный KPI; entity-уровень — диагностика.",
    )


def _wape_cause_continuity(
    run: dict[str, Any], history: dict[str, Any]
) -> dict[str, str] | None:
    """Находит предупреждение о разрывах в истории продаж."""
    warnings = run.get("warnings") or []
    gap = next(
        (
            str(item)
            for item in warnings
            if "непрерывность" in str(item).lower()
            or "разрыв" in str(item).lower()
        ),
        "",
    )
    if not gap:
        return None
    available = number_value(history.get("available_num"))
    required = number_value(history.get("required_num"))
    evidence = gap.rstrip(". ")
    if available is not None and required is not None:
        evidence += f"; история {available:.0f}/{required:.0f} дней"
    return _cause_row(
        "Разрывы в истории",
        evidence + ".",
        "Пропуски дней ухудшают лаги и сезонные признаки модели.",
        "Сверить validation_report.json и полноту cleaned_fact.parquet.",
    )


def wape_cause_rows(
    context: dict[str, Any], limit: int = 6
) -> list[dict[str, str]]:
    """Собирает объяснения высокого WAPE из диагностики выбранного запуска.

    Args:
        context: контекст дашборда из ``report.build_dashboard_context``.
        limit: максимум строк в таблице.

    Returns:
        Строки «Причина — доказательство — влияние — проверка».
    """
    rows = [
        row
        for row in (
            _wape_cause_zero_actual(context.get("dust") or {}),
            _wape_cause_bias(
                context.get("dust") or {}, context.get("bias_after") or {}
            ),
            _wape_cause_fold_spread(context.get("folds") or []),
            _wape_cause_segments(
                context.get("segments") or {}, context.get("overall") or {}
            ),
            _wape_cause_grain(context.get("overall") or {}),
            _wape_cause_continuity(
                context.get("run") or {}, context.get("history") or {}
            ),
        )
        if row is not None
    ]
    if not rows:
        return [
            _cause_row(
                "Автоматических причин не найдено",
                "Нет данных о нулях, смещении, разбросе фолдов и аномальных сегментах.",
                "Диагностический блок не нашёл подтверждённого сигнала.",
                "Проверить исходные данные и параметры запуска вручную.",
            )
        ]
    return rows[:limit]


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
                "y": raw,
            }
        )
    caption = ""
    if scale_max is not None:
        caption = "Шкала подобрана по прогнозу; верх интервала показан числом."
    return {
        "title": "Прогноз по датам (сумма)",
        "kind": "line",
        "y_label": "Прогноз",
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
                "y": final_raw,
                "y2": ets_raw,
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
        "kind": "line",
        "y_label": "Итог" if ensemble_on else "ETS",
        "y2_label": "ETS",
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
