from __future__ import annotations

"""Тонкий Tkinter-интерфейс планировщика: вызывает только workflow."""

import queue
import sys
import threading
import traceback
import webbrowser
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

from ml.progress import ProgressCallback
from src import dashboard_view
from storage import ROOT, is_frozen, resolve_writable
from workflow import (
    Result,
    export_dashboard,
    load_dashboard,
    run_baseline,
    run_disaggregate,
    run_export,
    run_forecast,
    run_full_cycle,
    run_ingest,
    run_ml_audit,
    run_ml_ets,
    run_ml_evaluate,
    run_ml_export,
    run_ml_features,
    run_ml_predict,
    run_ml_train,
    run_season,
    run_validate,
)

COMMANDS = (
    ("ingest", "Ингест"),
    ("baseline", "Базовая линия"),
    ("season", "Сезонность"),
    ("forecast", "Прогноз"),
    ("disaggregate", "Дезагрегация"),
    ("validate", "Валидация"),
    ("export", "Экспорт"),
)

ML_COMMANDS = (
    ("ml-features", "ML-признаки"),
    ("ml-train", "ML-обучение"),
    ("ml-ets", "ML-ETS"),
    ("ml-evaluate", "ML-оценка"),
    ("ml-predict", "ML-прогноз"),
    ("ml-audit", "ML-аудит"),
    ("ml-export", "ML-экспорт"),
)

DASHBOARD_TABS = (
    "Реестр",
    "Метрики",
    "Прогноз",
    "Аудит",
    "Данные и качество",
    "Манифест",
)

MAIN_TABS = (
    "Данные",
    "Прогноз",
    "План",
    "ML",
)

COLORS = {
    "bg": "#f3f3f3",
    "card": "#ffffff",
    "ink": "#1b1b1b",
    "muted": "#605e5c",
    "line": "#e1dfdd",
    "accent": "#0067c0",
    "accent_hover": "#0f6cbd",
    "accent_pressed": "#005a9e",
    "accent_soft": "#e5f1fb",
    "hover": "#f5f5f5",
    "log": "#fbfbfb",
    "row_alt": "#f8f8f8",
    "tooltip": "#fbfbfb",
    "tooltip_border": "#b8b6b4",
    "pass": "#107c10",
    "fail": "#c42b1c",
    "pending": "#9d5d00",
    "ets": "#c26b1b",
}

BODY_FONT_CANDIDATES = ("Segoe UI Variable Text", "Segoe UI", "Arial")
DISPLAY_FONT_CANDIDATES = ("Segoe UI Variable Display", "Segoe UI Semibold", "Segoe UI")
MONO_FONT_CANDIDATES = ("Cascadia Mono", "Consolas", "Courier New")

DATE_INPUT_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%d.%m.%y")

TOOLTIP_DELAY_MS = 420

FIELD_HINTS = {
    "Файл факта": "Путь к CSV/TXT/XLSX с фактом отгрузок. Кнопка «Обзор» помогает выбрать файл.",
    "Лист XLSX": "Имя или номер листа Excel. Пустое поле означает лист по умолчанию.",
    "Недель истории": "Ожидаемая глубина истории для предупреждения в базовой линии. Не фильтрует данные.",
    "Метрика": "Что прогнозировать: штуки или сумма без НДС. Держите одну метрику на весь цикл.",
    "Метод сезонности": "Метод расчёта сезонных индексов. Доступные значения заданы в конфиге.",
    "Период": "Гранулярность сезонности. Сейчас доступен недельный период.",
    "Исключить промо": "Не учитывать промо-строки в базовой линии. В ML промо сохраняется как признак.",
    "Горизонт": "Длина прогноза: 3w или 6w. Используется в «Прогноз» и «Полный цикл».",
    "Уровень": "Уровень группировки прогноза, например sku,client или sku,client,address.",
    "Версия": "Имя версии плана. Пусто — имя создастся автоматически; после прогноза заполняется.",
    "Проверки": "Список проверок для «Валидация» через запятую, например hierarchy,sums.",
    "Из горизонта": "Исходный горизонт для дезагрегации, обычно 6w.",
    "В горизонт": "Целевой горизонт дезагрегации, обычно 3w.",
    "Метод дезагрегации": "Как распределить план: proportional — по истории, uniform — равномерно.",
    "Формат экспорта": "Формат файла экспорта. Сейчас поддерживается xlsx.",
    "ML-файл": "Входной CSV/XLSX/Parquet для ML. Пусто — data.input из ML-конфига.",
    "ML-метрика": "Целевая метрика ML: штуки, килограммы или сумма без НДС.",
    "ML-горизонт": "Длина ML-прогноза и горизонт экспорта: 1w, 3w или 6w.",
    "ML-уровень": "Уровень агрегации ML-прогноза, например sku,client,delivery_point.",
    "ML-run ID": "ID запуска для оценки, прогноза, аудита, экспорта и дашборда. Пусто — latest-запуск.",
    "ML-output": "Путь XLSX для ML-экспорта. Пусто — data/exports/ml_<run_id>.xlsx.",
    "ML-срез (as-of)": "Единая дата среза для признаков, обучения и прогноза: ГГГГ-ММ-ДД или ДД.ММ.ГГГГ. Пусто — конфиг или последняя дата.",
    "ML-seed": "Целое зерно воспроизводимости обучения, обычно 42.",
    "ML-сегменты": "Сегменты для ML-оценки через запятую, например client,category,region.",
    "ML-проверки": "Проверки утечек для ML-аудита через запятую, например point-in-time,group-overlap,post-hoc.",
    "ML-конфиг": "YAML-конфиг модели: target, признаки, метрики и пути. По умолчанию configs/model.yaml.",
    "Режим промо": "Как учитывать промо в прогнозе: legacy = будущее без промо (0); separate_models = non-promo + promo по историческому профилю (D1).",
    "Источник промо-профиля": "Откуда брать будущий промо-профиль для D1: historical = по истории; none = не применять профиль.",
    "Окно профиля, дней": "Сколько прошлых дней использовать для исторического промо-профиля (D1).",
}

ML_BUTTON_HINTS = {
    "Обзор ML": "Выбрать CSV/XLSX/Parquet для ML-команд и заполнить поле «ML-файл».",
    "ML-признаки": "Построить point-in-time признаки и сохранить Parquet для диагностики.",
    "ML-обучение": "Обучить LightGBM и зарегистрировать запуск; поле «ML-run ID» заполнится.",
    "ML-ETS": "Рассчитать полный ETS-бенчмарк на фолдах; может идти несколько часов.",
    "ML-оценка": "Посчитать WAPE/MASE, покрытие и сегменты для выбранного «ML-run ID».",
    "ML-прогноз": "Построить прогноз на 1, 3 или 6 недель и зарегистрировать completed.",
    "ML-аудит": "Проверить утечки: point-in-time, пересечения групп и post-hoc признаки.",
    "ML-экспорт": "Выгрузить обучение и прогноз выбранного запуска в XLSX.",
    "Без промо": "Переключить режим на legacy и отключить промо-профиль; обучение не запускается.",
    "С промо D1": "Переключить режим на separate_models и исторический профиль; обучение не запускается.",
}


def choose_theme(available: Any, platform_name: str = sys.platform) -> str:
    """Выбирает нативную тему Windows или безопасный кроссплатформенный fallback."""
    names = {str(name).casefold(): str(name) for name in available}
    if platform_name.startswith("win") and "vista" in names:
        return names["vista"]
    if "clam" in names:
        return names["clam"]
    return next(iter(names.values()), "default")


def choose_font(families: Any, candidates: tuple[str, ...]) -> str:
    """Возвращает первый доступный шрифт из списка предпочтений."""
    available = {str(name).casefold(): str(name) for name in families}
    for candidate in candidates:
        if candidate.casefold() in available:
            return available[candidate.casefold()]
    return candidates[-1]


def _bind_tooltip(widget: tk.Widget, text: str) -> None:
    """Показывает краткую подсказку при наведении на виджет."""
    state: dict[str, Any] = {"after": None, "window": None}

    def close() -> None:
        """Скрывает подсказку и отменяет отложенный показ."""
        after_id = state["after"]
        if after_id is not None:
            try:
                widget.after_cancel(after_id)
            except tk.TclError:
                pass
            state["after"] = None
        window = state["window"]
        if window is not None:
            try:
                window.destroy()
            except tk.TclError:
                pass
            state["window"] = None

    def show() -> None:
        """Создаёт окно подсказки рядом с курсором."""
        state["after"] = None
        if state["window"] is not None:
            return
        try:
            if not widget.winfo_exists():
                return
            width = 360
            x = widget.winfo_pointerx() + 12
            y = widget.winfo_pointery() + 18
            x = max(8, min(x, widget.winfo_screenwidth() - width - 16))
            y = max(8, min(y, widget.winfo_screenheight() - 100))
            window = tk.Toplevel(widget)
            window.wm_overrideredirect(True)
            window.wm_attributes("-topmost", True)
            window.configure(background=COLORS["tooltip_border"])
            holder = tk.Frame(window, background=COLORS["tooltip_border"])
            holder.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
            tk.Label(
                holder,
                text=text,
                justify=tk.LEFT,
                background=COLORS["tooltip"],
                foreground=COLORS["ink"],
                wraplength=width - 20,
                padx=8,
                pady=6,
            ).pack(fill=tk.BOTH, expand=True)
            window.wm_geometry(f"+{x}+{y}")
            state["window"] = window
        except tk.TclError:
            state["window"] = None

    def enter(_event: tk.Event | None = None) -> None:
        """Планирует показ подсказки после короткой задержки."""
        if state["after"] is None and state["window"] is None:
            state["after"] = widget.after(TOOLTIP_DELAY_MS, show)

    widget.bind("<Enter>", enter, add="+")
    widget.bind("<Leave>", lambda _event: close(), add="+")
    widget.bind("<ButtonPress>", lambda _event: close(), add="+")
    widget.bind("<MouseWheel>", lambda _event: close(), add="+")
    widget.bind("<Destroy>", lambda _event: close(), add="+")


def _bind_tooltip_tree(widget: tk.Widget, text: str) -> None:
    """Привязывает одну подсказку к виджету и всем его дочерним элементам."""
    _bind_tooltip(widget, text)
    for child in widget.winfo_children():
        _bind_tooltip_tree(child, text)


def parse_slice_text(text: Any) -> date | None:
    """Разбирает дату среза в ISO или ДД.ММ.ГГГГ; пустое значение — None."""
    value = str(text or "").strip()
    if not value:
        return None
    for fmt in DATE_INPUT_FORMATS:
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError("ML-as-of должен быть датой в формате ГГГГ-ММ-ДД или ДД.ММ.ГГГГ")


def normalize_slice_text(text: Any) -> str | None:
    """Приводит дату среза к ISO или None, отклоняя некорректный ввод."""
    parsed = parse_slice_text(text)
    return parsed.isoformat() if parsed else None


def shift_slice_text(text: Any, days: int) -> str:
    """Сдвигает дату среза на дни; пустое поле заполняется сегодняшней датой."""
    parsed = parse_slice_text(text)
    base = parsed or date.today()
    return (base + timedelta(days=days)).isoformat()


def _display(value: Any) -> str:
    """Приводит значение дашборда к строке для таблицы."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, (list, tuple, set)):
        return "; ".join(_display(item) for item in value)
    if isinstance(value, dict):
        return "; ".join(f"{key}: {_display(item)}" for key, item in value.items())
    return str(value)


def _table(items: Any, columns: list[tuple[str, str]]) -> list[dict[str, str]]:
    """Переводит строки контекста в плоскую таблицу с русскими заголовками."""
    if not isinstance(items, list):
        return []
    return [
        {header: _display(item.get(key)) for key, header in columns}
        for item in items
        if isinstance(item, dict)
    ]


def dashboard_summary(context: dict[str, Any]) -> str:
    """Формирует краткую строку состояния выбранного запуска."""
    run = context.get("run") or {}
    acceptance = context.get("acceptance") or {}
    return " | ".join(
        (
            f"run_id: {_display(run.get('run_id')) or 'не выбран'}",
            f"приёмка: {dashboard_view.status_label(acceptance.get('status'))}",
            f"прогноз: {dashboard_view.status_label(run.get('forecast_status'))}",
            f"выборка: {_display(bool(run.get('sampled')))}",
        )
    )


def dashboard_sections(context: dict[str, Any]) -> list[dict[str, Any]]:
    """Готовит все разделы автономного дашборда для окна Tkinter.

    Args:
        context: результат ``workflow.load_dashboard``.

    Returns:
        Список вкладок с разделами и плоскими таблицами для ``ttk.Treeview``.
    """
    run = context.get("run") or {}
    acceptance = context.get("acceptance") or {}
    forecast = context.get("forecast") or {}
    overall = context.get("overall") or {}
    segments = context.get("segments") or {}
    features = context.get("feature_importance") or {}
    coverage = context.get("coverage") or {}
    audit = context.get("audit") or {}
    post_hoc = context.get("post_hoc") or {}
    reconciliation = context.get("reconciliation") or {}
    history = context.get("history") or {}
    data_quality = context.get("data_quality") or {}
    exclusions = context.get("exclusions") or {}
    manifest = context.get("manifest") or {}
    illustrative = str(context.get("illustrative") or "")

    models = (
        ("LightGBM", "lightgbm"),
        ("ETS", "ets"),
        ("Наивный прогноз", "naive"),
    )

    def values_row(name: str, value: Any) -> dict[str, str]:
        """Создаёт строку пары «показатель — значение»."""
        return {"Показатель": name, "Значение": _display(value)}

    def summary_rows(items: list[tuple[str, Any]]) -> list[dict[str, str]]:
        """Создаёт таблицу показателей из пар."""
        return [values_row(name, value) for name, value in items]

    registry_sections: list[dict[str, Any]] = [
        {
            "title": "Сводка",
            "rows": [
                {
                    "Показатель": item["label"],
                    "Значение": item["value"],
                    "Комментарий": item["hint"],
                }
                for item in dashboard_view.summary_kpis(context)
            ],
        },
        {
            "title": "Запуски",
            "rows": _table(
                context.get("runs"),
                [
                    ("run_id", "run_id"),
                    ("started", "Начат"),
                    ("finished", "Завершён"),
                    ("status_label", "Статус"),
                    ("acceptance_label", "Приёмка"),
                    ("sampled", "Выборка"),
                    ("days", "Дней"),
                    ("rows", "Строк"),
                ],
            ),
        },
        {
            "title": "Выбранный запуск",
            "rows": summary_rows(
                [
                    ("run_id", run.get("run_id")),
                    ("flow_run_id", run.get("flow_run_id")),
                    (
                        "Статус запуска",
                        run.get("launch_status_display") or run.get("launch_status"),
                    ),
                    (
                        "Статус прогноза",
                        run.get("forecast_status_display") or run.get("forecast_status"),
                    ),
                    ("Срез as_of", run.get("as_of")),
                    ("Метрика", run.get("metric_display") or run.get("metric")),
                    (
                        "Кандидат",
                        run.get("candidate_display") or run.get("candidate"),
                    ),
                    ("Создан", run.get("created_at")),
                    ("Источник", run.get("source")),
                    ("Выборка", bool(run.get("sampled"))),
                    ("Примечания", run.get("warnings")),
                ],
            )
            if run
            else [],
        },
        {
            "title": "Приёмка",
            "rows": _table(
                acceptance.get("checks"),
                [
                    ("name", "Проверка"),
                    ("actual", "Факт"),
                    ("target", "Цель"),
                    ("status_display", "Статус"),
                ],
            ),
        },
    ]
    if acceptance.get("reasons"):
        registry_sections.append(
            {
                "title": "Причины",
                "rows": [
                    {"Причина": _display(reason)}
                    for reason in acceptance.get("reasons") or []
                ],
            }
        )
    limitations = dashboard_view.limitation_rows(context.get("limitations") or [])
    if limitations:
        registry_sections.append(
            {"title": "Ограничения", "rows": limitations}
        )
    questions = dashboard_view.question_rows(context.get("questions") or [])
    if questions:
        registry_sections.append(
            {"title": "Открытые вопросы", "rows": questions}
        )

    metrics_sections: list[dict[str, Any]] = [
        {
            "title": "Средние метрики",
            "rows": [
                {
                    "Модель": label,
                    "WAPE": _display((overall.get(key) or {}).get("wape_display")),
                    "MASE": _display((overall.get(key) or {}).get("mase_display")),
                    "MAE": _display((overall.get(key) or {}).get("mae_display")),
                    "RMSE": _display((overall.get(key) or {}).get("rmse_display")),
                }
                for label, key in models
            ],
        },
        {
            "title": "Фолды",
            "rows": _table(
                context.get("folds"),
                [
                    ("fold", "Фолд"),
                    ("train", "Обучение"),
                    ("test", "Тест"),
                    ("lgbm_wape", "WAPE LGBM"),
                    ("ets_wape", "WAPE ETS"),
                    ("naive_wape", "WAPE naive"),
                    ("lgbm_mase", "MASE LGBM"),
                    ("coverage", "Покрытие 80%"),
                    ("note", "Примечание"),
                ],
            ),
            "chart": dashboard_view.folds_wape_chart(context.get("folds") or []),
        },
        {
            "title": "Сегменты",
            "caption": (
                f"Показано {len(segments.get('rows') or [])} "
                f"из {_display(segments.get('total')) or 0} сегментов."
            ),
            "rows": _table(
                segments.get("rows"),
                [
                    ("label", "Сегмент"),
                    ("lgbm_wape", "WAPE LightGBM"),
                    ("naive_wape", "WAPE naive"),
                    ("coverage", "Покрытие 80%"),
                    ("folds", "Фолдов"),
                    ("note", "Примечание"),
                ],
            ),
            "chart": dashboard_view.segments_wape_chart(segments),
        },
        {
            "title": "Важность признаков",
            "caption": (
                f"Показано {features.get('shown')} из {features.get('total')} признаков."
                if features.get("rows")
                else _display(features.get("reason"))
            ),
            "rows": _table(
                features.get("rows"),
                [
                    ("feature", "Признак"),
                    ("importance", "Важность"),
                    ("share", "Доля"),
                ],
            ),
            "chart": dashboard_view.importance_chart(features),
        },
        {
            "title": "Покрытие интервалов",
            "caption": (
                f"Среднее: {coverage.get('overall') or '—'}; "
                f"цель: {coverage.get('target') or '—'}."
            ),
            "rows": _table(
                coverage.get("by_fold"),
                [("fold", "Фолд"), ("value", "Покрытие 80%")],
            ),
            "chart": dashboard_view.coverage_chart(coverage),
        },
        {
            "title": "Метрики реестра",
            "rows": dashboard_view.registry_metric_rows(context.get("metrics") or []),
        },
    ]

    forecast_sections: list[dict[str, Any]]
    if forecast.get("reason"):
        forecast_sections = [
            {
                "title": "Прогноз",
                "rows": [values_row("Сообщение", forecast.get("reason"))],
            }
        ]
    else:
        forecast_sections = [
            {
                "title": "Сумма по датам",
                "rows": _table(
                    forecast.get("by_date"),
                    [
                        ("date", "Дата"),
                        ("forecast", "Прогноз"),
                        ("lower", "Нижняя граница 80%"),
                        ("upper", "Верхняя граница 80%"),
                    ],
                ),
                "chart": dashboard_view.forecast_volume_chart(forecast),
            },
            {
                "title": "Топ-10 клиентов по прогнозу",
                "rows": _table(
                    forecast.get("by_client"),
                    [("client", "Клиент"), ("forecast", "Прогноз")],
                ),
                "chart": dashboard_view.forecast_clients_chart(forecast),
            },
        ]
        ets_weekly = forecast.get("ets_weekly") or []
        if ets_weekly:
            forecast_sections.append(
                {
                    "title": "ETS, недельные итоги",
                    "caption": (
                        "ETS показан недельными суммами; LightGBM — сумма "
                        "за те же дни."
                    ),
                    "rows": _table(
                        ets_weekly,
                        [
                            ("week", "Неделя"),
                            ("week_start", "Начало"),
                            ("week_end", "Конец"),
                            ("lgbm", "LightGBM, сумма"),
                            ("ets", "ETS, прогноз"),
                        ],
                    ),
                    "chart": dashboard_view.forecast_ets_chart(forecast),
                }
            )
        elif forecast.get("ets_reason"):
            forecast_sections.append(
                {
                    "title": "ETS, недельные итоги",
                    "rows": [values_row("Сообщение", forecast.get("ets_reason"))],
                }
            )

    audit_sections: list[dict[str, Any]] = [
        {
            "title": "Аудит утечек",
            "rows": summary_rows(
                [
                    ("Статус", audit.get("status_display") or audit.get("status")),
                    ("Причина", audit.get("reason")),
                    ("Блокирующие проверки", audit.get("blocking")),
                ]
            ),
        },
        {
            "title": "Проверки аудита",
            "rows": _table(
                audit.get("checks"),
                [("name_display", "Проверка"), ("status_display", "Статус")],
            ),
        },
        {
            "title": "Post-hoc признаки",
            "rows": summary_rows(
                [
                    (
                        "Статус",
                        post_hoc.get("status_display") or post_hoc.get("status"),
                    ),
                    ("Примечание", post_hoc.get("note")),
                    ("Ошибки", post_hoc.get("errors")),
                ]
            ),
        },
        {
            "title": "Post-hoc детали",
            "rows": _table(
                post_hoc.get("rows"),
                [
                    ("scope", "Область"),
                    ("feature", "Признак"),
                    ("status_display", "Статус"),
                ],
            ),
        },
        {
            "title": "Согласование иерархии",
            "rows": summary_rows(
                [
                    (
                        "Статус",
                        reconciliation.get("status_display")
                        or reconciliation.get("status"),
                    ),
                    (
                        "Метод",
                        reconciliation.get("method_display")
                        or reconciliation.get("method"),
                    ),
                    ("Допуск", reconciliation.get("tolerance")),
                    ("Макс. отклонение", reconciliation.get("max_deviation")),
                    ("Нарушения", reconciliation.get("violations")),
                    ("Причина", reconciliation.get("reason")),
                ]
            ),
        },
        {
            "title": "Отклонения по метрикам",
            "rows": _table(
                reconciliation.get("deviations"),
                [
                    ("name_display", "Метрика"),
                    ("deviation", "Отклонение"),
                    ("status_display", "Статус"),
                ],
            ),
        },
        {
            "title": "Достаточность истории",
            "rows": summary_rows(
                [
                    ("Доступно дней", history.get("available")),
                    ("Требуется дней", history.get("required")),
                    ("Дефицит", history.get("deficit")),
                    ("Достаточно", history.get("sufficient")),
                    ("Основание", history.get("basis")),
                    ("Мин. недель обучения", history.get("min_train_weeks")),
                    ("Фолдов", history.get("n_folds")),
                ]
            ),
        },
    ]

    data_sections: list[dict[str, Any]] = [
        {
            "title": "Паспорт источника",
            "caption": (
                f"{illustrative} Использована выборка сущностей; "
                "прогноз нельзя использовать как утверждённый план."
                if data_quality.get("sampled")
                else ""
            ),
            "rows": _table(
                data_quality.get("rows"),
                [("name", "Показатель"), ("value", "Значение")],
            ),
        },
        {
            "title": "Исключённые строки",
            "caption": _display(exclusions.get("info")),
            "rows": _table(
                exclusions.get("rows"),
                [
                    ("reason", "Причина"),
                    ("scope", "Область"),
                    ("count", "Строк"),
                    ("share", "Доля"),
                ],
            ),
        },
        {
            "title": "Хеш исключённых строк",
            "rows": [values_row("sha256", data_quality.get("excluded_sha256"))],
        },
    ]

    manifest_sections: list[dict[str, Any]] = [
        {
            "title": "Паспортные хеши",
            "rows": _table(
                context.get("hashes"),
                [("name", "Поле"), ("value", "Значение")],
            ),
        },
        {
            "title": "Окружение",
            "rows": _table(
                context.get("environment"),
                [("name", "Поле"), ("value", "Значение")],
            ),
        },
        {
            "title": "Содержимое манифеста",
            "caption": _display(context.get("manifest_path")) or "Путь неизвестен",
            "rows": [
                {"Поле": str(key), "Значение": _display(value)}
                for key, value in manifest.items()
            ],
        },
        {
            "title": "Артефакты реестра",
            "rows": _table(
                context.get("artifacts"),
                [
                    ("kind", "Тип"),
                    ("path", "Путь"),
                    ("sha256", "SHA-256"),
                    ("bytes", "Байт"),
                ],
            ),
        },
        {
            "title": "Решения человека",
            "rows": _table(
                context.get("decisions"),
                [
                    ("decision", "Решение"),
                    ("decided_by", "Автор"),
                    ("decided_at", "Время"),
                    ("basis", "Основание"),
                ],
            ),
        },
    ]

    return [
        {"title": DASHBOARD_TABS[0], "sections": registry_sections},
        {"title": DASHBOARD_TABS[1], "sections": metrics_sections},
        {"title": DASHBOARD_TABS[2], "sections": forecast_sections},
        {"title": DASHBOARD_TABS[3], "sections": audit_sections},
        {"title": DASHBOARD_TABS[4], "sections": data_sections},
        {"title": DASHBOARD_TABS[5], "sections": manifest_sections},
    ]


def format_result(result: Result) -> str:
    """Преобразует результат оркестратора в текст для лога GUI."""
    lines = [str(result["title"])]
    rows = result.get("rows", [])
    if not rows:
        lines.append("(пусто)")
    else:
        columns = list(rows[0].keys())
        lines.append(" | ".join(columns))
        lines.extend(" | ".join(str(row.get(name, "")) for name in columns) for row in rows)
    lines.extend(str(note) for note in result.get("notes", []))
    lines.extend(f"ПРЕДУПРЕЖДЕНИЕ: {warning}" for warning in result.get("warnings", []))
    return "\n".join(lines) + "\n"


def launch(config: dict[str, Any]) -> None:
    """Создаёт окно и запускает цикл обработки событий Tkinter."""
    app = App(config)
    app.mainloop()


class App(tk.Tk):
    """Обоснование класса: Tkinter требует объекта окна и цикла mainloop."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Создаёт окно с этапами работы, журналом и строкой статуса."""
        super().__init__()
        self.settings = config
        self.title(self.settings["gui"]["title"])
        self.geometry(self.settings["gui"]["geometry"])
        self.minsize(920, 640)
        self.status_var = tk.StringVar(value="Готово")
        self.busy_var = tk.StringVar(value="")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_text_var = tk.StringVar(value="ML-прогресс: ожидание")
        self._ml_queue: queue.Queue[tuple[str, Any]] | None = None
        self._ml_poll_id: str | None = None
        self._progress_rings: dict[str, dict[str, Any]] = {}
        self._active_progress_ring: str | None = None
        self.dashboard_status_var = tk.StringVar(value="Дашборд не загружен")
        self.dashboard_window: tk.Toplevel | None = None
        self.dashboard_notebook: ttk.Notebook | None = None
        self.dashboard_run_selector: ttk.Combobox | None = None
        self.dashboard_context: dict[str, Any] = {}
        self.dashboard_html = ""
        self._buttons: list[ttk.Button] = []
        self._apply_style()
        self._build_widgets()

    def _apply_style(self) -> None:
        """Настраивает нативную тему Windows и аккуратную Fluent-палитру."""
        style = ttk.Style(self)
        theme = choose_theme(style.theme_names())
        if theme in style.theme_names():
            style.theme_use(theme)
        families = tkfont.families(self)
        body = choose_font(families, BODY_FONT_CANDIDATES)
        display = choose_font(families, DISPLAY_FONT_CANDIDATES)
        mono = choose_font(families, MONO_FONT_CANDIDATES)
        self.font_family = body
        self.display_font = display
        self.mono_font = mono
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            try:
                tkfont.nametofont(name).configure(family=body, size=10)
            except tk.TclError:
                continue
        self.option_add("*Font", (body, 10))
        self.option_add("*TCombobox*Listbox.font", (body, 10))
        self.configure(background=COLORS["bg"])
        style.configure(".", font=(body, 10), foreground=COLORS["ink"])
        style.configure("App.TFrame", background=COLORS["bg"])
        style.configure("Header.TFrame", background=COLORS["bg"])
        style.configure("Card.TFrame", background=COLORS["card"])
        style.configure("TFrame", background=COLORS["bg"])
        style.configure("TLabel", background=COLORS["bg"], foreground=COLORS["ink"])
        style.configure(
            "Field.TLabel",
            background=COLORS["card"],
            foreground=COLORS["ink"],
            padding=(0, 2),
        )
        style.configure(
            "Muted.TLabel", background=COLORS["bg"], foreground=COLORS["muted"]
        )
        style.configure(
            "Hint.TLabel",
            background=COLORS["card"],
            foreground=COLORS["muted"],
            font=(body, 9),
        )
        style.configure(
            "HeaderHint.TLabel",
            background=COLORS["bg"],
            foreground=COLORS["muted"],
            font=(body, 9),
        )
        style.configure(
            "Status.TLabel",
            background=COLORS["bg"],
            foreground=COLORS["muted"],
            font=(body, 9),
            padding=(2, 4),
        )
        style.configure(
            "Title.TLabel",
            background=COLORS["bg"],
            font=(display, 20, "bold"),
            foreground=COLORS["ink"],
        )
        style.configure(
            "Section.TLabel",
            background=COLORS["bg"],
            font=(display, 11, "bold"),
            foreground=COLORS["ink"],
        )
        style.configure("TButton", padding=(10, 5), font=(body, 10))
        style.configure(
            "Accent.TButton",
            background=COLORS["accent"],
            foreground="#ffffff",
            font=(body, 10, "bold"),
            padding=(14, 6),
        )
        style.map(
            "Accent.TButton",
            background=[
                ("active", COLORS["accent_hover"]),
                ("pressed", COLORS["accent_pressed"]),
                ("disabled", COLORS["line"]),
            ],
            foreground=[("disabled", COLORS["muted"])],
        )
        style.configure("Toolbar.TButton", padding=(8, 4), font=(body, 9))
        style.configure(
            "Fluent.Horizontal.TProgressbar",
            troughcolor=COLORS["line"],
            background=COLORS["accent"],
            borderwidth=0,
            thickness=8,
        )
        style.configure("TEntry", padding=(6, 4))
        style.configure("TCombobox", padding=(6, 4))
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", COLORS["card"])],
            selectbackground=[("readonly", COLORS["card"])],
            selectforeground=[("readonly", COLORS["ink"])],
        )
        style.configure(
            "TCheckbutton",
            background=COLORS["card"],
            foreground=COLORS["ink"],
            font=(body, 10),
            padding=(0, 4),
        )
        style.configure(
            "TNotebook", background=COLORS["bg"], borderwidth=0, tabmargins=(0, 0, 0, 0)
        )
        style.configure("TNotebook.Tab", padding=(16, 8), font=(body, 10))
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLORS["card"]), ("active", COLORS["hover"])],
            foreground=[("selected", COLORS["accent"]), ("active", COLORS["ink"])],
        )
        for name in ("TLabelframe", "Card.TLabelframe"):
            style.configure(
                name,
                background=COLORS["card"],
                bordercolor=COLORS["line"],
                relief="solid",
                borderwidth=1,
            )
        for name in ("TLabelframe.Label", "Card.TLabelframe.Label"):
            style.configure(
                name,
                background=COLORS["card"],
                foreground=COLORS["ink"],
                font=(display, 10, "bold"),
            )
        style.configure("TSeparator", background=COLORS["line"])
        style.configure(
            "Treeview",
            rowheight=28,
            background=COLORS["card"],
            fieldbackground=COLORS["card"],
            foreground=COLORS["ink"],
            borderwidth=0,
        )
        style.map(
            "Treeview",
            background=[("selected", COLORS["accent_soft"])],
            foreground=[("selected", COLORS["ink"])],
        )
        style.configure(
            "Treeview.Heading",
            font=(body, 9, "bold"),
            background=COLORS["bg"],
            foreground=COLORS["muted"],
            padding=(8, 6),
            relief="flat",
        )
        style.map("Treeview.Heading", background=[("active", COLORS["hover"])])

    def _add_field(
        self,
        parent: ttk.Frame,
        label: str,
        widget: tk.Widget,
        row: int,
        column: int,
    ) -> None:
        """Размещает подпись и поле в сетке параметров."""
        label_widget = ttk.Label(parent, text=label, style="Field.TLabel")
        label_widget.grid(
            row=row, column=column * 2, sticky=tk.W, padx=(0, 8), pady=(2, 0)
        )
        widget.grid(
            row=row, column=column * 2 + 1, sticky=tk.EW, padx=(0, 14), pady=(2, 4)
        )
        parent.columnconfigure(column * 2 + 1, weight=1)
        hint = FIELD_HINTS.get(label)
        if hint:
            _bind_tooltip(label_widget, hint)
            _bind_tooltip_tree(widget, hint)

    def _date_spinbox(self, parent: ttk.Frame) -> ttk.Frame:
        """Создаёт поле даты с кнопками и прокруткой на один день."""
        frame = ttk.Frame(parent, style="Card.TFrame")
        entry = ttk.Entry(frame, textvariable=self.ml_as_of_var, width=14)
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        def shift(days: int) -> None:
            """Сдвигает дату и сообщает об ошибке формата."""
            try:
                self.ml_as_of_var.set(shift_slice_text(self.ml_as_of_var.get(), days))
            except ValueError as exc:
                messagebox.showerror("ML-as-of", str(exc))

        def wheel(event: tk.Event) -> str:
            """Обрабатывает колесо мыши и тачпада."""
            delta = -1 if event.delta < 0 or getattr(event, "num", None) == 5 else 1
            shift(delta)
            return "break"

        def key(days: int) -> str:
            """Обрабатывает стрелки клавиатуры."""
            shift(days)
            return "break"

        up = ttk.Button(
            frame,
            text="▲",
            width=2,
            style="Toolbar.TButton",
            command=lambda: shift(1),
        )
        down = ttk.Button(
            frame,
            text="▼",
            width=2,
            style="Toolbar.TButton",
            command=lambda: shift(-1),
        )
        up.pack(side=tk.RIGHT)
        down.pack(side=tk.RIGHT)
        for widget in (frame, entry, up, down):
            widget.bind("<MouseWheel>", wheel)
            widget.bind("<Button-4>", wheel)
            widget.bind("<Button-5>", wheel)
        entry.bind("<Up>", lambda _event: key(1))
        entry.bind("<Down>", lambda _event: key(-1))
        return frame

    def _section(self, parent: ttk.Frame, title: str) -> ttk.LabelFrame:
        """Создаёт карточку этапа с одинаковыми колонками."""
        frame = ttk.LabelFrame(
            parent, text=title, padding=(12, 10, 12, 12), style="Card.TLabelframe"
        )
        frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        for column in (1, 3, 5):
            frame.columnconfigure(column, weight=1)
        return frame

    def _hint(
        self,
        parent: ttk.Frame,
        text: str,
        row: int,
        *,
        column: int = 0,
        columnspan: int = 6,
    ) -> None:
        """Добавляет пояснение под группой полей."""
        ttk.Label(
            parent,
            text=text,
            style="Hint.TLabel",
            wraplength=780,
        ).grid(
            row=row,
            column=column,
            columnspan=columnspan,
            sticky=tk.W,
            pady=(2, 4),
        )

    def _action_button(
        self,
        parent: ttk.Frame,
        text: str,
        command: Callable[[], Any],
        *,
        accent: bool = False,
    ) -> ttk.Button:
        """Создаёт кнопку действия и запоминает её для busy-состояния."""
        button = ttk.Button(
            parent,
            text=text,
            command=command,
            style="Accent.TButton" if accent else "TButton",
        )
        button.pack(side=tk.LEFT, padx=(0, 6), pady=2)
        self._buttons.append(button)
        return button

    def _create_progress_ring(self, parent: ttk.Frame, key: str) -> None:
        """Создаёт компактный круговой индикатор прогресса справа от кнопок."""
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.pack(side=tk.RIGHT, padx=(12, 0))
        canvas = tk.Canvas(
            frame,
            width=54,
            height=54,
            background=COLORS["card"],
            highlightthickness=0,
            borderwidth=0,
        )
        canvas.pack()
        label = ttk.Label(
            frame,
            text="ожидание",
            style="Hint.TLabel",
            anchor=tk.CENTER,
            justify=tk.CENTER,
            wraplength=96,
        )
        label.pack()
        self._progress_rings[key] = {
            "canvas": canvas,
            "label": label,
            "value": 0.0,
            "tone": COLORS["accent"],
        }
        self._draw_progress_ring(key)

    def _draw_progress_ring(self, key: str) -> None:
        """Рисует кольцо прогресса без перекрытия соседних виджетов."""
        rings = self.__dict__.get("_progress_rings", {})
        ring = rings.get(key)
        if not isinstance(ring, dict):
            return
        canvas = ring.get("canvas")
        if canvas is None:
            return
        try:
            canvas.delete("all")
        except tk.TclError:
            return
        size = 54
        pad = 6
        box = (pad, pad, size - pad, size - pad)
        width = 6
        canvas.create_oval(*box, outline=COLORS["line"], width=width)
        try:
            value = max(0.0, min(100.0, float(ring.get("value", 0.0))))
        except (TypeError, ValueError):
            value = 0.0
        tone = str(ring.get("tone") or COLORS["accent"])
        if value > 0:
            extent = -359.9 if value >= 100 else -(value / 100.0) * 360.0
            canvas.create_arc(
                *box,
                start=90,
                extent=extent,
                style=tk.ARC,
                outline=tone,
                width=width,
            )
        font = (getattr(self, "font_family", "Segoe UI"), 9, "bold")
        canvas.create_text(
            size / 2,
            size / 2,
            text=f"{int(round(value))}%",
            fill=COLORS["ink"],
            font=font,
        )

    def _set_ring_progress(
        self,
        key: str,
        percent: Any,
        message: str = "",
        *,
        tone: str | None = None,
    ) -> None:
        """Обновляет круговой индикатор этапа в главном потоке."""
        rings = self.__dict__.get("_progress_rings", {})
        ring = rings.get(key)
        if not isinstance(ring, dict):
            return
        try:
            value = max(0.0, min(100.0, float(percent)))
        except (TypeError, ValueError):
            value = 0.0
        ring["value"] = value
        if tone is None:
            tone = COLORS["pass"] if value >= 100 else COLORS["accent"]
        ring["tone"] = tone
        label = ring.get("label")
        if label is not None:
            text = str(message or "").strip()
            if len(text) > 24:
                text = text[:21] + "..."
            try:
                label.configure(text=text or f"{int(round(value))}%")
            except tk.TclError:
                pass
        self._draw_progress_ring(key)

    def _build_widgets(self) -> None:
        """Собирает этапы работы, журнал и строку статуса."""
        main = ttk.Frame(self, padding=(16, 14, 16, 12), style="App.TFrame")
        main.pack(fill=tk.BOTH, expand=True)
        header = ttk.Frame(main, style="Header.TFrame")
        header.pack(fill=tk.X)
        title_block = ttk.Frame(header, style="Header.TFrame")
        title_block.pack(side=tk.LEFT)
        ttk.Label(
            title_block,
            text=self.settings["gui"]["title"],
            style="Title.TLabel",
        ).pack(anchor=tk.W)
        ttk.Label(
            title_block,
            text="Данные → прогноз → план → ML",
            style="Muted.TLabel",
        ).pack(anchor=tk.W, pady=(1, 0))
        self.full_cycle_button = ttk.Button(
            header,
            text="Полный цикл",
            style="Accent.TButton",
            command=self._run_full_cycle,
        )
        self.full_cycle_button.pack(side=tk.RIGHT)
        self._buttons.append(self.full_cycle_button)
        ttk.Label(
            header, textvariable=self.busy_var, style="HeaderHint.TLabel"
        ).pack(side=tk.RIGHT, padx=(0, 12))
        ttk.Separator(main, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(10, 0))

        defaults = self.settings["defaults"]
        self.input_var = tk.StringVar(value=self.settings["paths"]["input"])
        self.sheet_var = tk.StringVar(value=defaults.get("sheet", ""))
        self.weeks_var = tk.StringVar(value=str(defaults["weeks"]))
        label = dashboard_view.parameter_label
        self.metric_var = tk.StringVar(value=label("metric", defaults["metric"]))
        self.exclude_promo_var = tk.BooleanVar(
            value=bool(defaults.get("exclude_promo", False))
        )
        self.method_var = tk.StringVar(value=label("method", defaults["method"]))
        self.period_var = tk.StringVar(value=label("period", defaults["period"]))
        self.horizon_var = tk.StringVar(value=label("horizon", defaults["horizon"]))
        self.level_var = tk.StringVar(
            value=dashboard_view.parameter_csv("level", defaults["level"])
        )
        self.version_var = tk.StringVar(value="")
        self.from_var = tk.StringVar(
            value=label("horizon", defaults["from_horizon"])
        )
        self.to_var = tk.StringVar(value=label("horizon", defaults["to_horizon"]))
        self.disagg_var = tk.StringVar(
            value=label("disagg_method", defaults["disaggregate_method"])
        )
        self.checks_var = tk.StringVar(
            value=dashboard_view.parameter_csv("check", defaults["checks"])
        )
        self.export_format_var = tk.StringVar(
            value=label("export_format", defaults["export_format"])
        )
        self.ml_input_var = tk.StringVar(value=defaults.get("ml_input", ""))
        self.ml_config_var = tk.StringVar(
            value=defaults.get("ml_config", "configs/model.yaml")
        )
        self.ml_metric_var = tk.StringVar(
            value=label("metric", defaults.get("ml_metric", "units"))
        )
        self.ml_horizon_var = tk.StringVar(
            value=label("horizon", defaults.get("ml_horizon", "6w"))
        )
        self.ml_level_var = tk.StringVar(
            value=dashboard_view.parameter_csv(
                "ml_level", defaults.get("ml_level", "sku,client,delivery_point")
            )
        )
        self.ml_run_id_var = tk.StringVar(value=defaults.get("ml_run_id", ""))
        self.ml_output_var = tk.StringVar(value=defaults.get("ml_output", ""))
        self.ml_as_of_var = tk.StringVar(value=defaults.get("ml_as_of", ""))
        self.ml_seed_var = tk.StringVar(value=str(defaults.get("ml_seed", 42)))
        self.ml_segments_var = tk.StringVar(
            value=dashboard_view.parameter_csv(
                "segment", defaults.get("ml_segments", "client,category,region")
            )
        )
        self.ml_checks_var = tk.StringVar(
            value=dashboard_view.parameter_csv(
                "ml_check",
                defaults.get("ml_checks", "point-in-time,group-overlap,post-hoc"),
            )
        )
        self.ml_promo_mode_var = tk.StringVar(
            value=label("ml_promo_mode", defaults.get("ml_promo_mode", "separate_models"))
        )
        self.ml_promo_profile_var = tk.StringVar(
            value=label("ml_promo_profile", defaults.get("ml_promo_profile", "historical"))
        )
        self.ml_promo_window_var = tk.StringVar(
            value=str(defaults.get("ml_promo_window_days", 56))
        )

        paned = ttk.Panedwindow(main, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        self.main_notebook = ttk.Notebook(paned)
        paned.add(self.main_notebook, weight=3)
        self._build_data_tab()
        self._build_forecast_tab()
        self._build_plan_tab()
        self._build_ml_tab()
        self._build_log_panel(paned)

    def _build_data_tab(self) -> None:
        """Создаёт вкладку источника данных и базовых расчётов."""
        tab = ttk.Frame(self.main_notebook, padding=14, style="App.TFrame")
        self.main_notebook.add(tab, text=MAIN_TABS[0])
        card = self._section(tab, "Источник и подготовка")
        self._add_field(
            card,
            "Файл факта",
            ttk.Entry(card, textvariable=self.input_var),
            0,
            0,
        )
        self._add_field(
            card,
            "Лист XLSX",
            ttk.Entry(card, textvariable=self.sheet_var),
            0,
            1,
        )
        ttk.Button(card, text="Обзор", command=self._browse_input).grid(
            row=0, column=4, sticky=tk.W, padx=(0, 8)
        )
        self._add_field(
            card,
            "Недель истории",
            ttk.Entry(card, textvariable=self.weeks_var),
            1,
            0,
        )
        self._add_field(
            card,
            "Метрика",
            ttk.Combobox(
                card,
                textvariable=self.metric_var,
                values=[
                    dashboard_view.parameter_label("metric", value)
                    for value in self.settings["metric_aliases"]
                ],
                state="readonly",
            ),
            1,
            1,
        )
        self._add_field(
            card,
            "Метод сезонности",
            ttk.Combobox(
                card,
                textvariable=self.method_var,
                values=[
                    dashboard_view.parameter_label(
                        "method", self.settings["seasonality"]["method"]
                    )
                ],
                state="readonly",
            ),
            2,
            0,
        )
        self._add_field(
            card,
            "Период",
            ttk.Combobox(
                card,
                textvariable=self.period_var,
                values=[
                    dashboard_view.parameter_label(
                        "period", self.settings["seasonality"]["period"]
                    )
                ],
                state="readonly",
            ),
            2,
            1,
        )
        promo = ttk.Checkbutton(
            card, text="Исключить промо", variable=self.exclude_promo_var
        )
        promo.grid(row=3, column=0, columnspan=3, sticky=tk.W, pady=(4, 0))
        _bind_tooltip(promo, FIELD_HINTS["Исключить промо"])
        self._hint(
            card,
            "CSV, TXT или XLSX. Для XLSX можно указать лист; пустое поле — лист по умолчанию.",
            4,
        )
        actions = ttk.Frame(card, style="Card.TFrame")
        actions.grid(row=5, column=0, columnspan=6, sticky=tk.EW, pady=(8, 0))
        self._action_button(
            actions, "Ингест", lambda: self._run_command("ingest")
        )
        self._action_button(
            actions, "Базовая линия", lambda: self._run_command("baseline")
        )
        self._action_button(
            actions, "Сезонность", lambda: self._run_command("season")
        )
        self._create_progress_ring(actions, "data")

    def _build_forecast_tab(self) -> None:
        """Создаёт вкладку прогноза и проверки результата."""
        tab = ttk.Frame(self.main_notebook, padding=14, style="App.TFrame")
        self.main_notebook.add(tab, text=MAIN_TABS[1])
        card = self._section(tab, "Прогноз и проверка")
        self._add_field(
            card,
            "Горизонт",
            ttk.Combobox(
                card,
                textvariable=self.horizon_var,
                values=[
                    dashboard_view.parameter_label("horizon", value)
                    for value in self.settings["horizons"]["implemented"]
                ],
                state="readonly",
            ),
            0,
            0,
        )
        self._add_field(
            card,
            "Уровень",
            ttk.Entry(card, textvariable=self.level_var),
            0,
            1,
        )
        self._add_field(
            card,
            "Версия",
            ttk.Entry(card, textvariable=self.version_var),
            1,
            0,
        )
        self._add_field(
            card,
            "Проверки",
            ttk.Entry(card, textvariable=self.checks_var),
            1,
            1,
        )
        self._hint(
            card,
            "Версия заполняется после прогноза. Проверки перечисляются через запятую.",
            2,
        )
        actions = ttk.Frame(card, style="Card.TFrame")
        actions.grid(row=3, column=0, columnspan=6, sticky=tk.EW, pady=(8, 0))
        self._action_button(
            actions,
            "Построить прогноз",
            lambda: self._run_command("forecast"),
            accent=True,
        )
        self._action_button(
            actions, "Валидация", lambda: self._run_command("validate")
        )
        self._create_progress_ring(actions, "forecast")

    def _build_plan_tab(self) -> None:
        """Создаёт вкладку дезагрегации и экспорта плана."""
        tab = ttk.Frame(self.main_notebook, padding=14, style="App.TFrame")
        self.main_notebook.add(tab, text=MAIN_TABS[2])
        card = self._section(tab, "План и выгрузка")
        self._add_field(
            card,
            "Из горизонта",
            ttk.Combobox(
                card,
                textvariable=self.from_var,
                values=[
                    dashboard_view.parameter_label("horizon", value)
                    for value in self.settings["horizons"]["implemented"]
                ],
                state="readonly",
            ),
            0,
            0,
        )
        self._add_field(
            card,
            "В горизонт",
            ttk.Combobox(
                card,
                textvariable=self.to_var,
                values=[
                    dashboard_view.parameter_label("horizon", value)
                    for value in self.settings["horizons"]["implemented"]
                ],
                state="readonly",
            ),
            0,
            1,
        )
        self._add_field(
            card,
            "Метод дезагрегации",
            ttk.Combobox(
                card,
                textvariable=self.disagg_var,
                values=[
                    dashboard_view.parameter_label(
                        "disagg_method", self.settings["disaggregate"]["method"]
                    ),
                    dashboard_view.parameter_label(
                        "disagg_method", self.settings["disaggregate"]["fallback"]
                    ),
                ],
                state="readonly",
            ),
            1,
            0,
        )
        self._add_field(
            card,
            "Формат экспорта",
            ttk.Combobox(
                card,
                textvariable=self.export_format_var,
                values=[
                    dashboard_view.parameter_label(
                        "export_format", self.settings["defaults"]["export_format"]
                    )
                ],
                state="readonly",
            ),
            1,
            1,
        )
        self._hint(
            card,
            "Версия для экспорта берётся из вкладки «Прогноз».",
            2,
        )
        actions = ttk.Frame(card, style="Card.TFrame")
        actions.grid(row=3, column=0, columnspan=6, sticky=tk.EW, pady=(8, 0))
        self._action_button(
            actions, "Дезагрегация", lambda: self._run_command("disaggregate")
        )
        self._action_button(actions, "Экспорт", lambda: self._run_command("export"))
        self._create_progress_ring(actions, "plan")

    def _build_ml_tab(self) -> None:
        """Создаёт вкладку ML-параметров и действий."""
        tab = ttk.Frame(self.main_notebook, padding=14, style="App.TFrame")
        self.main_notebook.add(tab, text=MAIN_TABS[3])
        card = self._section(tab, "ML-параметры")
        fields = (
            ("ML-файл", ttk.Entry(card, textvariable=self.ml_input_var)),
            (
                "ML-метрика",
                ttk.Combobox(
                    card,
                    textvariable=self.ml_metric_var,
                    values=[
                        dashboard_view.parameter_label("metric", value)
                        for value in ("units", "kg", "amount")
                    ],
                    state="readonly",
                ),
            ),
            (
                "ML-горизонт",
                ttk.Combobox(
                    card,
                    textvariable=self.ml_horizon_var,
                    values=[
                        dashboard_view.parameter_label("horizon", value)
                        for value in ("1w", "3w", "6w")
                    ],
                    state="readonly",
                ),
            ),
            ("ML-уровень", ttk.Entry(card, textvariable=self.ml_level_var)),
            ("ML-run ID", ttk.Entry(card, textvariable=self.ml_run_id_var)),
            ("ML-output", ttk.Entry(card, textvariable=self.ml_output_var)),
            ("ML-срез (as-of)", self._date_spinbox(card)),
            ("ML-seed", ttk.Entry(card, textvariable=self.ml_seed_var)),
            ("ML-сегменты", ttk.Entry(card, textvariable=self.ml_segments_var)),
            ("ML-проверки", ttk.Entry(card, textvariable=self.ml_checks_var)),
            ("ML-конфиг", ttk.Entry(card, textvariable=self.ml_config_var)),
            (
                "Режим промо",
                ttk.Combobox(
                    card,
                    textvariable=self.ml_promo_mode_var,
                    values=[
                        dashboard_view.parameter_label("ml_promo_mode", value)
                        for value in ("legacy", "separate_models")
                    ],
                    state="readonly",
                ),
            ),
            (
                "Источник промо-профиля",
                ttk.Combobox(
                    card,
                    textvariable=self.ml_promo_profile_var,
                    values=[
                        dashboard_view.parameter_label("ml_promo_profile", value)
                        for value in ("historical", "zero", "none")
                    ],
                    state="readonly",
                ),
            ),
            ("Окно профиля, дней", ttk.Entry(card, textvariable=self.ml_promo_window_var)),
        )
        for index, (label, widget) in enumerate(fields):
            self._add_field(card, label, widget, index // 3, index % 3)
        promo_switch = ttk.Frame(card, style="Card.TFrame")
        promo_switch.grid(row=5, column=0, columnspan=6, sticky=tk.W, pady=(6, 0))
        for label, mode in (
            ("Без промо", "legacy"),
            ("С промо D1", "separate_models"),
        ):
            button = ttk.Button(
                promo_switch,
                text=label,
                command=lambda value=mode: self._set_ml_promo_preset(value),
            )
            button.pack(side=tk.LEFT, padx=(0, 6))
            _bind_tooltip(button, ML_BUTTON_HINTS[label])
            self._buttons.append(button)
        self._hint(
            card,
            "Пустой run ID означает последний запуск. Дата среза: ГГГГ-ММ-ДД или ДД.ММ.ГГГГ; "
            "колесо и стрелки меняют день. Для ML-признаков дата обязательна, "
            "для обучения и прогноза пустое поле берёт значение из конфига. "
            "Окно профиля промо — последние N календарных дней истории до среза (дефолт 56).",
            6,
        )
        progress_row = ttk.Frame(card, style="Card.TFrame")
        progress_row.grid(row=7, column=0, columnspan=6, sticky=tk.EW, pady=(10, 0))
        ttk.Label(
            progress_row,
            textvariable=self.progress_text_var,
            style="Hint.TLabel",
        ).pack(side=tk.LEFT)
        self.ml_progress = ttk.Progressbar(
            progress_row,
            variable=self.progress_var,
            maximum=100,
            mode="determinate",
            style="Fluent.Horizontal.TProgressbar",
        )
        self.ml_progress.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(12, 0))
        actions = ttk.Frame(card, style="Card.TFrame")
        actions.grid(row=8, column=0, columnspan=6, sticky=tk.EW, pady=(8, 0))
        items: list[tuple[str, Callable[[], Any], bool]] = [
            ("Обзор ML", self._browse_ml_input, False)
        ]
        items.extend(
            (label, lambda command=name: self._run_ml_command(command), False)
            for name, label in ML_COMMANDS
        )
        items.append(("Дашборд", self._open_dashboard, True))
        for index, (label, command, accent) in enumerate(items):
            button = ttk.Button(
                actions,
                text=label,
                command=command,
                style="Accent.TButton" if accent else "TButton",
            )
            button.grid(
                row=index // 4,
                column=index % 4,
                sticky=tk.EW,
                padx=(0, 6),
                pady=2,
            )
            button_hint = ML_BUTTON_HINTS.get(label)
            if button_hint:
                _bind_tooltip(button, button_hint)
            self._buttons.append(button)
        for column in range(4):
            actions.columnconfigure(column, weight=1)

    def _build_log_panel(self, parent: ttk.Panedwindow) -> None:
        """Создаёт нижнюю панель журнала и строку статуса."""
        frame = ttk.Frame(parent, padding=(0, 10, 0, 0), style="App.TFrame")
        parent.add(frame, weight=2)
        header = ttk.Frame(frame, style="App.TFrame")
        header.pack(fill=tk.X)
        ttk.Label(header, text="Журнал", style="Section.TLabel").pack(side=tk.LEFT)
        ttk.Button(
            header,
            text="Очистить",
            style="Toolbar.TButton",
            command=self._clear_log,
        ).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(
            header,
            text="Копировать",
            style="Toolbar.TButton",
            command=self._copy_log,
        ).pack(side=tk.RIGHT)
        ttk.Separator(frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(6, 0))
        holder = ttk.Frame(frame)
        holder.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)
        self.log = tk.Text(
            holder,
            wrap=tk.NONE,
            height=9,
            undo=False,
            padx=10,
            pady=8,
            font=(self.mono_font, 9),
            background=COLORS["log"],
            foreground=COLORS["ink"],
            insertbackground=COLORS["accent"],
            selectbackground=COLORS["accent_soft"],
            selectforeground=COLORS["ink"],
            relief=tk.FLAT,
            borderwidth=0,
            highlightthickness=1,
            highlightbackground=COLORS["line"],
            highlightcolor=COLORS["accent"],
            spacing1=1,
            spacing3=2,
        )
        vertical = ttk.Scrollbar(holder, orient=tk.VERTICAL, command=self.log.yview)
        horizontal = ttk.Scrollbar(
            holder, orient=tk.HORIZONTAL, command=self.log.xview
        )
        self.log.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.log.grid(row=0, column=0, sticky=tk.NSEW)
        vertical.grid(row=0, column=1, sticky=tk.NS)
        horizontal.grid(row=1, column=0, sticky=tk.EW)
        self.log.tag_configure(
            "title", foreground=COLORS["accent"], font=(self.mono_font, 9, "bold")
        )
        self.log.tag_configure("success", foreground=COLORS["pass"])
        self.log.tag_configure("warning", foreground=COLORS["pending"])
        self.log.tag_configure("error", foreground=COLORS["fail"])
        ttk.Separator(frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(8, 0))
        ttk.Label(
            frame,
            textvariable=self.status_var,
            style="Status.TLabel",
            anchor=tk.W,
        ).pack(fill=tk.X)

    def _browse_input(self) -> None:
        """Выбирает файл факта; в сборке оставляет абсолютный путь пользователя."""
        selected = filedialog.askopenfilename(
            filetypes=[("Данные продаж", "*.csv *.txt *.xlsx *.xlsm"), ("Все файлы", "*.*")]
        )
        if not selected:
            return
        if is_frozen():
            self.input_var.set(selected)
            return
        try:
            relative = Path(selected).resolve().relative_to(ROOT).as_posix()
        except ValueError:
            relative = selected
        self.input_var.set(relative)

    def _browse_ml_input(self) -> None:
        """Выбирает CSV/XLSX/Parquet для ML-команд."""
        selected = filedialog.askopenfilename(
            filetypes=[
                ("Данные продаж", "*.csv *.txt *.xlsx *.xlsm *.parquet"),
                ("Все файлы", "*.*"),
            ]
        )
        if not selected:
            return
        if is_frozen():
            self.ml_input_var.set(selected)
            return
        try:
            relative = Path(selected).resolve().relative_to(ROOT).as_posix()
        except ValueError:
            relative = selected
        self.ml_input_var.set(relative)

    def _collect_params(self) -> dict[str, Any]:
        """Собирает параметры из полей и проверяет числовой ввод."""
        try:
            weeks = int(self.weeks_var.get().strip())
        except ValueError as exc:
            raise ValueError("Недель истории должно быть целым числом") from exc
        version = self.version_var.get().strip()
        canonical = dashboard_view.canonical_parameter
        return {
            "input": self.input_var.get().strip(),
            "sheet": self.sheet_var.get().strip() or None,
            "weeks": weeks,
            "exclude_promo": bool(self.exclude_promo_var.get()),
            "metric": canonical("metric", self.metric_var.get()),
            "method": canonical("method", self.method_var.get()),
            "period": canonical("period", self.period_var.get()),
            "horizon": canonical("horizon", self.horizon_var.get()),
            "level": dashboard_view.canonical_csv("level", self.level_var.get()),
            "version_id": version or None,
            "from_horizon": canonical("horizon", self.from_var.get()),
            "to_horizon": canonical("horizon", self.to_var.get()),
            "disaggregate_method": canonical(
                "disagg_method", self.disagg_var.get()
            ),
            "checks": dashboard_view.canonical_csv("check", self.checks_var.get()),
            "export_format": canonical(
                "export_format", self.export_format_var.get()
            ),
        }

    def _set_ml_promo_preset(self, mode: str) -> None:
        """Переключает режим промо и профиль, не запуская ML-команду."""
        canonical_mode = dashboard_view.canonical_parameter("ml_promo_mode", mode)
        profile = "historical" if canonical_mode == "separate_models" else "none"
        self.ml_promo_mode_var.set(
            dashboard_view.parameter_label("ml_promo_mode", canonical_mode)
        )
        self.ml_promo_profile_var.set(
            dashboard_view.parameter_label("ml_promo_profile", profile)
        )

    def _collect_ml_params(self) -> dict[str, Any]:
        """Собирает параметры ML-команд и проверяет числовой seed."""
        try:
            seed = int(self.ml_seed_var.get().strip())
        except ValueError as exc:
            raise ValueError("ML-seed должен быть целым числом") from exc

        def value(variable: tk.StringVar) -> str | None:
            """Возвращает обрезанное значение или None для пустого поля."""
            text = variable.get().strip()
            return text or None

        canonical = dashboard_view.canonical_parameter
        metric = value(self.ml_metric_var)
        promo_window_var = self.__dict__.get("ml_promo_window_var")
        promo_window = value(promo_window_var) if promo_window_var is not None else "56"
        try:
            promo_window_days = int(promo_window) if promo_window else 56
        except ValueError as exc:
            raise ValueError("Окно профиля промо должно быть целым числом") from exc
        if promo_window_days < 7:
            raise ValueError("Окно профиля промо должно быть не меньше 7 дней")
        promo_mode_var = self.__dict__.get("ml_promo_mode_var")
        promo_profile_var = self.__dict__.get("ml_promo_profile_var")
        promo_mode = value(promo_mode_var) if promo_mode_var is not None else None
        promo_profile = (
            value(promo_profile_var) if promo_profile_var is not None else None
        )
        return {
            "config_path": value(self.ml_config_var) or "configs/model.yaml",
            "input_path": value(self.ml_input_var),
            "metric": canonical("metric", metric) if metric else None,
            "horizon": canonical(
                "horizon", value(self.ml_horizon_var) or "6w"
            ),
            "level": dashboard_view.canonical_csv("ml_level", self.ml_level_var.get())
            or None,
            "run_id": value(self.ml_run_id_var),
            "output": value(self.ml_output_var),
            "as_of": normalize_slice_text(self.ml_as_of_var.get()),
            "seed": seed,
            "segments": dashboard_view.canonical_csv(
                "segment", self.ml_segments_var.get()
            )
            or None,
            "checks": dashboard_view.canonical_csv(
                "ml_check", self.ml_checks_var.get()
            )
            or None,
            "overrides": {
                "promo_mode": canonical(
                    "ml_promo_mode", promo_mode or "separate_models"
                ),
                "promo_profile_source": canonical(
                    "ml_promo_profile", promo_profile or "historical"
                ),
                "promo_profile_window_days": promo_window_days,
            },
        }

    def _append_log(self, text: str, tag: str | None = None) -> None:
        """Добавляет текст в лог и прокручивает к концу."""
        self.log.insert(tk.END, text, tag or ())
        self.log.see(tk.END)

    def _copy_log(self) -> None:
        """Копирует журнал в системный буфер обмена."""
        text = self.log.get("1.0", tk.END).strip()
        if not text:
            self.status_var.set("Журнал пуст")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.status_var.set("Журнал скопирован")

    def _clear_log(self) -> None:
        """Очищает лог результатов."""
        self.log.delete("1.0", tk.END)
        self.status_var.set("Готово")

    def _log_error(self, exc: Exception) -> None:
        """Показывает ошибку в диалоге и дублирует её в лог."""
        self._append_log(f"ОШИБКА: {exc}\n", "error")
        messagebox.showerror("Ошибка данных", str(exc))
        self.status_var.set("Ошибка")

    def _set_busy(self, busy: bool) -> None:
        """Блокирует действия и показывает состояние выполнения."""
        busy_var = self.__dict__.get("busy_var")
        if busy_var is not None:
            busy_var.set("Выполняется..." if busy else "")
        if self.__dict__.get("tk") is not None:
            try:
                self.configure(cursor="watch" if busy else "")
            except tk.TclError:
                pass
        for button in self.__dict__.get("_buttons", []):
            try:
                button.state(["disabled"] if busy else ["!disabled"])
            except tk.TclError:
                pass
        if busy:
            self.update_idletasks()

    def _set_progress(self, percent: Any, message: str) -> None:
        """Обновляет прогресс ML-операции в главном потоке Tkinter."""
        variable = self.__dict__.get("progress_var")
        if variable is not None:
            try:
                variable.set(max(0.0, min(100.0, float(percent))))
            except (TypeError, ValueError, tk.TclError):
                pass
        text = self.__dict__.get("progress_text_var")
        if text is not None:
            try:
                text.set(str(message))
            except tk.TclError:
                pass

    def _queue_progress(self, percent: int, message: str) -> None:
        """Передаёт событие прогресса из рабочего потока в очередь GUI."""
        events = self.__dict__.get("_ml_queue")
        if events is not None:
            events.put(("progress", (percent, message)))

    def _start_ml_job(
        self,
        name: str,
        title: str,
        action: Callable[[ProgressCallback], Any],
    ) -> None:
        """Запускает ML-операцию в фоновом потоке и следит за очередью событий."""
        if self.__dict__.get("_ml_queue") is not None:
            return
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._ml_queue = events
        self.status_var.set("Выполняется...")
        self._set_progress(0, f"{title}: запуск")
        self._set_busy(True)

        def worker() -> None:
            """Выполняет workflow-функцию вне главного потока Tkinter."""
            try:
                result = action(self._queue_progress)
            except Exception as exc:
                events.put(("error", exc))
            else:
                events.put(("done", result))

        threading.Thread(target=worker, name=f"ml-{name}", daemon=True).start()
        self._poll_ml_job(name, title)

    def _poll_ml_job(self, name: str, title: str) -> None:
        """Обрабатывает накопленные события ML-задачи в главном потоке."""
        events = self.__dict__.get("_ml_queue")
        if events is None:
            return
        try:
            while True:
                kind, payload = events.get_nowait()
                if kind == "progress":
                    percent, message = payload
                    self._set_progress(percent, str(message))
                elif kind == "done":
                    self._finish_ml_job(name, title, payload)
                    return
                elif kind == "error":
                    self._fail_ml_job(payload)
                    return
        except queue.Empty:
            pass
        try:
            self._ml_poll_id = self.after(
                80, lambda: self._poll_ml_job(name, title)
            )
        except tk.TclError:
            pass

    def _finish_ml_job(self, name: str, title: str, result: Any) -> None:
        """Показывает результат ML-операции и снимает busy-состояние."""
        self._set_progress(100, f"{title}: готово")
        items = result if isinstance(result, list) else [result]
        for item in items:
            self._append_log(format_result(item) + "\n")
        if name in {"ml-train", "ml-ets"} and isinstance(result, dict) and result.get("run_id"):
            self.ml_run_id_var.set(str(result["run_id"]))
        self.status_var.set("Готово")
        self._end_ml_job()

    def _fail_ml_job(self, exc: Exception) -> None:
        """Показывает ошибку фоновой ML-операции и снимает busy-состояние."""
        self._set_progress(0, "ML-прогресс: ошибка")
        self._log_error(exc)
        self._end_ml_job()

    def _end_ml_job(self) -> None:
        """Очищает состояние фоновой ML-задачи и разблокирует кнопки."""
        poll_id = self.__dict__.get("_ml_poll_id")
        if poll_id is not None:
            try:
                self.after_cancel(poll_id)
            except tk.TclError:
                pass
        self._ml_queue = None
        self._ml_poll_id = None
        self._set_busy(False)

    def _run(
        self,
        action: Callable[[], Any],
        *,
        ring_key: str | None = None,
        title: str = "",
    ) -> None:
        """Выполняет действие, показывая результат или понятную ошибку."""
        label = title or "Выполнение"
        self.status_var.set("Выполняется...")
        if ring_key == "__full_cycle__":
            for key in ("data", "forecast", "plan"):
                self._set_ring_progress(key, 1, f"{label}: запуск")
        elif ring_key:
            self._set_ring_progress(ring_key, 1, f"{label}: запуск")
        self._set_busy(True)
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        state = {"percent": 1, "real": False}

        def emit_progress(percent: int, message: str) -> None:
            """Передаёт прогресс из рабочего потока."""
            events.put(("progress", (int(percent), str(message))))

        def worker() -> None:
            """Выполняет действие вне главного потока Tkinter."""
            try:
                try:
                    result = action(emit_progress)
                except TypeError:
                    result = action()
            except Exception as exc:
                events.put(("error", exc))
            else:
                events.put(("done", result))

        def apply_progress(percent: int, message: str) -> None:
            """Обновляет один индикатор или все этапы полного цикла."""
            state["percent"] = max(state["percent"], int(percent))
            state["real"] = True
            if ring_key == "__full_cycle__":
                current = "data"
                if percent >= 76:
                    current = "plan"
                elif percent >= 42:
                    current = "forecast"
                for key in ("data", "forecast", "plan"):
                    if key == current:
                        value = percent
                    elif ("data", "forecast", "plan").index(key) < (
                        "data", "forecast", "plan"
                    ).index(current):
                        value = 100
                    else:
                        value = 0
                    tone = COLORS["pass"] if value >= 100 else COLORS["accent"]
                    self._set_ring_progress(key, value, message, tone=tone)
                return
            if ring_key:
                self._set_ring_progress(ring_key, state["percent"], message)

        def tick() -> None:
            """Плавно увеличивает процент, пока задача выполняется."""
            if self.__dict__.get("_job_active") is not True:
                return
            if not state["real"] and state["percent"] < 90:
                state["percent"] += 1
                if ring_key and ring_key != "__full_cycle__":
                    self._set_ring_progress(
                        ring_key, state["percent"], f"{label}: выполняется"
                    )
            try:
                self._job_after_id = self.after(180, tick)
            except tk.TclError:
                pass

        def finish() -> None:
            """Обрабатывает очередь завершения."""
            try:
                while True:
                    kind, payload = events.get_nowait()
                    if kind == "progress":
                        percent, message = payload
                        apply_progress(int(percent), str(message))
                    elif kind == "done":
                        self._job_active = False
                        after_id = self.__dict__.get("_job_after_id")
                        if after_id is not None:
                            try:
                                self.after_cancel(after_id)
                            except tk.TclError:
                                pass
                        items = payload if isinstance(payload, list) else [payload]
                        for item in items:
                            self._append_log(format_result(item) + "\n")
                        if ring_key == "__full_cycle__":
                            for key in ("data", "forecast", "plan"):
                                self._set_ring_progress(
                                    key, 100, "Готово", tone=COLORS["pass"]
                                )
                        elif ring_key:
                            self._set_ring_progress(
                                ring_key, 100, "Готово", tone=COLORS["pass"]
                            )
                        self.status_var.set("Готово")
                        self._set_busy(False)
                        return
                    elif kind == "error":
                        self._job_active = False
                        after_id = self.__dict__.get("_job_after_id")
                        if after_id is not None:
                            try:
                                self.after_cancel(after_id)
                            except tk.TclError:
                                pass
                        exc = payload
                        if ring_key == "__full_cycle__":
                            for key in ("data", "forecast", "plan"):
                                value = 100 if key != "plan" else state["percent"]
                                tone = COLORS["fail"] if key == "plan" else COLORS["pass"]
                                msg = "Ошибка" if key == "plan" else "Готово"
                                self._set_ring_progress(key, value, msg, tone=tone)
                        elif ring_key:
                            self._set_ring_progress(
                                ring_key, state["percent"], "Ошибка", tone=COLORS["fail"]
                            )
                        self._log_error(exc)
                        self._set_busy(False)
                        return
            except queue.Empty:
                pass
            try:
                self.after(80, finish)
            except tk.TclError:
                pass

        self._job_active = True
        threading.Thread(target=worker, name="gui-action", daemon=True).start()
        tick()
        finish()

    def _run_command(self, name: str) -> None:
        """Запускает отдельную команду по её имени."""
        titles = {
            "ingest": "Ингест",
            "baseline": "Базовая линия",
            "season": "Сезонность",
            "forecast": "Прогноз",
            "validate": "Проверка",
            "disaggregate": "Дезагрегация",
            "export": "Экспорт",
        }
        rings = {
            "ingest": "data",
            "baseline": "data",
            "season": "data",
            "forecast": "forecast",
            "validate": "forecast",
            "disaggregate": "plan",
            "export": "plan",
        }

        def action() -> Any:
            """Собирает параметры и вызывает выбранную команду."""
            params = self._collect_params()
            actions = {
                "ingest": lambda: run_ingest(
                    self.settings, params["input"], params["sheet"]
                ),
                "baseline": lambda: run_baseline(
                    self.settings, params["weeks"], params["exclude_promo"], params["metric"]
                ),
                "season": lambda: run_season(self.settings, params["method"], params["period"]),
                "forecast": lambda: self._forecast_action(params),
                "disaggregate": lambda: run_disaggregate(
                    self.settings, params["from_horizon"], params["to_horizon"], params["disaggregate_method"]
                ),
                "validate": lambda: run_validate(self.settings, params["checks"], params["metric"]),
                "export": lambda: run_export(
                    self.settings, params["version_id"] or "", params["export_format"]
                ),
            }
            return actions[name]()

        self._run(action, ring_key=rings[name], title=titles[name])

    def _run_ml_command(self, name: str) -> None:
        """Запускает ML-команду в фоне и обновляет run_id после обучения."""
        try:
            params = self._collect_ml_params()
        except (ValueError, OSError, KeyError) as exc:
            self._log_error(exc)
            return
        title = dict(ML_COMMANDS).get(name, name)

        def action(progress: ProgressCallback) -> Any:
            """Вызывает выбранную workflow-команду с callback прогресса."""
            actions = {
                "ml-features": lambda: run_ml_features(
                    params["config_path"],
                    params["input_path"],
                    params["as_of"],
                    params["metric"],
                    progress=progress,
                    overrides=params["overrides"],
                ),
                "ml-train": lambda: run_ml_train(
                    params["config_path"],
                    params["seed"],
                    params["input_path"],
                    params["metric"],
                    params["as_of"],
                    progress=progress,
                    overrides=params["overrides"],
                ),
                "ml-ets": lambda: run_ml_ets(
                    params["config_path"],
                    params["run_id"],
                    params["input_path"],
                    progress=progress,
                ),
                "ml-evaluate": lambda: run_ml_evaluate(
                    params["config_path"],
                    params["run_id"],
                    params["segments"],
                    progress=progress,
                    overrides=params["overrides"],
                ),
                "ml-predict": lambda: run_ml_predict(
                    params["config_path"],
                    params["run_id"],
                    params["horizon"],
                    params["level"],
                    params["input_path"],
                    params["as_of"],
                    progress=progress,
                    overrides=params["overrides"],
                ),
                "ml-audit": lambda: run_ml_audit(
                    params["config_path"],
                    params["run_id"],
                    params["checks"],
                    progress=progress,
                    overrides=params["overrides"],
                ),
                "ml-export": lambda: run_ml_export(
                    params["config_path"],
                    params["run_id"],
                    params["output"],
                    params["horizon"],
                    progress=progress,
                    overrides=params["overrides"],
                ),
            }
            return actions[name]()

        self._start_ml_job(name, title, action)

    def _config_path(self) -> str:
        """Возвращает путь ML-конфига из поля или значение по умолчанию."""
        return self.ml_config_var.get().strip() or "configs/model.yaml"

    def _dashboard_run_id(self) -> str | None:
        """Возвращает run_id для дашборда или None для latest-запуска."""
        return self.ml_run_id_var.get().strip() or None

    def _open_dashboard(self) -> None:
        """Открывает немодальное окно дашборда с вкладками и таблицами."""
        if self.dashboard_window is not None and self.dashboard_window.winfo_exists():
            self.dashboard_window.deiconify()
            self.dashboard_window.lift()
            self.dashboard_window.focus_force()
            self._refresh_dashboard()
            return
        window = tk.Toplevel(self)
        window.configure(background=COLORS["bg"])
        self.dashboard_window = window
        window.title("ML-дашборд")
        geometry = str(
            self.settings.get("gui", {}).get("dashboard_geometry", "1180x760")
        )
        window.geometry(geometry)
        window.minsize(900, 600)
        window.protocol("WM_DELETE_WINDOW", self._close_dashboard)
        toolbar = ttk.Frame(window, padding=(14, 10), style="App.TFrame")
        toolbar.pack(fill=tk.X)
        ttk.Button(
            toolbar,
            text="Обновить",
            style="Accent.TButton",
            command=self._refresh_dashboard,
        ).pack(side=tk.LEFT)
        ttk.Button(
            toolbar,
            text="Сгенерировать HTML",
            style="Toolbar.TButton",
            command=self._export_dashboard,
        ).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(
            toolbar,
            text="Открыть HTML",
            style="Toolbar.TButton",
            command=self._open_dashboard_html,
        ).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(toolbar, text="Запуск:", style="Muted.TLabel").pack(
            side=tk.LEFT, padx=(12, 4)
        )
        self.dashboard_run_selector = ttk.Combobox(
            toolbar,
            textvariable=self.ml_run_id_var,
            state="readonly",
            width=32,
            values=[],
        )
        self.dashboard_run_selector.pack(side=tk.LEFT)
        self.dashboard_run_selector.bind("<<ComboboxSelected>>", self._on_dashboard_run_selected)
        ttk.Label(
            toolbar,
            textvariable=self.dashboard_status_var,
            style="Muted.TLabel",
            anchor=tk.E,
        ).pack(side=tk.RIGHT)
        ttk.Separator(window, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=14)
        notebook = ttk.Notebook(window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=14, pady=(8, 12))
        self.dashboard_notebook = notebook
        self.dashboard_status_var.set("Загрузка...")
        window.update_idletasks()
        window.lift()
        window.focus_force()
        window.after(10, self._refresh_dashboard)

    def _close_dashboard(self) -> None:
        """Закрывает окно дашборда и очищает ссылки на виджеты."""
        if self.dashboard_window is not None:
            self.dashboard_window.destroy()
        self.dashboard_window = None
        self.dashboard_notebook = None
        self.dashboard_run_selector = None

    def _refresh_dashboard(self) -> None:
        """Перечитывает данные дашборда и перерисовывает вкладки."""
        self.dashboard_status_var.set("Загрузка...")
        self.update_idletasks()
        try:
            context = load_dashboard(self._config_path(), self._dashboard_run_id())
        except (ValueError, OSError, KeyError) as exc:
            self.dashboard_status_var.set("Ошибка загрузки")
            messagebox.showerror("Ошибка дашборда", str(exc))
            return
        except Exception as exc:
            self.dashboard_status_var.set("Ошибка загрузки")
            self._append_log(f"ОШИБКА ЗАГРУЗКИ ДАШБОРДА: {exc}\n")
            self._append_log(traceback.format_exc())
            messagebox.showerror(
                "Ошибка дашборда", f"Не удалось загрузить дашборд: {exc}"
            )
            return
        self.dashboard_context = context
        self.dashboard_html = ""
        try:
            self._render_dashboard(context)
        except Exception as exc:
            self.dashboard_status_var.set("Ошибка отрисовки")
            self._append_log(f"ОШИБКА ОТРИСОВКИ ДАШБОРДА: {exc}\n")
            self._append_log(traceback.format_exc())
            messagebox.showerror(
                "Ошибка дашборда", f"Не удалось отобразить дашборд: {exc}"
            )
            return
        self._sync_dashboard_run_selector(context)
        if self.dashboard_window is not None and self.dashboard_window.winfo_exists():
            self.dashboard_window.update_idletasks()
        if self.dashboard_notebook is not None and self.dashboard_notebook.tabs():
            self.dashboard_notebook.select(0)
        self.dashboard_status_var.set(dashboard_summary(context))

    def _sync_dashboard_run_selector(self, context: dict[str, Any]) -> None:
        """Обновляет список run_id в селекторе дашборда."""
        selector = self.__dict__.get("dashboard_run_selector")
        if selector is None:
            return
        values = [
            str(run.get("run_id"))
            for run in (context.get("runs") or [])
            if run.get("run_id")
        ]
        selector["values"] = values
        selected = str(context.get("selected") or "")
        if selected and selected in values:
            self.ml_run_id_var.set(selected)
        elif values:
            self.ml_run_id_var.set(values[0])

    def _on_dashboard_run_selected(self, _event: object = None) -> None:
        """Переключает дашборд на выбранный run_id."""
        self._refresh_dashboard()

    def _render_dashboard(self, context: dict[str, Any]) -> None:
        """Заменяет содержимое вкладок данными выбранного запуска."""
        if self.dashboard_notebook is None:
            return
        for tab in self.dashboard_notebook.tabs():
            self.dashboard_notebook.forget(tab)
        for section in dashboard_sections(context):
            frame = ttk.Frame(
                self.dashboard_notebook, padding=10, style="App.TFrame"
            )
            self.dashboard_notebook.add(frame, text=str(section["title"]))
            self._render_dashboard_sections(frame, section.get("sections") or [])

    def _render_dashboard_sections(
        self, parent: ttk.Frame, sections: list[dict[str, Any]]
    ) -> None:
        """Размещает прокручиваемые таблицы разделов на вкладке."""
        canvas = tk.Canvas(
            parent,
            background=COLORS["bg"],
            highlightthickness=0,
            borderwidth=0,
        )
        scrollbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas, style="App.TFrame")
        window = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(window, width=event.width),
        )
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        inner.columnconfigure(0, weight=1)
        for index, section in enumerate(sections):
            block = ttk.LabelFrame(
                inner,
                text=str(section.get("title") or "Раздел"),
                padding=(12, 10, 12, 12),
                style="Card.TLabelframe",
            )
            block.grid(row=index, column=0, sticky=tk.EW, padx=2, pady=(0, 10))
            block.columnconfigure(0, weight=1)
            row_index = 0
            caption = str(section.get("caption") or "")
            if caption:
                ttk.Label(
                    block,
                    text=caption,
                    style="Hint.TLabel",
                    wraplength=1060,
                ).grid(row=row_index, column=0, sticky=tk.W, pady=(0, 6))
                row_index += 1
            self._render_dashboard_table(
                block, section.get("rows") or [], row_index
            )
            row_index += 1
            chart = section.get("chart") or {}
            if chart.get("rows"):
                self._render_dashboard_chart(block, chart, row_index)

    def _render_dashboard_chart(
        self,
        parent: ttk.LabelFrame,
        chart: dict[str, Any],
        row: int,
    ) -> None:
        """Рисует простую столбчатую диаграмму на Canvas без зависимостей."""
        rows = chart.get("rows") or []
        if not rows:
            return
        block = ttk.LabelFrame(
            parent,
            text=str(chart.get("title") or "График"),
            padding=(12, 10, 12, 12),
            style="Card.TLabelframe",
        )
        block.grid(row=row, column=0, sticky=tk.EW, pady=(0, 10))
        block.columnconfigure(0, weight=1)
        caption = str(chart.get("caption") or "")
        height = min(360, max(96, len(rows) * 28 + 28 + (20 if caption else 0)))
        canvas = tk.Canvas(
            block,
            height=height,
            background=COLORS["card"],
            highlightthickness=0,
        )
        canvas.grid(row=0, column=0, sticky=tk.EW)
        canvas.bind(
            "<Configure>",
            lambda event: self._draw_dashboard_bars(canvas, chart, event.width),
        )
        self._draw_dashboard_bars(canvas, chart, canvas.winfo_width() or 720)
        if caption:
            ttk.Label(
                block,
                text=caption,
                foreground=COLORS["muted"],
                font=(self.font_family, 8),
            ).grid(row=1, column=0, sticky=tk.W, pady=(4, 0))

    def _draw_dashboard_bars(
        self,
        canvas: tk.Canvas,
        chart: dict[str, Any],
        width: int,
    ) -> None:
        """Перерисовывает полосы диаграммы под текущую ширину."""
        rows = chart.get("rows") or []
        canvas.delete("all")
        total_width = max(320, int(width or 0))
        label_width = min(200, max(110, total_width // 4))
        has_secondary = any(item.get("secondary_width") is not None for item in rows)
        value_width = 230 if has_secondary else 86
        bar_width = max(40, total_width - label_width - value_width - 24)
        row_height = 28
        tone_colors = {
            "pass": COLORS["pass"],
            "fail": COLORS["fail"],
            "pending": COLORS["pending"],
            "neutral": COLORS["accent"],
            "unknown": COLORS["muted"],
            "ets": COLORS["ets"],
        }
        for index, item in enumerate(rows):
            y = 16 + index * row_height
            canvas.create_text(
                8,
                y,
                anchor="w",
                text=str(item.get("label") or "—"),
                fill=COLORS["ink"],
                font=(self.font_family, 9),
            )
            share = max(0.0, min(100.0, float(item.get("width") or 0)))
            x0 = 8 + label_width
            x1 = x0 + bar_width * share / 100
            secondary_share = item.get("secondary_width")
            if secondary_share is None:
                canvas.create_rectangle(
                    x0,
                    y - 8,
                    x0 + bar_width,
                    y + 8,
                    fill=COLORS["hover"],
                    outline="",
                )
                color = tone_colors.get(
                    str(item.get("tone") or ""), COLORS["accent"]
                )
                canvas.create_rectangle(x0, y - 8, x1, y + 8, fill=color, outline="")
            else:
                secondary_share = max(0.0, min(100.0, float(secondary_share)))
                x2 = x0 + bar_width * secondary_share / 100
                canvas.create_rectangle(
                    x0,
                    y - 8,
                    x0 + bar_width,
                    y - 1,
                    fill=COLORS["hover"],
                    outline="",
                )
                canvas.create_rectangle(
                    x0,
                    y + 1,
                    x0 + bar_width,
                    y + 8,
                    fill=COLORS["hover"],
                    outline="",
                )
                color = tone_colors.get(
                    str(item.get("tone") or ""), COLORS["accent"]
                )
                secondary_color = tone_colors.get(
                    str(item.get("secondary_tone") or ""), COLORS["ets"]
                )
                canvas.create_rectangle(x0, y - 8, x1, y - 1, fill=color, outline="")
                canvas.create_rectangle(
                    x0, y + 1, x2, y + 8, fill=secondary_color, outline=""
                )
            canvas.create_text(
                x0 + bar_width + 8,
                y,
                anchor="w",
                text=str(item.get("value") or "—"),
                fill=COLORS["muted"],
                font=(self.font_family, 9),
            )
        target = chart.get("target")
        if target is not None:
            x = 8 + label_width + bar_width * float(target) / 100
            canvas.create_line(
                x,
                8,
                x,
                16 + len(rows) * row_height - 12,
                fill=COLORS["muted"],
                dash=(4, 2),
            )

    def _render_dashboard_table(
        self, parent: ttk.LabelFrame, rows: list[dict[str, Any]], row: int
    ) -> None:
        """Показывает таблицу с поиском, сортировкой и прокруткой."""
        if not rows:
            ttk.Label(parent, text="Нет данных", style="Hint.TLabel").grid(
                row=row, column=0, sticky=tk.W
            )
            return
        columns = list(rows[0].keys())
        holder = ttk.Frame(parent, style="Card.TFrame")
        holder.grid(row=row, column=0, sticky=tk.NSEW)
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(1, weight=1)
        search = ttk.Frame(holder, style="Card.TFrame")
        search.grid(row=0, column=0, sticky=tk.EW, pady=(0, 6))
        ttk.Label(search, text="Поиск:", style="Hint.TLabel").pack(side=tk.LEFT)
        query_var = tk.StringVar()
        entry = ttk.Entry(search, textvariable=query_var, width=28)
        entry.pack(side=tk.LEFT, padx=(6, 0), fill=tk.X, expand=True)
        _bind_tooltip(entry, "Фильтр строк по любому столбцу таблицы.")
        table_holder = ttk.Frame(holder, style="Card.TFrame")
        table_holder.grid(row=1, column=0, sticky=tk.NSEW)
        table_holder.columnconfigure(0, weight=1)
        table_holder.rowconfigure(0, weight=1)
        tree = ttk.Treeview(
            table_holder,
            columns=columns,
            show="headings",
            height=min(12, max(3, len(rows))),
        )
        vertical = ttk.Scrollbar(table_holder, orient=tk.VERTICAL, command=tree.yview)
        horizontal = ttk.Scrollbar(
            table_holder, orient=tk.HORIZONTAL, command=tree.xview
        )
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.grid(row=0, column=0, sticky=tk.NSEW)
        vertical.grid(row=0, column=1, sticky=tk.NS)
        horizontal.grid(row=1, column=0, sticky=tk.EW)
        state: dict[str, Any] = {"sort": None, "reverse": False}
        tree.tag_configure("odd", background=COLORS["row_alt"])
        tree.tag_configure("even", background=COLORS["card"])

        def refresh() -> None:
            """Перестраивает видимые строки по поиску и выбранной сортировке."""
            visible = dashboard_view.filter_rows(rows, query_var.get())
            if state["sort"]:
                visible = dashboard_view.sort_rows(
                    visible, str(state["sort"]), reverse=bool(state["reverse"])
                )
            tree.delete(*tree.get_children())
            for index, item in enumerate(visible):
                tree.insert(
                    "",
                    tk.END,
                    values=[_display(item.get(column)) for column in columns],
                    tags=("odd",) if index % 2 else ("even",),
                )

        def sort_by(column: str) -> None:
            """Переключает направление сортировки по клику на заголовок."""
            state["reverse"] = (
                not state["reverse"] if state["sort"] == column else False
            )
            state["sort"] = column
            refresh()

        for column in columns:
            tree.heading(
                column,
                text=column,
                command=lambda name=column: sort_by(name),
            )
            tree.column(
                column,
                width=dashboard_view.column_width(column, rows),
                minwidth=70,
                stretch=True,
            )
        query_var.trace_add("write", lambda *_args: refresh())
        refresh()

    def _export_dashboard(self) -> None:
        """Генерирует автономный HTML и записывает путь в журнал."""
        try:
            result = export_dashboard(self._config_path(), self._dashboard_run_id())
        except (ValueError, OSError, KeyError) as exc:
            self.dashboard_status_var.set("Ошибка экспорта")
            messagebox.showerror("Ошибка дашборда", str(exc))
            return
        self.dashboard_html = str(result.get("html") or result.get("output") or "")
        self._append_log(format_result(result))
        self.dashboard_status_var.set(f"HTML: {self.dashboard_html}")

    def _open_dashboard_html(self) -> None:
        """Открывает автономный HTML в браузере по умолчанию."""
        if not self.dashboard_html:
            self._export_dashboard()
        if not self.dashboard_html:
            return
        path = Path(self.dashboard_html)
        if not path.is_absolute():
            path = resolve_writable(self.dashboard_html)
        try:
            opened = webbrowser.open(path.resolve().as_uri())
        except OSError as exc:
            messagebox.showerror("Ошибка браузера", str(exc))
            return
        if not opened:
            messagebox.showinfo("ML-дашборд", f"HTML сохранён: {path}")
        self.dashboard_status_var.set(f"HTML: {path}")

    def _forecast_action(self, params: dict[str, Any]) -> Any:
        """Строит прогноз и подставляет созданную версию в поле экспорта."""
        result = run_forecast(
            self.settings,
            params["horizon"],
            params["level"],
            params["version_id"],
        )
        self.version_var.set(result["version_id"])
        return result

    def _run_full_cycle(self) -> None:
        """Запускает полный цикл: от ингеста до экспорта."""
        self._run(
            lambda progress=None: run_full_cycle(
                self.settings, self._collect_params(), progress=progress
            ),
            ring_key="__full_cycle__",
            title="Полный цикл",
        )
