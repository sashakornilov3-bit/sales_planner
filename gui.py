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
    run_ml_bias_report,
    run_ml_ets,
    run_ml_evaluate,
    run_ml_export,
    run_ml_features,
    run_ml_monthly_backtest,
    run_ml_noise_floor,
    run_ml_predict,
    run_ml_promo_split_report,
    run_ml_quick_forecast,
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
    ("ml-features", "1. Подготовить данные"),
    ("ml-train", "2. Обучить модель"),
    ("ml-train-hurdle", "2b. Обучить hurdle (риск-прерывистый спрос)"),
    ("ml-train-wape-fast", "2c. Обучить WAPE-fast (Данные для теста)"),
    ("ml-train-best-wape", "2d. Обучить BEST WAPE (3-bucket routing)"),
    ("ml-ets", "3. Сравнить с ETS"),
    ("ml-evaluate", "4. Проверить качество"),
    ("ml-promo-split", "4b. Promo/nonpromo раздельно"),
    ("ml-monthly-backtest", "5. KPI портфель×месяц"),
    ("ml-predict", "6. Сделать прогноз"),
    ("ml-audit", "7. Проверить утечки"),
    ("ml-export", "8. Выгрузить в Excel"),
    ("ml-noise-floor", "9. Диагностика пола WAPE"),
)

DASHBOARD_TABS = (
    "Обзор",
    "Реестр",
    "Метрики",
    "Вклад в ошибку",
    "Пол WAPE (M1-M3)",
    "Прогноз",
    "Аудит",
    "Данные и качество",
    "Манифест",
)

MAIN_TABS = (
    "Данные",
    "Прогноз",
    "План",
    "Автопрогноз",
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

DASHBOARD_COLORS = {
    "bg": "#f4f7fb",
    "bg2": "#e8eef6",
    "panel": "#ffffff",
    "card": "#ffffff",
    "card_alt": "#f7f9fc",
    "ink": "#1b1b1b",
    "muted": "#605e5c",
    "line": "#d5dde8",
    "accent": "#0f6cbd",
    "accent2": "#6d4aff",
    "accent_soft": "#e8f1fb",
    "good": "#107c10",
    "warn": "#9d5d00",
    "bad": "#c42b1c",
    "ets": "#c26b1b",
    "grid": "#e4eaf2",
    "track": "#edf1f6",
    "select": "#cfe4fa",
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
    "Файл данных": "Файл с данными (CSV/XLSX/Parquet). Обычно достаточно выбрать исходный Excel — программа сама подготовит его.",
    "Что считать": "Что считать: штуки, килограммы или сумма без НДС. Для обычной работы оставьте «штуки».",
    "Горизонт прогноза": "На сколько недель вперёд делать прогноз.",
    "Уровень прогноза": "Техническая настройка уровня прогноза. Для обычной работы оставьте значение по умолчанию.",
    "Номер запуска (run ID)": "Технический номер запуска. Обычному пользователю обычно не нужен: программа использует последний запуск.",
    "Куда сохранить Excel": "Куда сохранить Excel с прогнозом. Пусто — файл сохранится автоматически в папку data/exports.",
    "Дата среза (as-of)": "На какую дату смотреть при прогнозе. Пусто — программа возьмёт последнюю дату в данных.",
    "Seed (повторяемость)": "Техническое число для повторяемости результата. Обычно не меняйте (42).",
    "Сегменты качества": "По каким группам показывать точность. Для обычной работы можно не менять.",
    "Проверки утечек": "Технические проверки качества данных. Для обычной работы можно не менять.",
    "Режим работы": "Готовый режим работы. Для обычного файла оставьте рекомендованный. «Проверка плана по месяцам» нужна для месячной KPI-проверки.",
    "Файл настроек (конфиг)": "Служебный файл настроек. Обычно выбирается автоматически профилем; вручную менять не нужно.",
    "Режим промо": "Как учитывать промо-акции в прогнозе. Для обычной работы выберите понятный вариант кнопками выше.",
    "Источник промо-профиля": "Техническая настройка: откуда брать будущие промо. Обычному пользователю обычно не нужна.",
    "Окно профиля, дней": "Техническая настройка периода промо-профиля. Обычно 56 дней.",
    "Коррекция смещения": "Автоматически уменьшать систематическое смещение прогноза по validation-фолдам. По умолчанию выключено.",
    "Окно коррекции, фолдов": "Сколько последних validation-фолдов использовать для расчёта коэффициента коррекции. Обычно 2.",
    "Макс. коррекция": "Ограничение коэффициента коррекции (например 1.3 = не повышать прогноз больше чем на 30%).",
    "Ансамбль ETS": "Смешивать прогноз LightGBM с ETS. Для A/B можно выключить или оставить включённым.",
    "Вес ETS (фикс.)": "Фиксированный вес ETS в ансамбле от 0 до 1 (используется при выключенном авто-подборе).",
}

ML_BUTTON_HINTS = {
    "Обзор…": "Выбрать файл с данными для прогноза.",
    "Получить прогноз": "Главная кнопка: обучить модель и построить прогноз одним действием по выбранному режиму/конфигу выше. Подходит для обычного сценария.",
    "Сохранить в Excel": "Сохранить прогноз последнего запуска в Excel.",
    "Проверить план на месяц (<5%)": "Проверить главную цель: ошибка по всему портфелю за месяц меньше 5%.",
    "Показать расширенные настройки": "Открыть отдельное окно с техническими полями и отдельными шагами для аналитика.",
    "Обзор ML": "Выбрать файл с данными для ML.",
    "Обзор файла данных": "Выбрать файл с данными для ML (XLSX/CSV/Parquet).",
    "1. Подготовить данные": "Проверить файл и подготовить признаки для модели. Обычно это необязательный шаг — обучение сделает подготовку само.",
    "2. Обучить модель": "Главная кнопка: модель обучается на истории и сохраняет запуск. После этого заполнится «Номер запуска».",
    "2b. Обучить hurdle (риск-прерывистый спрос)": "Эксперимент WAPE-плана (п.2): двухступенчатая модель P(y>0)*E[y|y>0] для прерывистого спроса. Использует configs/model_hierarchical_hurdle.yaml. Запуск создаёт новый run_id; сравнивать только по сопоставимому протоколу.",
    "2c. Обучить WAPE-fast (Данные для теста)": "Быстрый эксперимент на Данных для теста/похожем файле: hierarchical client×SKU, abs_target sample weight + hurdle, as-of из поля. Использует configs/exp_hurdle_wape_fast.yaml. Создаёт новый run_id; результат сравнивать с 523 по той же схеме фолдов.",
    "2d. Обучить BEST WAPE (3-bucket routing)": "Лучший по WAPE режим для данных, аналогичных 'Данные для теста': 3 отдельные модели (zero/mid/tail) по train-only zero_share, параметры как у 523. Использует configs/exp_best_wape_3bucket.yaml. Сравнивать с 523 по той же схеме фолдов.",
    "3. Сравнить с ETS": "Дополнительная проверка: сравнить модель с простым ETS-бенчмарком. Может занять долго, запускать не обязательно.",
    "4. Проверить качество": "Показать качество модели (ошибка WAPE/MASE). Нужен номер запуска.",
    "4b. Promo/nonpromo раздельно": "Фиксация контракта (п.1): показывает WAPE/BIAS отдельно для promo, nonpromo и all rows (gross и nonpromo target). Нужен run_id.",
    "5. KPI портфель×месяц": "Проверить главную цель: ошибка по всему портфелю за месяц < 5% (среднее по фолдам и pooled). Номер запуска не нужен — проверка считается по факту.",
    "6. Сделать прогноз": "Построить прогноз на выбранный горизонт. Нужен номер запуска (или берётся последний).",
    "7. Проверить утечки": "Техническая проверка: не подсматривала ли модель в будущее. Обычно нужна перед доверием к результату.",
    "8. Выгрузить в Excel": "Сохранить прогноз и данные запуска в Excel-файл.",
    "Смещение после среза": "Сравнить прогноз с фактом после среза и показать bias/WAPE. Нужен run_id и прогноз.",
    "9. Диагностика пола WAPE": "Локальная диагностика (M1/M2/M3 proxy): показывает шум/нижнюю-верхнюю оценку и алгебраический пол. Не меняет модель и KPI. Результат — справка для решения человеком.",
    "Пол WAPE (диагностика)": "Локальная диагностика (M1/M2/M3 proxy): шум/пол ошибки по выбранному run. Не меняет модель и KPI.",
    "Не учитывать промо": "Быстро переключить: будущие промо не учитываются. Обучение не запускается.",
    "Учитывать промо по истории": "Быстро переключить: будущие промо учитываются по прошлым периодам. Обучение не запускается.",
}

ML_CONFIG_PRESETS = {
    "BEST WAPE: 3-bucket routing (рекомендуется, мин. WAPE)": "configs/exp_best_wape_3bucket.yaml",
    "Обычный режим (hierarchical)": "configs/model_hierarchical.yaml",
    "Hurdle: прерывистый спрос (WAPE-план п.2)": "configs/model_hierarchical_hurdle.yaml",
    "Быстрый WAPE-эксперимент (abs_target + hurdle)": "configs/exp_hurdle_wape_fast.yaml",
    "Экспериментальный режим (для редких продаж)": "configs/model_hierarchical_exp_r3.yaml",
    "Проверка плана по месяцам (<5%)": "configs/model_monthly.yaml",
    "Старый дневной режим": "configs/model.yaml",
    "Другой файл настроек...": "",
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


def _bind_tooltip(widget: tk.Widget, text: str, dashboard: bool = False) -> None:
    """Показывает краткую подсказку при наведении на виджет."""
    palette = DASHBOARD_COLORS if dashboard else COLORS
    border_key = "line" if dashboard else "tooltip_border"
    face_key = "card" if dashboard else "tooltip"
    ink_key = "ink"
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
            window.configure(background=palette[border_key])
            holder = tk.Frame(window, background=palette[border_key])
            holder.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
            tk.Label(
                holder,
                text=text,
                justify=tk.LEFT,
                background=palette[face_key],
                foreground=palette[ink_key],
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
    raise ValueError("Дата среза должна быть в формате ГГГГ-ММ-ДД или ДД.ММ.ГГГГ")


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

    overview_sections: list[dict[str, Any]] = [
        {
            "title": "Сводка запуска",
            "rows": [
                {
                    "Показатель": item["label"],
                    "Значение": item["value"],
                    "Комментарий": item["hint"],
                }
                for item in dashboard_view.summary_kpis(context)
            ],
        },
    ]
    causes = context.get("wape_causes") or dashboard_view.wape_cause_rows(context)
    overview_sections.append(
        {
            "title": "Почему WAPE высокий",
            "caption": (
                "Диагностика по артефактам запуска: нули, смещение, разброс "
                "фолдов и сегменты. Выводы не меняют прогноз."
            ),
            "rows": causes,
        }
    )
    if forecast.get("reason"):
        overview_sections.append(
            {
                "title": "Прогноз",
                "rows": [values_row("Сообщение", forecast.get("reason"))],
            }
        )
    else:
        volume_chart = dashboard_view.forecast_volume_chart(forecast)
        if volume_chart.get("rows"):
            overview_sections.append(
                {
                    "title": "Прогноз по датам",
                    "caption": volume_chart.get("caption") or "",
                    "rows": _table(
                        forecast.get("by_date"),
                        [
                            ("date", "Дата"),
                            ("forecast", "Прогноз"),
                            ("lower", "Нижняя граница 80%"),
                            ("upper", "Верхняя граница 80%"),
                        ],
                    ),
                    "chart": volume_chart,
                }
            )
        ets_chart = dashboard_view.forecast_ets_chart(forecast)
        if ets_chart.get("rows"):
            overview_sections.append(
                {
                    "title": "Недельные итоги и ETS",
                    "caption": ets_chart.get("caption") or "",
                    "rows": _table(
                        forecast.get("ets_weekly"),
                        [
                            ("week_end", "Конец недели"),
                            ("lgbm", "LightGBM"),
                            ("ets", "ETS"),
                        ],
                    ),
                    "chart": ets_chart,
                }
            )
    folds_chart = dashboard_view.folds_wape_chart(context.get("folds") or [])
    if folds_chart.get("rows"):
        overview_sections.append(
            {
                "title": "Качество по фолдам",
                "caption": "WAPE LightGBM по фолдам; ниже — лучше.",
                "rows": _table(
                    context.get("folds"),
                    [
                        ("fold", "Фолд"),
                        ("lgbm_wape", "WAPE LGBM"),
                        ("ets_wape", "WAPE ETS"),
                    ],
                ),
                "chart": folds_chart,
            }
        )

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

    contribution = context.get("error_contribution") or {}
    contribution_rows = []
    for row in (contribution.get("priority_ranking") or [])[:20]:
        contribution_rows.append(
            {
                "Приоритет": row.get("priority_by_pp"),
                "Разрез": row.get("dimension"),
                "Бакет": row.get("bucket"),
                "Вклад, п.п.": _display(row.get("contribution_pp")),
                "Доля ошибки, %": _display(row.get("share_of_total_error_pct")),
                "WAPE бакета, %": _display(row.get("WAPE_bucket_pp")),
                "Нужный WAPE для acceptance, %": _display(
                    row.get("WAPE_needed_for_acceptance_pp")
                ),
                "N": row.get("rows"),
                "Σy": _display(row.get("sum_y")),
            }
        )
    contribution_sections: list[dict[str, Any]] = [
        {
            "title": "Сводка вклада в ошибку",
            "caption": (
                "contribution_pp(bucket) = (Σ|y|_bucket/Σ|y|_total)·WAPE_bucket·100; "
                "приоритет по вкладу в п.п., а не по WAPE бакета."
            ),
            "rows": summary_rows(
                [
                    ("WAPE total, п.п.", _display(contribution.get("WAPE_total_pp"))),
                    (
                        "Порог acceptance WAPE, п.п.",
                        _display(contribution.get("acceptance_wape_pp")),
                    ),
                    ("Формула", contribution.get("formula")),
                    ("Контроль", "сумма вкладов = WAPE_total (невязка < 1e-9)"),
                ]
            ),
        },
        {
            "title": "Приоритеты по вкладу (п.п.)",
            "rows": contribution_rows or [values_row("Статус", "Разрез вклада не рассчитан")],
        },
    ]

    nf = context.get("noise_floor") or {}
    nf_rows = []
    if nf:
        m1 = nf.get("m1") or {}
        m2 = nf.get("m2") or {}
        m3 = nf.get("m3") or {}
        nf_rows = [
            {"Метод": "M1 Реплика по ISO-неделе (прошлые годы)", "Тип": "seasonal baseline proxy", "Значение %": _display(m1.get("wape_total_pct")), "Детали": f"grain={_display(m1.get('grain'))}; coverage { _display(m1.get('coverage_pct')) }% ({_display(m1.get('matched_rows'))}/{_display(m1.get('eligible_rows'))}); nonzero { _display(m1.get('wape_nonzero_component_pp')) } pp + dust { _display(m1.get('dust_component_pp')) } pp; { _display(m1.get('reason')) }"},
            {"Метод": "M2 Realized q50", "Тип": "realized model error", "Значение %": _display(m2.get("realized_q50_wape_pct")), "Детали": "фактическая |y-q50|/A"},
            {"Метод": "M2 Покрытие квантилей (raw)", "Тип": "quantile diagnostic", "Значение %": _display(((m2.get('coverage') or [{}])[1].get('empirical')*100) if isinstance(m2.get('coverage'), list) and len(m2.get('coverage'))>1 and (m2.get('coverage') or [{}])[1].get('empirical') is not None else None), "Детали": f"empirical coverage q50 (номинал 50%); realized q50 WAPE = { _display(m2.get('realized_q50_wape_pct')) }%"},
            {"Метод": "M3 Tweedie median (reference)", "Тип": "upper-bound proxy", "Значение %": _display(m3.get("reference_m3_total_pct")), "Детали": f"zero_share { _display(m3.get('zero_share_pct')) }%"},
            {"Метод": "Алгебраический пол WAPE-|BIAS|", "Тип": "algebraic", "Значение %": _display(nf.get("algebraic_floor_wape_minus_abs_bias_pct")), "Детали": f"WAPE { _display(nf.get('wape_pct')) }%, BIAS { _display(nf.get('bias_pct')) }%"},
        ]
    noise_floor_sections: list[dict[str, Any]] = [
        {
            "title": "Пол/шум WAPE (M1–M3, proxy)",
            "caption": "Диагностика, не меняет модель/метрику. M1/M2/M3 — proxy; M2 integral НЕ является realized floor.",
            "rows": nf_rows or [values_row("Статус", "Нет отчёта. Нажмите «Пол WAPE (диагностика)» в блоке ML.")],
        },
        {
            "title": "Вердикт",
            "rows": summary_rows([
                ("Достижимость 35%", ((nf.get("verdict") or {}).get("achievability_35pct") or "НЕТ ДАННЫХ")),
                ("Пояснение", ((nf.get("verdict") or {}).get("text") or "Сначала запустите диагностику.")),
                ("Run", nf.get("run_id")),
            ]),
        },
    ]
    for dim in contribution.get("dimensions") or []:
        rows = []
        for row in dim.get("rows") or []:
            rows.append(
                {
                    "Приоритет": row.get("priority_by_pp"),
                    "Бакет": row.get("bucket"),
                    "N": row.get("rows"),
                    "Σy": _display(row.get("sum_y")),
                    "Доля факта, %": _display(
                        (row.get("weight_share_of_actual") or 0) * 100.0
                        if isinstance(row.get("weight_share_of_actual"), (int, float))
                        else row.get("weight_share_of_actual")
                    ),
                    "WAPE бакета, %": _display(
                        (row.get("WAPE_bucket") or 0) * 100.0
                        if isinstance(row.get("WAPE_bucket"), (int, float))
                        else row.get("WAPE_bucket")
                    ),
                    "Вклад в WAPE, п.п.": _display(row.get("contribution_pp")),
                    "Доля ошибки, %": _display(row.get("share_of_total_error_pct")),
                    "Нужный WAPE для acceptance, %": _display(
                        row.get("WAPE_needed_for_acceptance_pp")
                    ),
                }
            )
        contribution_sections.append(
            {
                "title": f"Разрез: {dim.get('dimension')}",
                "caption": (
                    f"сумма вкладов={_display(dim.get('contribution_sum_pp'))} п.п.; "
                    f"WAPE_total={_display(dim.get('total_wape_pp'))} п.п.; "
                    f"невязка={_display(dim.get('residual_pp'))} п.п."
                ),
                "rows": rows or [values_row("Статус", "Нет данных")],
            }
        )

    return [
        {"title": DASHBOARD_TABS[0], "sections": overview_sections},
        {"title": DASHBOARD_TABS[1], "sections": registry_sections},
        {"title": DASHBOARD_TABS[2], "sections": metrics_sections},
        {"title": DASHBOARD_TABS[3], "sections": contribution_sections},
        {"title": DASHBOARD_TABS[4], "sections": noise_floor_sections},
        {"title": DASHBOARD_TABS[5], "sections": forecast_sections},
        {"title": DASHBOARD_TABS[6], "sections": audit_sections},
        {"title": DASHBOARD_TABS[7], "sections": data_sections},
        {"title": DASHBOARD_TABS[8], "sections": manifest_sections},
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
        self.progress_text_var = tk.StringVar(value="Прогресс: ожидание")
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

    def _apply_dashboard_style(self) -> None:
        """Настраивает светлую тему для окна дашборда."""
        style = ttk.Style(self)
        c = DASHBOARD_COLORS
        body = getattr(self, "font_family", "Segoe UI")
        display = getattr(self, "display_font", "Segoe UI")
        style.configure("Dash.TFrame", background=c["bg"])
        style.configure("DashCard.TFrame", background=c["panel"])
        style.configure("DashInner.TFrame", background=c["panel"])
        style.configure("Dash.TLabel", background=c["bg"], foreground=c["ink"], font=(body, 10))
        style.configure("DashMuted.TLabel", background=c["bg"], foreground=c["muted"], font=(body, 9))
        style.configure("DashTitle.TLabel", background=c["bg"], foreground=c["ink"], font=(display, 18, "bold"))
        style.configure("DashKpi.TLabel", background=c["card"], foreground=c["ink"], font=(display, 16, "bold"))
        style.configure("DashKpiName.TLabel", background=c["card"], foreground=c["muted"], font=(body, 9))
        style.configure("DashHint.TLabel", background=c["panel"], foreground=c["muted"], font=(body, 9))
        style.configure("Dash.TButton", padding=(10, 5), font=(body, 10))
        style.configure(
            "DashAccent.TButton",
            background=c["accent"],
            foreground="#ffffff",
            font=(body, 10, "bold"),
            padding=(14, 6),
        )
        style.map(
            "DashAccent.TButton",
            background=[
                ("active", "#0f6cbd"),
                ("pressed", "#005a9e"),
                ("disabled", c["line"]),
            ],
            foreground=[("disabled", c["muted"])],
        )
        style.configure("DashToolbar.TButton", padding=(8, 4), font=(body, 9), background=c["card"])
        style.configure(
            "Dash.TLabelframe",
            background=c["panel"],
            bordercolor=c["line"],
            relief="solid",
            borderwidth=1,
        )
        style.configure(
            "Dash.TLabelframe.Label",
            background=c["panel"],
            foreground=c["ink"],
            font=(display, 10, "bold"),
        )
        style.configure(
            "Dash.TNotebook",
            background=c["bg"],
            borderwidth=0,
            tabmargins=(0, 0, 0, 0),
        )
        style.configure(
            "Dash.TNotebook.Tab",
            padding=(16, 9),
            font=(body, 10),
            background=c["bg2"],
            foreground=c["muted"],
        )
        style.map(
            "Dash.TNotebook.Tab",
            background=[("selected", c["panel"]), ("active", c["card"])],
            foreground=[("selected", c["accent"]), ("active", c["ink"])],
        )
        style.configure(
            "Dash.Treeview",
            rowheight=28,
            background=c["card"],
            fieldbackground=c["card"],
            foreground=c["ink"],
            borderwidth=0,
        )
        style.map(
            "Dash.Treeview",
            background=[("selected", c["select"])],
            foreground=[("selected", c["ink"])],
        )
        style.configure(
            "Dash.Treeview.Heading",
            font=(body, 9, "bold"),
            background=c["bg2"],
            foreground=c["muted"],
            padding=(8, 6),
            relief="flat",
        )
        style.map("Dash.Treeview.Heading", background=[("active", c["card_alt"])], foreground=[("active", c["ink"])])
        style.configure("Dash.Vertical.TScrollbar", troughcolor=c["bg2"], background=c["line"])
        style.configure("Dash.Horizontal.TScrollbar", troughcolor=c["bg2"], background=c["line"])
        style.configure("Dash.TCombobox", padding=(6, 4), fieldbackground=c["card"], foreground=c["ink"])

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
                messagebox.showerror("Дата среза", str(exc))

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
            text="Данные → прогноз → план → автопрогноз",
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
            value=defaults.get("ml_config", "configs/exp_best_wape_3bucket.yaml")
        )
        self.ml_config_preset_var = tk.StringVar(value="")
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
        self.ml_bias_correction_var = tk.StringVar(
            value="Выкл" if not defaults.get("ml_bias_correction_enabled", False) else "Вкл"
        )
        self.ml_bias_folds_var = tk.StringVar(
            value=str(defaults.get("ml_bias_correction_folds", 2))
        )
        self.ml_bias_clip_max_var = tk.StringVar(
            value=str(defaults.get("ml_bias_correction_clip_max", 1.3))
        )
        self.ml_ensemble_enabled_var = tk.StringVar(
            value="Выкл" if not defaults.get("ml_ensemble_enabled", True) else "Вкл"
        )
        self.ml_ensemble_weight_var = tk.StringVar(
            value=str(defaults.get("ml_ensemble_fixed_weight", 0.35))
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
        """Создаёт вкладку автопрогноза: простой сценарий сверху, расширенный ниже."""
        tab = ttk.Frame(self.main_notebook, padding=14, style="App.TFrame")
        self.main_notebook.add(tab, text=MAIN_TABS[3])

        simple = self._section(tab, "Быстрый прогноз (для пользователя)")
        ttk.Label(
            simple,
            text=(
                "1) Выберите файл данных. 2) Выберите режим/конфиг. 3) Укажите дату среза (as-of) и горизонт. "
                "4) Нажмите «Получить прогноз». Для данных, аналогичных «Данные для теста», обычно выбирают режим BEST WAPE."
            ),
            style="Hint.TLabel",
            wraplength=980,
            justify=tk.LEFT,
        ).grid(row=0, column=0, columnspan=6, sticky=tk.W, pady=(0, 8))

        file_entry = ttk.Entry(simple, textvariable=self.ml_input_var)
        self._add_field(simple, "Файл данных", file_entry, 1, 0)
        browse_button = ttk.Button(simple, text="Обзор…", command=self._browse_ml_input)
        browse_button.grid(row=1, column=4, sticky=tk.W, padx=(0, 8), pady=(2, 4))
        _bind_tooltip(browse_button, ML_BUTTON_HINTS["Обзор…"])
        self._buttons.append(browse_button)

        preset_combo = ttk.Combobox(
            simple,
            textvariable=self.ml_config_preset_var,
            values=list(ML_CONFIG_PRESETS),
            state="readonly",
            width=46,
        )
        preset_combo.bind("<<ComboboxSelected>>", self._on_ml_config_preset)
        self._sync_ml_config_preset()
        self._add_field(simple, "Режим / конфиг (предустановка)", preset_combo, 1, 1)
        config_entry_simple = ttk.Entry(simple, textvariable=self.ml_config_var)
        self._add_field(simple, "Путь к конфигу (YAML)", config_entry_simple, 2, 0)
        self._add_field(simple, "Дата среза (as-of)", self._date_spinbox(simple), 2, 1)
        self._add_field(
            simple,
            "Горизонт прогноза",
            ttk.Combobox(
                simple,
                textvariable=self.ml_horizon_var,
                values=[
                    dashboard_view.parameter_label("horizon", value)
                    for value in ("1w", "3w", "6w")
                ],
                state="readonly",
            ),
            3,
            0,
        )
        self._add_field(
            simple,
            "Модель/метрика",
            ttk.Combobox(
                simple,
                textvariable=self.ml_metric_var,
                values=[
                    dashboard_view.parameter_label("metric", value)
                    for value in ("units", "kg", "amount")
                ],
                state="readonly",
            ),
            3,
            1,
        )

        toggles = ttk.Frame(simple, style="Card.TFrame")
        toggles.grid(row=4, column=0, columnspan=6, sticky=tk.EW, pady=(4, 0))
        toggles.columnconfigure(1, weight=1)
        toggles.columnconfigure(3, weight=1)
        toggles.columnconfigure(5, weight=1)

        promo_switch = ttk.Frame(toggles, style="Card.TFrame")
        promo_switch.grid(row=0, column=0, columnspan=6, sticky=tk.W, pady=(0, 4))
        ttk.Label(
            promo_switch,
            text="Промо-акции в прогнозе:",
            style="Field.TLabel",
        ).pack(side=tk.LEFT, padx=(0, 8))
        for label, mode in (
            ("Не учитывать промо", "legacy"),
            ("Учитывать промо по истории", "separate_models"),
        ):
            button = ttk.Button(promo_switch, text=label, command=lambda value=mode: self._set_ml_promo_preset(value), width=22)
            button.pack(side=tk.LEFT, padx=(0, 6))
            _bind_tooltip(button, ML_BUTTON_HINTS[label])
            self._buttons.append(button)

        ensemble_switch = ttk.Frame(toggles, style="Card.TFrame")
        ensemble_switch.grid(row=1, column=0, columnspan=3, sticky=tk.W, pady=(0, 4))
        ttk.Label(ensemble_switch, text="Ансамбль ETS:", style="Field.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        for label, enabled in (("Вкл", True), ("Выкл", False)):
            button = ttk.Button(
                ensemble_switch,
                text=label,
                width=8,
                command=lambda value=enabled: self.ml_ensemble_enabled_var.set("Вкл" if value else "Выкл"),
            )
            button.pack(side=tk.LEFT, padx=(0, 6))
            _bind_tooltip(button, "Включить или выключить смешивание прогноза LightGBM с ETS.")
            self._buttons.append(button)
        ttk.Label(ensemble_switch, text="Вес ETS (фикс.):", style="Field.TLabel").pack(side=tk.LEFT, padx=(10, 6))
        weight_entry = ttk.Entry(ensemble_switch, textvariable=self.ml_ensemble_weight_var, width=8)
        weight_entry.pack(side=tk.LEFT)
        _bind_tooltip(weight_entry, FIELD_HINTS["Вес ETS (фикс.)"])

        bias_switch = ttk.Frame(toggles, style="Card.TFrame")
        bias_switch.grid(row=1, column=3, columnspan=3, sticky=tk.W, pady=(0, 4))
        ttk.Label(bias_switch, text="Коррекция смещения:", style="Field.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        for label, enabled in (("Выкл", False), ("Вкл", True)):
            button = ttk.Button(
                bias_switch,
                text=label,
                width=8,
                command=lambda value=enabled: self.ml_bias_correction_var.set("Вкл" if value else "Выкл"),
            )
            button.pack(side=tk.LEFT, padx=(0, 6))
            _bind_tooltip(button, FIELD_HINTS["Коррекция смещения"])
            self._buttons.append(button)
        ttk.Label(bias_switch, text="Макс. коррекция:", style="Field.TLabel").pack(side=tk.LEFT, padx=(10, 6))
        clip_entry = ttk.Entry(bias_switch, textvariable=self.ml_bias_clip_max_var, width=8)
        clip_entry.pack(side=tk.LEFT)
        _bind_tooltip(clip_entry, FIELD_HINTS["Макс. коррекция"])

        self.ml_last_run_var = tk.StringVar(value="Последний запуск: ещё не было")
        self._set_ml_last_run(self.ml_run_id_var.get())
        ttk.Label(
            simple,
            textvariable=self.ml_last_run_var,
            style="Hint.TLabel",
        ).grid(row=5, column=0, columnspan=6, sticky=tk.W, pady=(8, 0))

        main_actions = ttk.Frame(simple, style="Card.TFrame")
        main_actions.grid(row=6, column=0, columnspan=6, sticky=tk.EW, pady=(10, 0))
        for index, (label, command, accent) in enumerate(
            [
                ("Получить прогноз", self._run_ml_quick_forecast, True),
                ("Сохранить в Excel", lambda: self._run_ml_command("ml-export"), False),
                ("Проверить план на месяц (<5%)", lambda: self._run_ml_command("ml-monthly-backtest"), False),
                ("Пол WAPE (диагностика)", lambda: self._run_ml_command("ml-noise-floor"), False),
                ("Дашборд", self._open_dashboard, False),
            ]
        ):
            button = ttk.Button(
                main_actions,
                text=label,
                command=command,
                style="Accent.TButton" if accent else "TButton",
            )
            button.grid(row=0, column=index, sticky=tk.EW, padx=(0, 6), pady=2)
            hint = ML_BUTTON_HINTS.get(label)
            if hint:
                _bind_tooltip(button, hint)
            self._buttons.append(button)
        for column in range(5):
            main_actions.columnconfigure(column, weight=1)

        progress_row = ttk.Frame(simple, style="Card.TFrame")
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

        toggle_row = ttk.Frame(tab, style="App.TFrame")
        toggle_row.pack(fill=tk.X, pady=(10, 0))
        self.ml_show_advanced_var = tk.BooleanVar(value=False)
        toggle = ttk.Checkbutton(
            toggle_row,
            text="Показать расширенные настройки (в отдельном окне)",
            variable=self.ml_show_advanced_var,
            command=self._toggle_ml_advanced,
            style="TCheckbutton",
        )
        toggle.pack(side=tk.LEFT)
        _bind_tooltip(toggle, ML_BUTTON_HINTS["Показать расширенные настройки"])

        self.ml_advanced_window = tk.Toplevel(self)
        self.ml_advanced_window.title("ML — расширенные настройки")
        self.ml_advanced_window.geometry("1180x620")
        self.ml_advanced_window.configure(background=COLORS["bg"])
        self.ml_advanced_window.withdraw()
        self.ml_advanced_window.protocol("WM_DELETE_WINDOW", self._close_ml_advanced)

        self.ml_advanced_frame = ttk.Frame(self.ml_advanced_window, padding=14, style="App.TFrame")
        self.ml_advanced_frame.pack(fill=tk.BOTH, expand=True)
        advanced = self._section(self.ml_advanced_frame, "Расширенные настройки (для аналитика)")
        ttk.Label(
            advanced,
            text=(
                "Эти поля и кнопки нужны для ручной настройки и диагностики. "
                "Если вы не уверены, используйте кнопку «Получить прогноз» выше."
            ),
            style="Hint.TLabel",
            wraplength=980,
            justify=tk.LEFT,
        ).grid(row=0, column=0, columnspan=6, sticky=tk.W, pady=(0, 8))

        config_entry = ttk.Entry(advanced, textvariable=self.ml_config_var)
        fields = (
            ("Файл данных", ttk.Entry(advanced, textvariable=self.ml_input_var)),
            ("Режим работы", ttk.Combobox(
                advanced,
                textvariable=self.ml_config_preset_var,
                values=list(ML_CONFIG_PRESETS),
                state="readonly",
            )),
            ("Файл настроек (конфиг)", config_entry),
            (
                "Что считать",
                ttk.Combobox(
                    advanced,
                    textvariable=self.ml_metric_var,
                    values=[
                        dashboard_view.parameter_label("metric", value)
                        for value in ("units", "kg", "amount")
                    ],
                    state="readonly",
                ),
            ),
            (
                "Горизонт прогноза",
                ttk.Combobox(
                    advanced,
                    textvariable=self.ml_horizon_var,
                    values=[
                        dashboard_view.parameter_label("horizon", value)
                        for value in ("1w", "3w", "6w")
                    ],
                    state="readonly",
                ),
            ),
            ("Уровень прогноза", ttk.Entry(advanced, textvariable=self.ml_level_var)),
            ("Номер запуска (run ID)", ttk.Entry(advanced, textvariable=self.ml_run_id_var)),
            ("Куда сохранить Excel", ttk.Entry(advanced, textvariable=self.ml_output_var)),
            ("Дата среза (as-of)", self._date_spinbox(advanced)),
            ("Seed (повторяемость)", ttk.Entry(advanced, textvariable=self.ml_seed_var)),
            ("Сегменты качества", ttk.Entry(advanced, textvariable=self.ml_segments_var)),
            ("Проверки утечек", ttk.Entry(advanced, textvariable=self.ml_checks_var)),
            (
                "Режим промо",
                ttk.Combobox(
                    advanced,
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
                    advanced,
                    textvariable=self.ml_promo_profile_var,
                    values=[
                        dashboard_view.parameter_label("ml_promo_profile", value)
                        for value in ("historical", "zero", "none")
                    ],
                    state="readonly",
                ),
            ),
            ("Окно профиля, дней", ttk.Entry(advanced, textvariable=self.ml_promo_window_var)),
            (
                "Коррекция смещения",
                ttk.Combobox(
                    advanced,
                    textvariable=self.ml_bias_correction_var,
                    values=["Выкл", "Вкл"],
                    state="readonly",
                ),
            ),
            ("Окно коррекции, фолдов", ttk.Entry(advanced, textvariable=self.ml_bias_folds_var)),
            ("Макс. коррекция", ttk.Entry(advanced, textvariable=self.ml_bias_clip_max_var)),
            (
                "Ансамбль ETS",
                ttk.Combobox(
                    advanced,
                    textvariable=self.ml_ensemble_enabled_var,
                    values=["Вкл", "Выкл"],
                    state="readonly",
                ),
            ),
            ("Вес ETS (фикс.)", ttk.Entry(advanced, textvariable=self.ml_ensemble_weight_var)),
        )
        # Bind preset combobox in advanced section too.
        fields[1][1].bind("<<ComboboxSelected>>", self._on_ml_config_preset)
        for index, (label, widget) in enumerate(fields):
            self._add_field(advanced, label, widget, 1 + index // 3, index % 3)

        ttk.Label(
            advanced,
            text=(
                "Кнопки ниже — ручные шаги для аналитика. Название кнопки соответствует действию. "
                "Для обычного сценария используйте «Получить прогноз» сверху."
            ),
            style="Hint.TLabel",
            wraplength=980,
            justify=tk.LEFT,
        ).grid(row=7, column=0, columnspan=6, sticky=tk.W, pady=(8, 4))

        actions = ttk.Frame(advanced, style="Card.TFrame")
        actions.grid(row=8, column=0, columnspan=6, sticky=tk.EW, pady=(4, 0))
        items: list[tuple[str, Callable[[], Any], bool]] = [
            ("Обзор файла данных", self._browse_ml_input, False)
        ]
        items.extend(
            (label, lambda command=name: self._run_ml_command(command), False)
            for name, label in ML_COMMANDS
        )
        items.append(("Смещение после среза", lambda: self._run_ml_command("ml-bias"), False))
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

    def _sync_ml_config_preset(self) -> None:
        """Синхронизирует подпись профиля с текущим путём конфига."""
        current = self.ml_config_var.get().strip()
        for label, path in ML_CONFIG_PRESETS.items():
            if path and path == current:
                self.ml_config_preset_var.set(label)
                return
        self.ml_config_preset_var.set("Другой файл настроек...")

    def _on_ml_config_preset(self, _event: object = None) -> None:
        """Применяет выбранный профиль конфига к полю пути."""
        label = self.ml_config_preset_var.get()
        path = ML_CONFIG_PRESETS.get(label)
        if path:
            self.ml_config_var.set(path)
        elif label == "Другой файл настроек...":
            self._browse_ml_config()
        self._sync_ml_config_preset()

    def _browse_ml_config(self) -> None:
        """Выбирает YAML-конфиг модели и обновляет профиль."""
        selected = filedialog.askopenfilename(
            filetypes=[("YAML config", "*.yaml *.yml"), ("Все файлы", "*.*")]
        )
        if not selected:
            self._sync_ml_config_preset()
            return
        if is_frozen():
            self.ml_config_var.set(selected)
            self._sync_ml_config_preset()
            return
        try:
            relative = Path(selected).resolve().relative_to(ROOT).as_posix()
        except ValueError:
            relative = selected
        self.ml_config_var.set(relative)
        self._sync_ml_config_preset()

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
        bias_folds_var = self.__dict__.get("ml_bias_folds_var")
        bias_folds_text = value(bias_folds_var) if bias_folds_var is not None else "2"
        try:
            bias_folds = int(bias_folds_text) if bias_folds_text else 2
        except ValueError as exc:
            raise ValueError("Окно коррекции должно быть целым числом") from exc
        if bias_folds < 0:
            raise ValueError("Окно коррекции не может быть отрицательным")
        bias_clip_var = self.__dict__.get("ml_bias_clip_max_var")
        bias_clip_text = value(bias_clip_var) if bias_clip_var is not None else "1.3"
        try:
            bias_clip_max = float(str(bias_clip_text).replace(",", ".")) if bias_clip_text else 1.3
        except ValueError as exc:
            raise ValueError("Макс. коррекция должна быть числом") from exc
        if bias_clip_max < 1.0 or bias_clip_max > 3.0:
            raise ValueError("Макс. коррекция должна быть в диапазоне 1.0–3.0")
        bias_enabled_var = self.__dict__.get("ml_bias_correction_var")
        bias_enabled_text = (
            str(bias_enabled_var.get()).strip().casefold()
            if bias_enabled_var is not None
            else "выкл"
        )
        bias_enabled = bias_enabled_text in {"1", "true", "вкл", "on", "yes", "да"}
        ensemble_enabled_var = self.__dict__.get("ml_ensemble_enabled_var")
        ensemble_enabled_text = (
            str(ensemble_enabled_var.get()).strip().casefold()
            if ensemble_enabled_var is not None
            else "вкл"
        )
        ensemble_enabled = ensemble_enabled_text in {"1", "true", "вкл", "on", "yes", "да"}
        ensemble_weight_var = self.__dict__.get("ml_ensemble_weight_var")
        ensemble_weight_text = value(ensemble_weight_var) if ensemble_weight_var is not None else "0.35"
        try:
            ensemble_weight = float(str(ensemble_weight_text).replace(",", ".")) if ensemble_weight_text else 0.35
        except ValueError as exc:
            raise ValueError("Вес ETS должен быть числом") from exc
        if ensemble_weight < 0.0 or ensemble_weight > 1.0:
            raise ValueError("Вес ETS должен быть в диапазоне 0.0–1.0")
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
                "bias_correction_enabled": bias_enabled,
                "bias_correction_folds": bias_folds,
                "bias_correction_clip_max": bias_clip_max,
                "ensemble_enabled": ensemble_enabled,
                "ensemble_weight_mode": "fixed" if ensemble_enabled else "fixed",
                "ensemble_fixed_weight": ensemble_weight,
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
        if (
            name in {"ml-train", "ml-ets", "ml-predict", "ml-quick-forecast"}
            and isinstance(result, dict)
            and result.get("run_id")
        ):
            run_id = str(result["run_id"])
            self.ml_run_id_var.set(run_id)
            self._set_ml_last_run(run_id)
        self.status_var.set("Готово")
        self._end_ml_job()

    def _fail_ml_job(self, exc: Exception) -> None:
        """Показывает ошибку фоновой ML-операции и снимает busy-состояние."""
        self._set_progress(0, "Ошибка. Подробности в журнале ниже.")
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
                "ml-train-hurdle": lambda: run_ml_train(
                    "configs/model_hierarchical_hurdle.yaml",
                    params["seed"],
                    params["input_path"],
                    params["metric"],
                    params["as_of"],
                    progress=progress,
                    overrides=params["overrides"],
                ),
                "ml-train-wape-fast": lambda: run_ml_train(
                    "configs/exp_hurdle_wape_fast.yaml",
                    params["seed"],
                    params["input_path"],
                    params["metric"],
                    params["as_of"],
                    progress=progress,
                    overrides=params["overrides"],
                ),
                "ml-train-best-wape": lambda: run_ml_train(
                    "configs/exp_best_wape_3bucket.yaml",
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
                "ml-promo-split": lambda: run_ml_promo_split_report(
                    params["config_path"],
                    params["run_id"],
                    overrides=params["overrides"],
                ),
                "ml-monthly-backtest": lambda: run_ml_monthly_backtest(
                    "configs/model_monthly.yaml",
                    None,
                    0.05,
                    progress=progress,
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
                "ml-bias": lambda: run_ml_bias_report(
                    params["config_path"],
                    params["run_id"],
                    params["horizon"],
                    params["segments"],
                ),
                "ml-noise-floor": lambda: run_ml_noise_floor(
                    params["config_path"],
                    params["run_id"],
                    progress=progress,
                ),
            }
            return actions[name]()

        self._start_ml_job(name, title, action)

    def _set_ml_last_run(self, run_id: str) -> None:
        """Обновляет человеко-понятную подпись последнего запуска."""
        value = str(run_id or "").strip()
        variable = self.__dict__.get("ml_last_run_var")
        if variable is None:
            return
        if value:
            variable.set(f"Последний запуск: {value}")
        else:
            variable.set("Последний запуск: ещё не было")

    def _toggle_ml_advanced(self) -> None:
        """Показывает или скрывает отдельное окно расширенных ML-настроек."""
        window = self.__dict__.get("ml_advanced_window")
        if window is None:
            return
        if bool(self.ml_show_advanced_var.get()):
            window.deiconify()
            window.lift()
            window.focus_force()
        else:
            window.withdraw()

    def _close_ml_advanced(self) -> None:
        """Закрывает окно расширенных ML-настроек и синхронизирует чекбокс."""
        window = self.__dict__.get("ml_advanced_window")
        if window is None:
            return
        self.ml_show_advanced_var.set(False)
        window.withdraw()

    def _run_ml_quick_forecast(self) -> None:
        """Запускает обучение и прогноз одним действием для обычного пользователя."""
        try:
            params = self._collect_ml_params()
        except (ValueError, OSError, KeyError) as exc:
            self._log_error(exc)
            return

        def action(progress: ProgressCallback) -> Any:
            """Вызывает быстрый ML-сценарий с callback прогресса."""
            return run_ml_quick_forecast(
                params["config_path"],
                params["seed"],
                params["input_path"],
                params["metric"],
                params["as_of"],
                params["horizon"],
                params["level"],
                progress=progress,
                overrides=params["overrides"],
            )

        self._start_ml_job("ml-quick-forecast", "Получение прогноза", action)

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
        self._apply_dashboard_style()
        c = DASHBOARD_COLORS
        window = tk.Toplevel(self)
        window.configure(background=c["bg"])
        self.dashboard_window = window
        window.title("Дашборд прогноза")
        geometry = str(
            self.settings.get("gui", {}).get("dashboard_geometry", "1280x820")
        )
        window.geometry(geometry)
        window.minsize(980, 640)
        window.protocol("WM_DELETE_WINDOW", self._close_dashboard)

        header = ttk.Frame(window, padding=(16, 14, 16, 8), style="Dash.TFrame")
        header.pack(fill=tk.X)
        title_box = ttk.Frame(header, style="Dash.TFrame")
        title_box.pack(side=tk.LEFT)
        ttk.Label(title_box, text="ML-дашборд", style="DashTitle.TLabel").pack(anchor=tk.W)
        ttk.Label(
            title_box,
            text="Качество модели, прогноз и причины ошибок — в одной панели",
            style="DashMuted.TLabel",
        ).pack(anchor=tk.W, pady=(2, 0))
        self.dashboard_status_var.set("Загрузка...")
        ttk.Label(
            header,
            textvariable=self.dashboard_status_var,
            style="DashMuted.TLabel",
            anchor=tk.E,
            justify=tk.RIGHT,
        ).pack(side=tk.RIGHT)

        toolbar = ttk.Frame(window, padding=(16, 0, 16, 10), style="Dash.TFrame")
        toolbar.pack(fill=tk.X)
        ttk.Button(
            toolbar,
            text="Обновить",
            style="DashAccent.TButton",
            command=self._refresh_dashboard,
        ).pack(side=tk.LEFT)
        ttk.Button(
            toolbar,
            text="Сгенерировать HTML",
            style="DashToolbar.TButton",
            command=self._export_dashboard,
        ).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(
            toolbar,
            text="Открыть HTML",
            style="DashToolbar.TButton",
            command=self._open_dashboard_html,
        ).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(toolbar, text="Запуск:", style="DashMuted.TLabel").pack(
            side=tk.LEFT, padx=(16, 6)
        )
        self.dashboard_run_selector = ttk.Combobox(
            toolbar,
            textvariable=self.ml_run_id_var,
            state="readonly",
            width=36,
            style="Dash.TCombobox",
        )
        self.dashboard_run_selector.pack(side=tk.LEFT)
        self.dashboard_run_selector.bind("<<ComboboxSelected>>", self._on_dashboard_run_selected)

        sep = tk.Frame(window, height=1, background=c["line"], bd=0, highlightthickness=0)
        sep.pack(fill=tk.X, padx=16)

        self.dashboard_kpi_frame = ttk.Frame(window, padding=(16, 10, 16, 0), style="Dash.TFrame")
        self.dashboard_kpi_frame.pack(fill=tk.X)
        self._render_dashboard_kpis({})

        notebook = ttk.Notebook(window, style="Dash.TNotebook")
        notebook.pack(fill=tk.BOTH, expand=True, padx=16, pady=(8, 14))
        self.dashboard_notebook = notebook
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
        self.dashboard_kpi_frame = None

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
        self._render_dashboard_kpis(context)
        for section in dashboard_sections(context):
            frame = ttk.Frame(
                self.dashboard_notebook, padding=10, style="Dash.TFrame"
            )
            self.dashboard_notebook.add(frame, text=str(section["title"]))
            self._render_dashboard_sections(frame, section.get("sections") or [])

    def _render_dashboard_kpis(self, context: dict[str, Any]) -> None:
        """Показывает KPI-карточки в шапке дашборда."""
        frame = self.__dict__.get("dashboard_kpi_frame")
        if frame is None or not hasattr(frame, "winfo_exists"):
            return
        try:
            if not frame.winfo_exists():
                return
        except tk.TclError:
            return
        for child in frame.winfo_children():
            child.destroy()
        c = DASHBOARD_COLORS
        overall = (context.get("overall") or {}).get("lightgbm") or {}
        run = context.get("run") or {}
        acceptance = context.get("acceptance") or {}
        forecast = context.get("forecast") or {}
        wape = str(overall.get("wape_display") or overall.get("wape") or "—")
        mase = str(overall.get("mase_display") or overall.get("mase") or "—")
        status = str(acceptance.get("status") or run.get("forecast_status") or "—").upper()
        rows_count = len(forecast.get("by_date") or [])
        items = [
            ("Статус", status, c["good"] if status == "PASS" else c["bad"] if status == "FAIL" else c["warn"]),
            ("WAPE (LGBM)", wape, c["accent"]),
            ("MASE (LGBM)", mase, c["accent2"]),
            ("Точек прогноза", str(rows_count) if rows_count else "—", c["warn"]),
        ]
        for col, (name, value, tone) in enumerate(items):
            card = tk.Frame(frame, background=c["card"], highlightbackground=c["line"], highlightthickness=1, bd=0)
            card.grid(row=0, column=col, sticky=tk.EW, padx=(0 if col == 0 else 8, 0))
            frame.columnconfigure(col, weight=1)
            tk.Label(card, text=name, background=c["card"], foreground=c["muted"], font=(getattr(self, "font_family", "Segoe UI"), 9)).pack(anchor="w", padx=12, pady=(10, 0))
            tk.Label(card, text=value, background=c["card"], foreground=tone, font=(getattr(self, "display_font", "Segoe UI"), 18, "bold")).pack(anchor="w", padx=12, pady=(2, 10))

    def _render_dashboard_sections(
        self, parent: ttk.Frame, sections: list[dict[str, Any]]
    ) -> None:
        """Размещает прокручиваемые таблицы разделов на вкладке."""
        c = DASHBOARD_COLORS
        canvas = tk.Canvas(
            parent,
            background=c["bg"],
            highlightthickness=0,
            borderwidth=0,
        )
        scrollbar = ttk.Scrollbar(
            parent, orient=tk.VERTICAL, command=canvas.yview, style="Dash.Vertical.TScrollbar"
        )
        inner = ttk.Frame(canvas, style="Dash.TFrame")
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
                style="Dash.TLabelframe",
            )
            block.grid(row=index, column=0, sticky=tk.EW, padx=2, pady=(0, 10))
            block.columnconfigure(0, weight=1)
            row_index = 0
            caption = str(section.get("caption") or "")
            if caption:
                ttk.Label(
                    block,
                    text=caption,
                    style="DashHint.TLabel",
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
        """Рисует диаграмму на Canvas без зависимостей."""
        rows = chart.get("rows") or []
        if not rows:
            return
        c = DASHBOARD_COLORS
        block = ttk.LabelFrame(
            parent,
            text=str(chart.get("title") or "График"),
            padding=(12, 10, 12, 12),
            style="Dash.TLabelframe",
        )
        block.grid(row=row, column=0, sticky=tk.EW, pady=(0, 10))
        block.columnconfigure(0, weight=1)
        caption = str(chart.get("caption") or "")
        kind = str(chart.get("kind") or "bar")
        if kind == "line":
            height = 280
        else:
            height = min(420, max(120, len(rows) * 28 + 34 + (20 if caption else 0)))
        canvas = tk.Canvas(
            block,
            height=height,
            background=c["card"],
            highlightthickness=0,
            bd=0,
        )
        canvas.grid(row=0, column=0, sticky=tk.EW)
        canvas.bind(
            "<Configure>",
            lambda event, cv=canvas, ch=chart: self._draw_dashboard_chart(cv, ch, event.width),
        )
        self._draw_dashboard_chart(canvas, chart, canvas.winfo_width() or 760)
        if caption:
            ttk.Label(
                block,
                text=caption,
                style="DashHint.TLabel",
                wraplength=1060,
            ).grid(row=1, column=0, sticky=tk.W, pady=(6, 0))

    def _draw_dashboard_chart(
        self,
        canvas: tk.Canvas,
        chart: dict[str, Any],
        width: int,
    ) -> None:
        """Выбирает тип отрисовки графика."""
        kind = str(chart.get("kind") or "bar")
        if kind == "line":
            self._draw_dashboard_line(canvas, chart, width)
        else:
            self._draw_dashboard_bars(canvas, chart, width)

    def _draw_dashboard_bars(
        self,
        canvas: tk.Canvas,
        chart: dict[str, Any],
        width: int,
    ) -> None:
        """Перерисовывает полосы диаграммы под текущую ширину."""
        rows = chart.get("rows") or []
        canvas.delete("all")
        c = DASHBOARD_COLORS
        total_width = max(320, int(width or 0))
        label_width = min(220, max(110, total_width // 4))
        has_secondary = any(item.get("secondary_width") is not None for item in rows)
        value_width = 240 if has_secondary else 96
        bar_width = max(60, total_width - label_width - value_width - 28)
        row_height = 28
        tone_colors = {
            "pass": c["good"],
            "fail": c["bad"],
            "pending": c["warn"],
            "neutral": c["accent"],
            "unknown": c["muted"],
            "ets": c["ets"],
        }
        for index, item in enumerate(rows):
            y = 18 + index * row_height
            canvas.create_text(
                10,
                y,
                anchor="w",
                text=str(item.get("label") or "—"),
                fill=c["ink"],
                font=(getattr(self, "font_family", "Segoe UI"), 9),
            )
            share = max(0.0, min(100.0, float(item.get("width") or 0)))
            x0 = 10 + label_width
            x1 = x0 + bar_width * share / 100
            secondary_share = item.get("secondary_width")
            if secondary_share is None:
                canvas.create_rectangle(
                    x0, y - 8, x0 + bar_width, y + 8, fill=c["track"], outline=""
                )
                color = tone_colors.get(str(item.get("tone") or ""), c["accent"])
                canvas.create_rectangle(
                    x0, y - 8, max(x0 + 2, x1), y + 8, fill=color, outline=""
                )
            else:
                secondary_share = max(0.0, min(100.0, float(secondary_share)))
                x2 = x0 + bar_width * secondary_share / 100
                canvas.create_rectangle(
                    x0, y - 8, x0 + bar_width, y - 1, fill=c["track"], outline=""
                )
                canvas.create_rectangle(
                    x0, y + 1, x0 + bar_width, y + 8, fill=c["track"], outline=""
                )
                color = tone_colors.get(str(item.get("tone") or ""), c["accent"])
                secondary_color = tone_colors.get(str(item.get("secondary_tone") or ""), c["ets"])
                canvas.create_rectangle(
                    x0, y - 8, max(x0 + 2, x1), y - 1, fill=color, outline=""
                )
                canvas.create_rectangle(
                    x0,
                    y + 1,
                    max(x0 + 2, x2),
                    y + 8,
                    fill=secondary_color,
                    outline="",
                )
            canvas.create_text(
                x0 + bar_width + 10,
                y,
                anchor="w",
                text=str(item.get("value") or "—"),
                fill=c["muted"],
                font=(getattr(self, "font_family", "Segoe UI"), 9),
            )
        target = chart.get("target")
        if target is not None:
            x = 10 + label_width + bar_width * float(target) / 100
            canvas.create_line(
                x, 8, x, 18 + len(rows) * row_height - 10,
                fill=c["warn"], dash=(5, 3), width=2,
            )
            canvas.create_text(x + 4, 10, anchor="nw", text="цель", fill=c["warn"], font=(getattr(self, "font_family", "Segoe UI"), 8))

    def _draw_dashboard_line(
        self,
        canvas: tk.Canvas,
        chart: dict[str, Any],
        width: int,
    ) -> None:
        """Рисует линейный/столбчатый график прогноза."""
        rows = chart.get("rows") or []
        canvas.delete("all")
        c = DASHBOARD_COLORS
        total_width = max(360, int(width or 0))
        h = max(220, int(canvas.winfo_height() or 260))
        left, right, top, bottom = 56, 18, 20, 44
        plot_w = max(120, total_width - left - right)
        plot_h = max(100, h - top - bottom)

        def to_num(value: Any) -> float | None:
            if value is None or value == "":
                return None
            if isinstance(value, (int, float)):
                return float(value)
            text = str(value).replace(" ", "").replace("\xa0", "").replace("%", "").replace(",", ".")
            try:
                return float(text)
            except ValueError:
                return None

        ys = []
        y2s = []
        for row in rows:
            y = to_num(row.get("y"))
            y2 = to_num(row.get("y2"))
            if y is not None:
                ys.append(y)
            if y2 is not None:
                y2s.append(y2)
        all_y = ys + y2s
        if not all_y:
            canvas.create_text(total_width / 2, h / 2, text="Нет числовых данных для графика", fill=c["muted"])
            return
        ymin = min(0.0, min(all_y))
        ymax = max(all_y)
        if ymax == ymin:
            ymax = ymin + 1.0
        span = ymax - ymin

        # Сетка помогает читать значения без подсказок наведения.
        for i in range(5):
            val = ymin + span * i / 4
            yy = top + plot_h - (val - ymin) / span * plot_h
            canvas.create_line(left, yy, left + plot_w, yy, fill=c["grid"])
            canvas.create_text(left - 8, yy, anchor="e", text=f"{val:,.0f}".replace(",", " "), fill=c["muted"], font=(getattr(self, "font_family", "Segoe UI"), 8))

        n = len(rows)
        step = plot_w / max(1, n)
        bar_w = max(6, min(48, step * 0.55))

        # Столбцы основного ряда: прогноз виден даже без линии тренда.
        coords = []
        coords2 = []
        for i, row in enumerate(rows):
            cx = left + step * i + step / 2
            y = to_num(row.get("y"))
            y2 = to_num(row.get("y2"))
            if y is not None:
                yy = top + plot_h - (y - ymin) / span * plot_h
                y0 = top + plot_h - (0 - ymin) / span * plot_h
                canvas.create_rectangle(cx - bar_w / 2, yy, cx + bar_w / 2, y0, fill=c["accent"], outline="")
                coords.append((cx, yy))
            if y2 is not None:
                yy2 = top + plot_h - (y2 - ymin) / span * plot_h
                coords2.append((cx, yy2))
            label = str(row.get("label") or "")
            if label and (n <= 18 or i % max(1, n // 10) == 0 or i == n - 1):
                canvas.create_text(cx, h - 10, anchor="n", text=label[-10:], fill=c["muted"], font=(getattr(self, "font_family", "Segoe UI"), 8))

        # Второй ряд (ETS или факт) рисуется линией для сравнения.
        if len(coords2) > 1:
            flat = [v for p in coords2 for v in p]
            canvas.create_line(*flat, fill=c["ets"], width=2, smooth=True)
            for x, y in coords2:
                canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=c["ets"], outline="")

        # Линия основного ряда показывает направление прогноза.
        if len(coords) > 1:
            flat = [v for p in coords for v in p]
            canvas.create_line(*flat, fill=c["accent2"], width=2, smooth=True)

        # Подписи рядов нужны, чтобы не путать ансамбль и ETS.
        lx = left + 6
        canvas.create_rectangle(lx, 6, lx + 12, 14, fill=c["accent"], outline="")
        canvas.create_text(lx + 16, 10, anchor="w", text=str(chart.get("y_label") or "Прогноз"), fill=c["ink"], font=(getattr(self, "font_family", "Segoe UI"), 8))
        if coords2:
            canvas.create_line(lx + 120, 10, lx + 136, 10, fill=c["ets"], width=2)
            canvas.create_text(lx + 140, 10, anchor="w", text=str(chart.get("y2_label") or "Сравнение"), fill=c["ink"], font=(getattr(self, "font_family", "Segoe UI"), 8))

    def _render_dashboard_table(
        self, parent: ttk.LabelFrame, rows: list[dict[str, Any]], row: int
    ) -> None:
        """Показывает таблицу с поиском, сортировкой и прокруткой."""
        c = DASHBOARD_COLORS
        if not rows:
            ttk.Label(parent, text="Нет данных", style="DashHint.TLabel").grid(
                row=row, column=0, sticky=tk.W
            )
            return
        columns = list(rows[0].keys())
        holder = ttk.Frame(parent, style="DashInner.TFrame")
        holder.grid(row=row, column=0, sticky=tk.NSEW)
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(1, weight=1)
        search = ttk.Frame(holder, style="DashInner.TFrame")
        search.grid(row=0, column=0, sticky=tk.EW, pady=(0, 6))
        ttk.Label(search, text="Поиск:", style="DashHint.TLabel").pack(side=tk.LEFT)
        query_var = tk.StringVar()
        entry = tk.Entry(
            search,
            textvariable=query_var,
            width=28,
            bg=c["card"],
            fg=c["ink"],
            insertbackground=c["ink"],
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=c["line"],
            highlightcolor=c["accent"],
        )
        entry.pack(side=tk.LEFT, padx=(6, 0), fill=tk.X, expand=True, ipady=4)
        _bind_tooltip(entry, "Фильтр строк по любому столбцу таблицы.", dashboard=True)
        table_holder = ttk.Frame(holder, style="DashInner.TFrame")
        table_holder.grid(row=1, column=0, sticky=tk.NSEW)
        table_holder.columnconfigure(0, weight=1)
        table_holder.rowconfigure(0, weight=1)
        tree = ttk.Treeview(
            table_holder,
            columns=columns,
            show="headings",
            height=min(12, max(3, len(rows))),
            style="Dash.Treeview",
        )
        vertical = ttk.Scrollbar(
            table_holder,
            orient=tk.VERTICAL,
            command=tree.yview,
            style="Dash.Vertical.TScrollbar",
        )
        horizontal = ttk.Scrollbar(
            table_holder,
            orient=tk.HORIZONTAL,
            command=tree.xview,
            style="Dash.Horizontal.TScrollbar",
        )
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.grid(row=0, column=0, sticky=tk.NSEW)
        vertical.grid(row=0, column=1, sticky=tk.NS)
        horizontal.grid(row=1, column=0, sticky=tk.EW)
        state: dict[str, Any] = {"sort": None, "reverse": False}
        tree.tag_configure("odd", background=c["card_alt"])
        tree.tag_configure("even", background=c["card"])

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
            messagebox.showinfo("Дашборд прогноза", f"HTML сохранён: {path}")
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
