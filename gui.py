from __future__ import annotations

"""Тонкий Tkinter-интерфейс планировщика: вызывает только workflow."""

import webbrowser
from pathlib import Path
from typing import Any, Callable

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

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
            f"приёмка: {_display(acceptance.get('status')) or 'неизвестно'}",
            f"прогноз: {_display(run.get('forecast_status')) or 'неизвестно'}",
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
    audit = context.get("audit") or {}
    post_hoc = context.get("post_hoc") or {}
    reconciliation = context.get("reconciliation") or {}
    history = context.get("history") or {}
    data_quality = context.get("data_quality") or {}
    exclusions = context.get("exclusions") or {}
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
            "title": "Запуски",
            "rows": _table(
                context.get("runs"),
                [
                    ("run_id", "run_id"),
                    ("started", "Начат"),
                    ("finished", "Завершён"),
                    ("status", "Статус"),
                    ("acceptance", "Приёмка"),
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
                    ("Статус запуска", run.get("launch_status")),
                    ("Статус прогноза", run.get("forecast_status")),
                    ("Срез as_of", run.get("as_of")),
                    ("Метрика", run.get("metric")),
                    ("Кандидат", run.get("candidate")),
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
                    ("status", "Статус"),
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
            },
            {
                "title": "Топ-10 клиентов по прогнозу",
                "rows": _table(
                    forecast.get("by_client"),
                    [("client", "Клиент"), ("forecast", "Прогноз")],
                ),
            },
        ]

    audit_sections: list[dict[str, Any]] = [
        {
            "title": "Аудит утечек",
            "rows": summary_rows(
                [
                    ("Статус", audit.get("status")),
                    ("Причина", audit.get("reason")),
                    ("Блокирующие проверки", audit.get("blocking")),
                ]
            ),
        },
        {
            "title": "Проверки аудита",
            "rows": _table(
                audit.get("checks"),
                [("name", "Проверка"), ("status", "Статус")],
            ),
        },
        {
            "title": "Post-hoc признаки",
            "rows": summary_rows(
                [
                    ("Статус", post_hoc.get("status")),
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
                    ("status", "Статус"),
                ],
            ),
        },
        {
            "title": "Согласование иерархии",
            "rows": summary_rows(
                [
                    ("Статус", reconciliation.get("status")),
                    ("Метод", reconciliation.get("method")),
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
                    ("name", "Метрика"),
                    ("deviation", "Отклонение"),
                    ("status", "Статус"),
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
        """Создаёт окно с параметрами, кнопками, логом и строкой статуса."""
        super().__init__()
        self.settings = config
        self.title(self.settings["gui"]["title"])
        self.geometry(self.settings["gui"]["geometry"])
        self.status_var = tk.StringVar(value="Готово")
        self.dashboard_status_var = tk.StringVar(value="Дашборд не загружен")
        self.dashboard_window: tk.Toplevel | None = None
        self.dashboard_notebook: ttk.Notebook | None = None
        self.dashboard_context: dict[str, Any] = {}
        self.dashboard_html = ""
        self._build_widgets()

    def _add_field(
        self,
        parent: ttk.Frame,
        label: str,
        widget: tk.Widget,
        row: int,
        column: int,
    ) -> None:
        """Размещает подпись и поле в сетке параметров."""
        ttk.Label(parent, text=label).grid(row=row, column=column * 2, sticky=tk.W, padx=(0, 6))
        widget.grid(row=row, column=column * 2 + 1, sticky=tk.EW, padx=(0, 12), pady=2)
        parent.columnconfigure(column * 2 + 1, weight=1)

    def _build_widgets(self) -> None:
        """Собирает поля параметров, кнопки, лог и строку статуса."""
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)
        fields = ttk.LabelFrame(main, text="Параметры")
        fields.pack(fill=tk.X)
        defaults = self.settings["defaults"]
        self.input_var = tk.StringVar(value=self.settings["paths"]["input"])
        self.sheet_var = tk.StringVar(value=defaults.get("sheet", ""))
        self.weeks_var = tk.StringVar(value=str(defaults["weeks"]))
        self.metric_var = tk.StringVar(value=defaults["metric"])
        self.exclude_promo_var = tk.BooleanVar(value=False)
        self.method_var = tk.StringVar(value=defaults["method"])
        self.period_var = tk.StringVar(value=defaults["period"])
        self.horizon_var = tk.StringVar(value=defaults["horizon"])
        self.level_var = tk.StringVar(value=defaults["level"])
        self.version_var = tk.StringVar(value="")
        self.from_var = tk.StringVar(value=defaults["from_horizon"])
        self.to_var = tk.StringVar(value=defaults["to_horizon"])
        self.disagg_var = tk.StringVar(value=defaults["disaggregate_method"])
        self.checks_var = tk.StringVar(value=defaults["checks"])
        self.export_format_var = tk.StringVar(value=defaults["export_format"])
        self.ml_input_var = tk.StringVar(value=defaults.get("ml_input", ""))
        self.ml_config_var = tk.StringVar(value=defaults.get("ml_config", "configs/model.yaml"))
        self.ml_metric_var = tk.StringVar(value=defaults.get("ml_metric", "units"))
        self.ml_horizon_var = tk.StringVar(value=defaults.get("ml_horizon", "6w"))
        self.ml_level_var = tk.StringVar(value=defaults.get("ml_level", "sku,client,delivery_point"))
        self.ml_run_id_var = tk.StringVar(value=defaults.get("ml_run_id", ""))
        self.ml_output_var = tk.StringVar(value=defaults.get("ml_output", ""))
        self.ml_as_of_var = tk.StringVar(value=defaults.get("ml_as_of", ""))
        self.ml_seed_var = tk.StringVar(value=str(defaults.get("ml_seed", 42)))
        self.ml_segments_var = tk.StringVar(value=defaults.get("ml_segments", "client,category,region"))
        self.ml_checks_var = tk.StringVar(value=defaults.get("ml_checks", "point-in-time,group-overlap,post-hoc"))
        self._place_fields(fields)
        self._place_ml_fields(main)
        self._place_buttons(main)
        self.log = scrolledtext.ScrolledText(main, wrap=tk.NONE, height=10)
        self.log.pack(fill=tk.BOTH, expand=True, pady=(10, 4))
        ttk.Label(main, textvariable=self.status_var, anchor=tk.W).pack(fill=tk.X)

    def _place_fields(self, parent: ttk.Frame) -> None:
        """Заполняет сетку полей ввода."""
        defaults = self.settings["defaults"]
        self._add_field(parent, "Файл факта", ttk.Entry(parent, textvariable=self.input_var), 0, 0)
        self._add_field(
            parent,
            "Лист XLSX",
            ttk.Entry(parent, textvariable=self.sheet_var),
            0,
            1,
        )
        ttk.Button(parent, text="Обзор", command=self._browse_input).grid(
            row=0, column=4, sticky=tk.W
        )
        self._add_field(parent, "Недель истории", ttk.Entry(parent, textvariable=self.weeks_var), 1, 0)
        self._add_field(
            parent,
            "Метрика",
            ttk.Combobox(
                parent,
                textvariable=self.metric_var,
                values=list(self.settings["metric_aliases"]),
                state="readonly",
            ),
            1,
            1,
        )
        ttk.Checkbutton(
            parent, text="Без промо", variable=self.exclude_promo_var
        ).grid(row=1, column=4, sticky=tk.W)
        self._add_field(
            parent,
            "Метод сезонности",
            ttk.Combobox(
                parent,
                textvariable=self.method_var,
                values=[self.settings["seasonality"]["method"]],
                state="readonly",
            ),
            2,
            0,
        )
        self._add_field(
            parent,
            "Период",
            ttk.Combobox(
                parent,
                textvariable=self.period_var,
                values=[self.settings["seasonality"]["period"]],
                state="readonly",
            ),
            2,
            1,
        )
        self._add_field(
            parent,
            "Горизонт",
            ttk.Combobox(
                parent,
                textvariable=self.horizon_var,
                values=self.settings["horizons"]["implemented"],
                state="readonly",
            ),
            3,
            0,
        )
        self._add_field(parent, "Уровень", ttk.Entry(parent, textvariable=self.level_var), 3, 1)
        self._add_field(parent, "Версия", ttk.Entry(parent, textvariable=self.version_var), 4, 0)
        self._add_field(
            parent,
            "Из горизонта",
            ttk.Combobox(
                parent,
                textvariable=self.from_var,
                values=self.settings["horizons"]["implemented"],
                state="readonly",
            ),
            4,
            1,
        )
        self._add_field(
            parent,
            "В горизонт",
            ttk.Combobox(
                parent,
                textvariable=self.to_var,
                values=self.settings["horizons"]["implemented"],
                state="readonly",
            ),
            5,
            0,
        )
        self._add_field(
            parent,
            "Метод дезагрегации",
            ttk.Combobox(
                parent,
                textvariable=self.disagg_var,
                values=[self.settings["disaggregate"]["method"], self.settings["disaggregate"]["fallback"]],
                state="readonly",
            ),
            5,
            1,
        )
        self._add_field(parent, "Проверки", ttk.Entry(parent, textvariable=self.checks_var), 6, 0)
        self._add_field(
            parent,
            "Формат экспорта",
            ttk.Combobox(
                parent,
                textvariable=self.export_format_var,
                values=[defaults["export_format"]],
                state="readonly",
            ),
            6,
            1,
        )

    def _place_ml_fields(self, parent: ttk.Frame) -> None:
        """Размещает расширенные параметры и кнопки ML-команд."""
        frame = ttk.LabelFrame(parent, text="ML")
        frame.pack(fill=tk.X, pady=(10, 0))
        fields = (
            ("ML-файл", ttk.Entry(frame, textvariable=self.ml_input_var)),
            ("ML-метрика", ttk.Combobox(
                frame,
                textvariable=self.ml_metric_var,
                values=("units", "kg", "amount"),
                state="readonly",
            )),
            ("ML-горизонт", ttk.Combobox(
                frame,
                textvariable=self.ml_horizon_var,
                values=("1w", "3w", "6w"),
                state="readonly",
            )),
            ("ML-уровень", ttk.Entry(frame, textvariable=self.ml_level_var)),
            ("ML-run ID", ttk.Entry(frame, textvariable=self.ml_run_id_var)),
            ("ML-output", ttk.Entry(frame, textvariable=self.ml_output_var)),
            ("ML-as-of", ttk.Entry(frame, textvariable=self.ml_as_of_var)),
            ("ML-seed", ttk.Entry(frame, textvariable=self.ml_seed_var)),
            ("ML-segments", ttk.Entry(frame, textvariable=self.ml_segments_var)),
            ("ML-проверки", ttk.Entry(frame, textvariable=self.ml_checks_var)),
            ("ML-конфиг", ttk.Entry(frame, textvariable=self.ml_config_var)),
        )
        for index, (label, widget) in enumerate(fields):
            self._add_field(frame, label, widget, index // 3, index % 3)
        buttons = ttk.Frame(frame)
        buttons.grid(row=4, column=0, columnspan=7, sticky=tk.EW, pady=(6, 2))
        ttk.Button(buttons, text="Обзор ML", command=self._browse_ml_input).pack(
            side=tk.LEFT, padx=(0, 10)
        )
        for name, label in ML_COMMANDS:
            ttk.Button(
                buttons,
                text=label,
                command=lambda command=name: self._run_ml_command(command),
            ).pack(side=tk.LEFT, padx=2)
        ttk.Button(buttons, text="Дашборд", command=self._open_dashboard).pack(
            side=tk.LEFT, padx=(10, 2)
        )

    def _place_buttons(self, parent: ttk.Frame) -> None:
        """Размещает кнопки команд и полного цикла."""
        buttons = ttk.Frame(parent)
        buttons.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(buttons, text="Полный цикл", command=self._run_full_cycle).pack(side=tk.LEFT, padx=(0, 10))
        for name, label in COMMANDS:
            ttk.Button(
                buttons,
                text=label,
                command=lambda command=name: self._run_command(command),
            ).pack(side=tk.LEFT, padx=2)
        ttk.Button(buttons, text="Очистить лог", command=self._clear_log).pack(side=tk.RIGHT, padx=2)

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
        return {
            "input": self.input_var.get().strip(),
            "sheet": self.sheet_var.get().strip() or None,
            "weeks": weeks,
            "exclude_promo": bool(self.exclude_promo_var.get()),
            "metric": self.metric_var.get().strip(),
            "method": self.method_var.get().strip(),
            "period": self.period_var.get().strip(),
            "horizon": self.horizon_var.get().strip(),
            "level": self.level_var.get().strip(),
            "version_id": version or None,
            "from_horizon": self.from_var.get().strip(),
            "to_horizon": self.to_var.get().strip(),
            "disaggregate_method": self.disagg_var.get().strip(),
            "checks": self.checks_var.get().strip(),
            "export_format": self.export_format_var.get().strip(),
        }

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

        return {
            "config_path": value(self.ml_config_var) or "configs/model.yaml",
            "input_path": value(self.ml_input_var),
            "metric": value(self.ml_metric_var),
            "horizon": value(self.ml_horizon_var) or "6w",
            "level": value(self.ml_level_var),
            "run_id": value(self.ml_run_id_var),
            "output": value(self.ml_output_var),
            "as_of": value(self.ml_as_of_var),
            "seed": seed,
            "segments": value(self.ml_segments_var),
            "checks": value(self.ml_checks_var),
        }

    def _append_log(self, text: str) -> None:
        """Добавляет текст в лог и прокручивает к концу."""
        self.log.insert(tk.END, text)
        self.log.see(tk.END)

    def _clear_log(self) -> None:
        """Очищает лог результатов."""
        self.log.delete("1.0", tk.END)
        self.status_var.set("Готово")

    def _log_error(self, exc: Exception) -> None:
        """Показывает ошибку в диалоге и дублирует её в лог."""
        self._append_log(f"ОШИБКА: {exc}\n")
        messagebox.showerror("Ошибка данных", str(exc))
        self.status_var.set("Ошибка")

    def _run(self, action: Callable[[], Any]) -> None:
        """Выполняет действие, показывая результат или понятную ошибку."""
        self.status_var.set("Выполняется...")
        self.update_idletasks()
        try:
            result = action()
        except (ValueError, OSError, KeyError) as exc:
            self._log_error(exc)
            return
        except Exception as exc:
            if type(exc).__module__.startswith(("lightgbm", "pyarrow")):
                self._log_error(exc)
                return
            raise
        items = result if isinstance(result, list) else [result]
        for item in items:
            self._append_log(format_result(item))
        self.status_var.set("Готово")

    def _run_command(self, name: str) -> None:
        """Запускает отдельную команду по её имени."""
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

        self._run(action)

    def _run_ml_command(self, name: str) -> None:
        """Запускает отдельную ML-команду и обновляет run_id после обучения."""
        def action() -> Any:
            """Собирает ML-параметры и вызывает выбранную команду."""
            params = self._collect_ml_params()
            actions = {
                "ml-features": lambda: run_ml_features(
                    params["config_path"],
                    params["input_path"],
                    params["as_of"],
                    params["metric"],
                ),
                "ml-train": lambda: run_ml_train(
                    params["config_path"],
                    params["seed"],
                    params["input_path"],
                    params["metric"],
                ),
                "ml-evaluate": lambda: run_ml_evaluate(
                    params["config_path"],
                    params["run_id"],
                    params["segments"],
                ),
                "ml-predict": lambda: run_ml_predict(
                    params["config_path"],
                    params["run_id"],
                    params["horizon"],
                    params["level"],
                    params["input_path"],
                ),
                "ml-audit": lambda: run_ml_audit(
                    params["config_path"],
                    params["run_id"],
                    params["checks"],
                ),
                "ml-export": lambda: run_ml_export(
                    params["config_path"],
                    params["run_id"],
                    params["output"],
                    params["horizon"],
                ),
            }
            result = actions[name]()
            if name == "ml-train" and result.get("run_id"):
                self.ml_run_id_var.set(str(result["run_id"]))
            return result

        self._run(action)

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
        self.dashboard_window = window
        window.title("ML-дашборд")
        geometry = str(
            self.settings.get("gui", {}).get("dashboard_geometry", "1180x760")
        )
        window.geometry(geometry)
        window.minsize(900, 600)
        window.protocol("WM_DELETE_WINDOW", self._close_dashboard)
        toolbar = ttk.Frame(window, padding=(10, 8))
        toolbar.pack(fill=tk.X)
        ttk.Button(toolbar, text="Обновить", command=self._refresh_dashboard).pack(
            side=tk.LEFT
        )
        ttk.Button(
            toolbar, text="Сгенерировать HTML", command=self._export_dashboard
        ).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(
            toolbar, text="Открыть HTML", command=self._open_dashboard_html
        ).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(
            toolbar, textvariable=self.dashboard_status_var, anchor=tk.E
        ).pack(side=tk.RIGHT)
        notebook = ttk.Notebook(window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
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
        self.dashboard_context = context
        self.dashboard_html = ""
        self._render_dashboard(context)
        self.dashboard_status_var.set(dashboard_summary(context))

    def _render_dashboard(self, context: dict[str, Any]) -> None:
        """Заменяет содержимое вкладок данными выбранного запуска."""
        if self.dashboard_notebook is None:
            return
        for tab in self.dashboard_notebook.tabs():
            self.dashboard_notebook.forget(tab)
        for section in dashboard_sections(context):
            frame = ttk.Frame(self.dashboard_notebook, padding=8)
            self.dashboard_notebook.add(frame, text=str(section["title"]))
            self._render_dashboard_sections(frame, section.get("sections") or [])

    def _render_dashboard_sections(
        self, parent: ttk.Frame, sections: list[dict[str, Any]]
    ) -> None:
        """Размещает прокручиваемые таблицы разделов на вкладке."""
        canvas = tk.Canvas(parent, highlightthickness=0, borderwidth=0)
        scrollbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas)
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
                inner, text=str(section.get("title") or "Раздел"), padding=8
            )
            block.grid(row=index, column=0, sticky=tk.EW, padx=4, pady=(0, 8))
            block.columnconfigure(0, weight=1)
            row_index = 0
            caption = str(section.get("caption") or "")
            if caption:
                ttk.Label(block, text=caption, wraplength=1060).grid(
                    row=row_index, column=0, sticky=tk.W, pady=(0, 4)
                )
                row_index += 1
            self._render_dashboard_table(
                block, section.get("rows") or [], row_index
            )

    def _render_dashboard_table(
        self, parent: ttk.LabelFrame, rows: list[dict[str, Any]], row: int
    ) -> None:
        """Показывает одну таблицу раздела с прокруткой."""
        if not rows:
            ttk.Label(parent, text="Нет данных").grid(
                row=row, column=0, sticky=tk.W
            )
            return
        columns = list(rows[0].keys())
        holder = ttk.Frame(parent)
        holder.grid(row=row, column=0, sticky=tk.NSEW)
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)
        tree = ttk.Treeview(
            holder,
            columns=columns,
            show="headings",
            height=min(12, max(3, len(rows))),
        )
        vertical = ttk.Scrollbar(holder, orient=tk.VERTICAL, command=tree.yview)
        horizontal = ttk.Scrollbar(holder, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.grid(row=0, column=0, sticky=tk.NSEW)
        vertical.grid(row=0, column=1, sticky=tk.NS)
        horizontal.grid(row=1, column=0, sticky=tk.EW)
        for column in columns:
            tree.heading(column, text=column)
            tree.column(
                column,
                width=max(90, min(260, len(str(column)) * 9 + 40)),
                minwidth=70,
                stretch=True,
            )
        for item in rows:
            tree.insert(
                "",
                tk.END,
                values=[_display(item.get(column)) for column in columns],
            )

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
        self._run(lambda: run_full_cycle(self.settings, self._collect_params()))
