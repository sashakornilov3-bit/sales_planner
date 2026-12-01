from __future__ import annotations

"""Тонкий Tkinter-интерфейс планировщика: вызывает только workflow."""

from pathlib import Path
from typing import Any, Callable

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from storage import ROOT, is_frozen
from workflow import (
    Result,
    run_baseline,
    run_disaggregate,
    run_export,
    run_forecast,
    run_full_cycle,
    run_ingest,
    run_ml_audit,
    run_ml_evaluate,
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
)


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
            }
            result = actions[name]()
            if name == "ml-train" and result.get("run_id"):
                self.ml_run_id_var.set(str(result["run_id"]))
            return result

        self._run(action)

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
