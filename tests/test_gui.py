from __future__ import annotations

"""Тесты графического интерфейса без требования графического дисплея."""

import sys
import unittest
from pathlib import Path
from unittest.mock import ANY, Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui import (
    App,
    DASHBOARD_COLORS,
    DASHBOARD_TABS,
    FIELD_HINTS,
    ML_BUTTON_HINTS,
    ML_COMMANDS,
    choose_font,
    choose_theme,
    dashboard_sections,
    dashboard_summary,
    format_result,
    launch,
    normalize_slice_text,
    shift_slice_text,
)
from planner import build_parser
from src import dashboard_view
from storage import load_config


def fake_var(value: object) -> Mock:
    """Создаёт заглушку tkinter-переменной с заданным значением."""
    variable = Mock()
    variable.get.return_value = value
    return variable


def run_ml_sync(app: App, name: str) -> None:
    """Запускает ML-команду с синхронной заменой фонового потока."""
    def fake_thread(*_args: object, **kwargs: object) -> Mock:
        handle = Mock()
        handle.start.side_effect = kwargs["target"]
        return handle

    with patch("gui.threading.Thread", side_effect=fake_thread):
        app._run_ml_command(name)


class GuiTests(unittest.TestCase):
    """Проверяет запуск, сбор параметров и форматирование лога."""

    def test_field_hints_cover_all_parameters(self) -> None:
        """У каждого параметра GUI есть непустая подсказка."""
        expected = {
            "Файл факта",
            "Лист XLSX",
            "Недель истории",
            "Метрика",
            "Метод сезонности",
            "Период",
            "Исключить промо",
            "Горизонт",
            "Уровень",
            "Версия",
            "Проверки",
            "Из горизонта",
            "В горизонт",
            "Метод дезагрегации",
            "Формат экспорта",
            "Файл данных",
            "Что считать",
            "Горизонт прогноза",
            "Уровень прогноза",
            "Номер запуска (run ID)",
            "Куда сохранить Excel",
            "Дата среза (as-of)",
            "Seed (повторяемость)",
            "Сегменты качества",
            "Проверки утечек",
            "Режим работы",
            "Файл настроек (конфиг)",
            "Режим промо",
            "Источник промо-профиля",
            "Окно профиля, дней",
            "Коррекция смещения",
            "Окно коррекции, фолдов",
            "Макс. коррекция",
            "Ансамбль ETS",
            "Вес ETS (фикс.)",
        }
        self.assertEqual(set(FIELD_HINTS), expected)
        self.assertTrue(all(text.strip() for text in FIELD_HINTS.values()))

    def test_ml_button_hints_cover_command_buttons(self) -> None:
        """У ML-кнопок есть краткие непустые пояснения для наведения."""
        expected = {
            "Обзор…",
            "Получить прогноз",
            "Сохранить в Excel",
            "Проверить план на месяц (<5%)",
            "Пол WAPE (диагностика)",
            "Показать расширенные настройки",
            "Обзор ML",
            "Обзор файла данных",
            "1. Подготовить данные",
            "2. Обучить модель",
            "2b. Hurdle (HOLD)",
            "2c. WAPE-fast (HOLD)",
            "2d. Routing (HOLD)",
            "3. Сравнить с ETS",
            "4. Проверить качество",
            "4b. Promo/nonpromo раздельно",
            "5. KPI портфель×месяц",
            "6. Сделать прогноз",
            "7. Проверить утечки",
            "8. Выгрузить в Excel",
            "9. Диагностика пола WAPE",
            "Смещение после среза",
            "Не учитывать промо",
            "Учитывать промо по истории",
        }
        self.assertEqual(set(ML_BUTTON_HINTS), expected)
        self.assertTrue(all(text.strip() for text in ML_BUTTON_HINTS.values()))

    def test_ml_config_preset_sync_and_apply(self) -> None:
        """Профиль ML-конфига переключает путь и синхронизируется с ручным вводом."""
        app = App.__new__(App)
        app.ml_config_var = fake_var("configs/model.yaml")
        app.ml_config_preset_var = fake_var("")

        app._sync_ml_config_preset()
        app.ml_config_preset_var.set.assert_called_once_with("Старый дневной режим")

        app.ml_config_preset_var = fake_var("Recovery reference (hierarchical; требует проверки)")
        app.ml_config_var = fake_var("")
        app._sync_ml_config_preset = Mock()
        app._on_ml_config_preset()
        app.ml_config_var.set.assert_called_once_with("configs/model_hierarchical.yaml")
        app._sync_ml_config_preset.assert_called_once_with()

    def test_promo_preset_buttons_switch_without_running(self) -> None:
        """Кнопки промо меняют режим и профиль, но не запускают ML."""
        app = App.__new__(App)
        app.ml_promo_mode_var = fake_var("")
        app.ml_promo_profile_var = fake_var("")
        app._run_ml_command = Mock()

        app._set_ml_promo_preset("legacy")
        app.ml_promo_mode_var.set.assert_called_once_with("Обычный расчёт (без отдельного учёта промо)")
        app.ml_promo_profile_var.set.assert_called_once_with("Не использовать промо-профиль")

        app.ml_promo_mode_var.reset_mock()
        app.ml_promo_profile_var.reset_mock()
        app._set_ml_promo_preset("separate_models")
        app.ml_promo_mode_var.set.assert_called_once_with(
            "Учитывать промо отдельно (по истории)"
        )
        app.ml_promo_profile_var.set.assert_called_once_with("Брать промо из истории")
        app._run_ml_command.assert_not_called()

    def test_choose_theme_prefers_native_windows(self) -> None:
        """На Windows выбирается vista, иначе используется clam."""
        self.assertEqual(choose_theme(("clam", "vista"), "win32"), "vista")
        self.assertEqual(choose_theme(("clam", "default"), "win32"), "clam")
        self.assertEqual(choose_theme(("default",), "linux"), "default")

    def test_choose_font_returns_first_available_family(self) -> None:
        """Шрифт выбирается без учёта регистра с безопасным fallback."""
        self.assertEqual(
            choose_font(("segoe ui", "consolas"), ("Segoe UI Variable", "Segoe UI")),
            "segoe ui",
        )
        self.assertEqual(choose_font(("Arial",), ("Segoe UI", "Arial")), "Arial")

    def test_format_result_contains_all_blocks(self) -> None:
        """В лог попадают таблица, примечания и предупреждения."""
        text = format_result(
            {
                "title": "Проверка",
                "rows": [{"метрика": "units", "строк": 3}],
                "notes": ["Итог: pass"],
                "warnings": ["мало данных"],
            }
        )
        self.assertIn("Проверка", text)
        self.assertIn("метрика | строк", text)
        self.assertIn("units | 3", text)
        self.assertIn("Итог: pass", text)
        self.assertIn("ПРЕДУПРЕЖДЕНИЕ: мало данных", text)

    def test_dashboard_sections_cover_all_static_tabs(self) -> None:
        """Нативный дашборд повторяет разделы HTML-снимка и добавляет обзор."""
        context = {
            "runs": [{"run_id": "abc123", "acceptance": "PASS", "sampled": "да"}],
            "run": {
                "run_id": "abc123",
                "forecast_status": "ok",
                "sampled": False,
                "warnings": [],
            },
            "acceptance": {
                "status": "PASS",
                "checks": [{"name": "WAPE", "status": "PASS"}],
                "reasons": [],
            },
            "overall": {"lightgbm": {"wape_display": "10%"}},
            "folds": [{"fold": 1, "lgbm_wape": "10%"}],
            "segments": {"rows": [{"label": "client"}], "total": 1},
            "feature_importance": {"rows": [], "shown": 0, "total": 0, "reason": "нет"},
            "coverage": {
                "by_fold": [{"fold": 1, "value": "80.0%", "raw": 0.8}],
                "overall": "80.0%",
                "target": "80.0%",
                "target_raw": 0.8,
            },
            "forecast": {
                "by_date": [{"date": "2026-01-05", "forecast": "1"}],
                "by_client": [{"client": "Клиент", "forecast": "1"}],
                "reason": "",
                "ets_weekly": [
                    {
                        "week": 1,
                        "week_start": "2026-01-05",
                        "week_end": "2026-01-11",
                        "lgbm": "100",
                        "ets": "120",
                        "lgbm_value": 100.0,
                        "ets_value": 120.0,
                    }
                ],
                "ets_total": "120",
                "ets_reason": "",
            },
            "audit": {"status": "PASS", "checks": [{"name": "target", "status": "ok"}]},
            "post_hoc": {"status": "PASS", "rows": [], "errors": []},
            "reconciliation": {"status": "PASS", "deviations": []},
            "history": {"available": "600", "sufficient": True},
            "data_quality": {"rows": [], "sampled": False},
            "exclusions": {"rows": [], "info": ""},
            "manifest": {"run_id": "abc123", "python": "3"},
            "manifest_path": "data/manifests/abc123.json",
            "limitations": ["ETS-бенчмарк не рассчитан"],
            "questions": ["Запустить ETS-бенчмарк на тех же фолдах."],
            "metrics": [
                {"metric": "wape", "value": 0.2, "segment": "overall", "fold": None}
            ],
            "hashes": [{"name": "src_sha256", "value": "a" * 64}],
            "environment": [{"name": "Python", "value": "3"}],
            "artifacts": [{"kind": "forecast", "path": "data/f.parquet"}],
            "decisions": [{"decision": "approve", "basis": "manual"}],
        }
        tabs = dashboard_sections(context)
        self.assertEqual([tab["title"] for tab in tabs], list(DASHBOARD_TABS))
        self.assertEqual(tabs[0]["title"], "Обзор")
        self.assertTrue(
            any(section.get("chart", {}).get("rows") for section in tabs[0]["sections"]),
            "первая вкладка должна открываться с графиками",
        )
        titles = {
            section["title"]
            for tab in tabs
            for section in tab["sections"]
        }
        for title in (
            "Сводка запуска",
            "Почему WAPE высокий",
            "Прогноз по датам",
            "Качество по фолдам",
            "Запуски",
            "Средние метрики",
            "Фолды",
            "Сегменты",
            "Важность признаков",
            "Покрытие интервалов",
            "Метрики реестра",
            "Сумма по датам",
            "ETS, недельные итоги",
            "Аудит утечек",
            "Post-hoc детали",
            "Согласование иерархии",
            "Паспорт источника",
            "Исключённые строки",
            "Ограничения",
            "Открытые вопросы",
            "Паспортные хеши",
            "Содержимое манифеста",
            "Артефакты реестра",
            "Решения человека",
        ):
            self.assertIn(title, titles)
        coverage_section = next(
            section
            for tab in tabs
            for section in tab["sections"]
            if section["title"] == "Покрытие интервалов"
        )
        self.assertEqual(coverage_section["chart"]["rows"][0]["width"], 80.0)
        cause_section = next(
            section
            for tab in tabs
            for section in tab["sections"]
            if section["title"] == "Почему WAPE высокий"
        )
        self.assertTrue(cause_section["rows"])
        self.assertIn("Причина", cause_section["rows"][0])
        self.assertIn("abc123", dashboard_summary(context))
        self.assertIn("PASS", dashboard_summary(context))

    def test_dashboard_light_theme_and_line_charts(self) -> None:
        """Дашборд использует светлую палитру и линейный график прогноза."""
        self.assertEqual(DASHBOARD_COLORS["bg"], "#f4f7fb")
        self.assertEqual(DASHBOARD_COLORS["ink"], "#1b1b1b")
        self.assertEqual(DASHBOARD_COLORS["card"], "#ffffff")
        chart = dashboard_view.forecast_volume_chart(
            {"by_date": [{"date": "2026-01-05", "forecast": 12}]}
        )
        self.assertEqual(chart["kind"], "line")
        self.assertEqual(chart["rows"][0]["y"], 12)

    def test_dashboard_chart_dispatch(self) -> None:
        """Тип графика выбирает подходящий метод отрисовки."""
        app = App.__new__(App)
        canvas = Mock()
        with (
            patch.object(app, "_draw_dashboard_line") as line,
            patch.object(app, "_draw_dashboard_bars") as bars,
        ):
            app._draw_dashboard_chart(canvas, {"kind": "line"}, 640)
            app._draw_dashboard_chart(canvas, {"kind": "bar"}, 640)
        line.assert_called_once_with(canvas, {"kind": "line"}, 640)
        bars.assert_called_once_with(canvas, {"kind": "bar"}, 640)

    def test_refresh_dashboard_logs_unexpected_render_error(self) -> None:
        """Неожиданная ошибка отрисовки не оставляет статус «Загрузка...»."""
        app = App.__new__(App)
        app.ml_config_var = fake_var("configs/model.yaml")
        app.ml_run_id_var = fake_var("")
        app.dashboard_status_var = Mock()
        app.dashboard_notebook = Mock()
        app.dashboard_window = None
        app.update_idletasks = Mock()
        app._append_log = Mock()
        context = {"selected": "abc123"}
        with (
            patch("gui.load_dashboard", return_value=context),
            patch.object(app, "_render_dashboard", side_effect=RuntimeError("boom")),
            patch("gui.messagebox.showerror") as showerror,
        ):
            app._refresh_dashboard()
        self.assertEqual(
            app.dashboard_status_var.set.call_args.args[0], "Ошибка отрисовки"
        )
        self.assertIn(
            "ОШИБКА ОТРИСОВКИ ДАШБОРДА: boom",
            app._append_log.call_args_list[0].args[0],
        )
        self.assertIn("RuntimeError: boom", app._append_log.call_args_list[1].args[0])
        showerror.assert_called_once()

    def test_refresh_dashboard_selects_first_tab(self) -> None:
        """После успешной отрисовки выбирается первая вкладка и статус обновляется."""
        app = App.__new__(App)
        app.ml_config_var = fake_var("configs/model.yaml")
        app.ml_run_id_var = fake_var("")
        app.dashboard_status_var = Mock()
        app.dashboard_notebook = Mock()
        app.dashboard_notebook.tabs.return_value = ["tab"]
        app.dashboard_window = Mock()
        app.dashboard_window.winfo_exists.return_value = True
        app.update_idletasks = Mock()
        app._append_log = Mock()
        with (
            patch("gui.load_dashboard", return_value={"selected": "abc123"}),
            patch.object(app, "_render_dashboard") as render,
            patch("gui.dashboard_summary", return_value="run_id: abc123"),
        ):
            app._refresh_dashboard()
        render.assert_called_once()
        app.dashboard_notebook.select.assert_called_once_with(0)
        app.dashboard_window.update_idletasks.assert_called_once_with()
        self.assertEqual(
            app.dashboard_status_var.set.call_args.args[0], "run_id: abc123"
        )

    def test_launch_creates_app_and_starts_loop(self) -> None:
        """Запуск создаёт окно и вызывает mainloop."""
        config = load_config()
        with patch("gui.App") as app_class:
            launch(config)
        app_class.assert_called_once_with(config)
        app_class.return_value.mainloop.assert_called_once_with()

    def test_collect_params_normalizes_weeks_and_version(self) -> None:
        """Число недель преобразуется в int, пустая версия становится None."""
        app = App.__new__(App)
        app.input_var = fake_var("data/sales_fact.csv")
        app.sheet_var = fake_var(" Данные ")
        app.weeks_var = fake_var(" 7 ")
        app.metric_var = fake_var("units")
        app.exclude_promo_var = fake_var(True)
        app.method_var = fake_var("ratio")
        app.period_var = fake_var("weekly")
        app.horizon_var = fake_var("6w")
        app.level_var = fake_var("sku,client")
        app.version_var = fake_var(" ")
        app.from_var = fake_var("6w")
        app.to_var = fake_var("3w")
        app.disagg_var = fake_var("proportional")
        app.checks_var = fake_var("hierarchy,sums")
        app.export_format_var = fake_var("xlsx")
        params = app._collect_params()
        self.assertEqual(params["weeks"], 7)
        self.assertTrue(params["exclude_promo"])
        self.assertEqual(params["sheet"], "Данные")
        self.assertIsNone(params["version_id"])
        app.sheet_var.get.return_value = " "
        self.assertIsNone(app._collect_params()["sheet"])

    def test_slice_input_accepts_iso_and_russian_date(self) -> None:
        """Дата среза принимает ISO и ДД.ММ.ГГГГ, а стрелки меняют день."""
        self.assertEqual(normalize_slice_text("2026-06-01"), "2026-06-01")
        self.assertEqual(normalize_slice_text("01.06.2026"), "2026-06-01")
        self.assertIsNone(normalize_slice_text(" "))
        self.assertEqual(shift_slice_text("2026-06-01", 1), "2026-06-02")
        self.assertEqual(shift_slice_text("01.06.2026", -1), "2026-05-31")
        with self.assertRaises(ValueError):
            normalize_slice_text("01/06/2026")

    def test_collect_params_accepts_russian_labels(self) -> None:
        """Русские подписи в GUI преобразуются в канонические токены."""
        app = App.__new__(App)
        app.input_var = fake_var("data/sales_fact.csv")
        app.sheet_var = fake_var("")
        app.weeks_var = fake_var("52")
        app.metric_var = fake_var("Штуки")
        app.exclude_promo_var = fake_var(False)
        app.method_var = fake_var("Отношение к средней")
        app.period_var = fake_var("По неделям")
        app.horizon_var = fake_var("6 недель")
        app.level_var = fake_var("Номенклатура, Клиент")
        app.version_var = fake_var("")
        app.from_var = fake_var("6 недель")
        app.to_var = fake_var("3 недели")
        app.disagg_var = fake_var("Пропорционально")
        app.checks_var = fake_var("Иерархия, Суммы")
        app.export_format_var = fake_var("Excel (XLSX)")
        params = app._collect_params()
        self.assertEqual(params["metric"], "units")
        self.assertEqual(params["method"], "ratio")
        self.assertEqual(params["period"], "weekly")
        self.assertEqual(params["horizon"], "6w")
        self.assertEqual(params["level"], "sku,client")
        self.assertEqual(params["from_horizon"], "6w")
        self.assertEqual(params["to_horizon"], "3w")
        self.assertEqual(params["disaggregate_method"], "proportional")
        self.assertEqual(params["checks"], "hierarchy,sums")
        self.assertEqual(params["export_format"], "xlsx")

    def test_collect_ml_params_normalizes_seed_and_empty_fields(self) -> None:
        """ML-параметры приводят seed к int, а пустые поля — к None."""
        app = App.__new__(App)
        app.ml_input_var = fake_var(" data.parquet ")
        app.ml_config_var = fake_var(" ")
        app.ml_metric_var = fake_var("kg")
        app.ml_horizon_var = fake_var("6w")
        app.ml_level_var = fake_var("sku,client")
        app.ml_run_id_var = fake_var(" ")
        app.ml_output_var = fake_var(" ")
        app.ml_as_of_var = fake_var("")
        app.ml_seed_var = fake_var(" 7 ")
        app.ml_segments_var = fake_var("client")
        app.ml_checks_var = fake_var("target")
        params = app._collect_ml_params()
        self.assertEqual(params["seed"], 7)
        self.assertIsNone(params["run_id"])
        self.assertIsNone(params["output"])
        self.assertIsNone(params["as_of"])
        self.assertEqual(params["config_path"], "configs/model_hierarchical.yaml")
        self.assertEqual(params["input_path"], "data.parquet")

    def test_collect_ml_params_accepts_russian_labels_and_date(self) -> None:
        """ML-поля принимают русские подписи и дату в ДД.ММ.ГГГГ."""
        app = App.__new__(App)
        app.ml_input_var = fake_var("")
        app.ml_config_var = fake_var("configs/model.yaml")
        app.ml_metric_var = fake_var("Килограммы")
        app.ml_horizon_var = fake_var("3 недели")
        app.ml_level_var = fake_var("Номенклатура, Клиент, Адрес доставки")
        app.ml_run_id_var = fake_var("abc123")
        app.ml_output_var = fake_var("")
        app.ml_as_of_var = fake_var("01.06.2026")
        app.ml_seed_var = fake_var("42")
        app.ml_segments_var = fake_var("Клиент, Категория, Область")
        app.ml_checks_var = fake_var(
            "Данные на момент прогноза, Пересечение групп"
        )
        app.ml_promo_mode_var = fake_var("Учитывать промо отдельно (по истории)")
        app.ml_promo_profile_var = fake_var("Считать будущие промо нулевыми")
        params = app._collect_ml_params()
        self.assertEqual(params["metric"], "kg")
        self.assertEqual(params["horizon"], "3w")
        self.assertEqual(params["level"], "sku,client,delivery_point")
        self.assertEqual(params["as_of"], "2026-06-01")
        self.assertEqual(params["segments"], "client,category,region")
        self.assertEqual(params["checks"], "point-in-time,group-overlap")
        self.assertEqual(params["overrides"]["promo_mode"], "separate_models")
        self.assertEqual(params["overrides"]["promo_profile_source"], "zero")

    def test_ml_commands_are_registered(self) -> None:
        """В GUI зарегистрированы все отдельные ML-кнопки."""
        self.assertEqual(
            [name for name, _ in ML_COMMANDS],
            [
                "ml-features",
                "ml-train",
                "ml-train-hurdle",
                "ml-train-wape-fast",
                "ml-train-best-wape",
                "ml-ets",
                "ml-evaluate",
                "ml-promo-split",
                "ml-monthly-backtest",
                "ml-predict",
                "ml-audit",
                "ml-export",
                "ml-noise-floor",
            ],
        )

    def test_run_ml_train_fills_run_id_and_logs(self) -> None:
        """После ML-обучения run_id попадает в поле, результат — в лог."""
        app = App.__new__(App)
        app.ml_input_var = fake_var("")
        app.ml_config_var = fake_var("configs/model.yaml")
        app.ml_metric_var = fake_var("units")
        app.ml_horizon_var = fake_var("6w")
        app.ml_level_var = fake_var("sku,client")
        app.ml_run_id_var = fake_var("")
        app.ml_output_var = fake_var("")
        app.ml_as_of_var = fake_var("")
        app.ml_seed_var = fake_var("42")
        app.ml_segments_var = fake_var("client")
        app.ml_checks_var = fake_var("target")
        app.status_var = Mock()
        app.update_idletasks = Mock()
        app._append_log = Mock()
        payload = {
            "title": "ML-обучение",
            "rows": [{"run_id": "abc123"}],
            "warnings": [],
            "notes": [],
            "run_id": "abc123",
        }
        with patch("gui.run_ml_train", return_value=payload) as run:
            run_ml_sync(app, "ml-train")
        self.assertEqual(
            run.call_args.kwargs["overrides"],
            {
                "promo_mode": "separate_models",
                "promo_profile_source": "none",
                "promo_profile_window_days": 56,
                "bias_correction_enabled": False,
                "bias_correction_folds": 2,
                "bias_correction_clip_max": 1.3,
                "ensemble_enabled": False,
                "ensemble_weight_mode": "fixed",
                "ensemble_fixed_weight": 0.35,
            },
        )
        app.ml_run_id_var.set.assert_called_once_with("abc123")
        self.assertIn("ML-обучение", app._append_log.call_args.args[0])

    def test_run_ml_quick_forecast_uses_workflow_and_fills_run_id(self) -> None:
        """Быстрая кнопка обучает модель и строит прогноз одним действием."""
        app = App.__new__(App)
        app.ml_input_var = fake_var("data/sales.xlsx")
        app.ml_config_var = fake_var("configs/model_hierarchical.yaml")
        app.ml_metric_var = fake_var("units")
        app.ml_horizon_var = fake_var("6w")
        app.ml_level_var = fake_var("sku,client,delivery_point")
        app.ml_run_id_var = fake_var("")
        app.ml_output_var = fake_var("")
        app.ml_as_of_var = fake_var("")
        app.ml_seed_var = fake_var("42")
        app.ml_segments_var = fake_var("client")
        app.ml_checks_var = fake_var("target")
        app.ml_promo_mode_var = fake_var("Учитывать промо отдельно (по истории)")
        app.ml_promo_profile_var = fake_var("Брать промо из истории")
        app.ml_promo_window_var = fake_var("56")
        app.status_var = Mock()
        app.update_idletasks = Mock()
        app._append_log = Mock()
        app._log_error = Mock()
        app._set_busy = Mock()
        app._set_progress = Mock()
        app._start_ml_job = Mock()
        app._run_ml_quick_forecast()
        app._start_ml_job.assert_called_once()
        args = app._start_ml_job.call_args.args
        self.assertEqual(args[0], "ml-quick-forecast")
        self.assertEqual(args[1], "Получение прогноза")

    def test_run_ml_ets_uses_workflow_and_fills_run_id(self) -> None:
        """Кнопка ML-ETS вызывает workflow и заполняет run_id для продолжения."""
        app = App.__new__(App)
        app.ml_input_var = fake_var("data.parquet")
        app.ml_config_var = fake_var("configs/model.yaml")
        app.ml_metric_var = fake_var("units")
        app.ml_horizon_var = fake_var("6w")
        app.ml_level_var = fake_var("")
        app.ml_run_id_var = fake_var("abc123")
        app.ml_output_var = fake_var("")
        app.ml_as_of_var = fake_var("")
        app.ml_seed_var = fake_var("42")
        app.ml_segments_var = fake_var("")
        app.ml_checks_var = fake_var("")
        app.status_var = Mock()
        app.update_idletasks = Mock()
        app._append_log = Mock()
        payload = {
            "title": "ETS-бенчмарк",
            "rows": [{"run_id": "abc123"}],
            "warnings": [],
            "notes": [],
            "run_id": "abc123",
            "output": "data/evaluations/abc123_ets.json",
        }
        with patch("gui.run_ml_ets", return_value=payload) as run:
            run_ml_sync(app, "ml-ets")
        run.assert_called_once_with(
            "configs/model.yaml",
            "abc123",
            "data.parquet",
            progress=ANY,
        )
        app.ml_run_id_var.set.assert_called_once_with("abc123")
        self.assertIn("ETS-бенчмарк", app._append_log.call_args.args[0])

    def test_run_ml_train_updates_progress_and_finishes(self) -> None:
        """Callback обучения обновляет прогресс, а завершение даёт 100%."""
        app = App.__new__(App)
        app.ml_input_var = fake_var("")
        app.ml_config_var = fake_var("configs/model.yaml")
        app.ml_metric_var = fake_var("units")
        app.ml_horizon_var = fake_var("6w")
        app.ml_level_var = fake_var("")
        app.ml_run_id_var = fake_var("")
        app.ml_output_var = fake_var("")
        app.ml_as_of_var = fake_var("")
        app.ml_seed_var = fake_var("42")
        app.ml_segments_var = fake_var("")
        app.ml_checks_var = fake_var("")
        app.status_var = Mock()
        app.update_idletasks = Mock()
        app.progress_var = fake_var(0.0)
        app.progress_text_var = fake_var("")
        app._append_log = Mock()
        payload = {
            "title": "ML-обучение",
            "rows": [{"run_id": "abc123"}],
            "warnings": [],
            "notes": [],
            "run_id": "abc123",
        }

        def train(*_args: object, **kwargs: object) -> dict[str, object]:
            kwargs["progress"](37, "ML-обучение: fold 2/4")
            return payload

        with patch("gui.run_ml_train", side_effect=train):
            run_ml_sync(app, "ml-train")
        values = [call.args[0] for call in app.progress_var.set.call_args_list]
        self.assertIn(37.0, values)
        self.assertEqual(values[-1], 100.0)
        self.assertEqual(
            app.progress_text_var.set.call_args.args[0], "2. Обучить модель: готово"
        )
        self.assertIsNone(app._ml_queue)

    def test_run_ml_invalid_params_are_logged_before_background_job(self) -> None:
        """Ошибка сбора ML-параметров не запускает фоновый поток."""
        app = App.__new__(App)
        app._ml_queue = None
        app._collect_ml_params = Mock(side_effect=ValueError("ML-seed должен быть целым числом"))
        app._log_error = Mock()
        with patch("gui.run_ml_train") as run:
            app._run_ml_command("ml-train")
        app._log_error.assert_called_once()
        run.assert_not_called()
        self.assertIsNone(app._ml_queue)

    def test_run_ml_error_is_logged(self) -> None:
        """Ошибка ML-команды дублируется в лог и диалог."""
        app = App.__new__(App)
        app.ml_run_id_var = fake_var("")
        app.ml_output_var = fake_var("")
        app.ml_input_var = fake_var("")
        app.ml_config_var = fake_var("configs/model.yaml")
        app.ml_metric_var = fake_var("units")
        app.ml_horizon_var = fake_var("6w")
        app.ml_level_var = fake_var("")
        app.ml_as_of_var = fake_var("")
        app.ml_seed_var = fake_var("42")
        app.ml_segments_var = fake_var("")
        app.ml_checks_var = fake_var("")
        app.status_var = Mock()
        app.update_idletasks = Mock()
        app._append_log = Mock()
        with (
            patch("gui.run_ml_features", side_effect=ValueError("нет данных")),
            patch("gui.messagebox.showerror") as showerror,
        ):
            run_ml_sync(app, "ml-features")
        self.assertIn("ОШИБКА: нет данных", app._append_log.call_args.args[0])
        showerror.assert_called_once()

    def test_run_ml_export_passes_output_and_horizon(self) -> None:
        """Кнопка ML-экспорт передаёт путь и горизонт в оркестратор."""
        app = App.__new__(App)
        app.ml_input_var = fake_var("")
        app.ml_config_var = fake_var("configs/model.yaml")
        app.ml_metric_var = fake_var("units")
        app.ml_horizon_var = fake_var("3w")
        app.ml_level_var = fake_var("sku,client")
        app.ml_run_id_var = fake_var("abc123")
        app.ml_output_var = fake_var(" exports/ml_abc123.xlsx ")
        app.ml_as_of_var = fake_var("")
        app.ml_seed_var = fake_var("42")
        app.ml_segments_var = fake_var("client")
        app.ml_checks_var = fake_var("target")
        app.status_var = Mock()
        app.update_idletasks = Mock()
        app._append_log = Mock()
        payload = {
            "title": "ML-экспорт",
            "rows": [{"run_id": "abc123"}],
            "warnings": [],
            "notes": [],
            "output": "exports/ml_abc123.xlsx",
        }
        with patch("gui.run_ml_export", return_value=payload) as run:
            run_ml_sync(app, "ml-export")
        run.assert_called_once_with(
            "configs/model.yaml",
            "abc123",
            "exports/ml_abc123.xlsx",
            "3w",
            progress=ANY,
            overrides={
                "promo_mode": "separate_models",
                "promo_profile_source": "none",
                "promo_profile_window_days": 56,
                "bias_correction_enabled": False,
                "bias_correction_folds": 2,
                "bias_correction_clip_max": 1.3,
                "ensemble_enabled": False,
                "ensemble_weight_mode": "fixed",
                "ensemble_fixed_weight": 0.35,
            },
        )
        self.assertIn("ML-экспорт", app._append_log.call_args.args[0])

    def test_run_ml_monthly_backtest_ignores_run_id(self) -> None:
        """KPI портфель×месяц считается по факту и не привязан к запуску."""
        app = App.__new__(App)
        app.ml_input_var = fake_var("")
        app.ml_config_var = fake_var("configs/model.yaml")
        app.ml_metric_var = fake_var("units")
        app.ml_horizon_var = fake_var("6w")
        app.ml_level_var = fake_var("sku,client")
        app.ml_run_id_var = fake_var("abc123")
        app.ml_output_var = fake_var("")
        app.ml_as_of_var = fake_var("")
        app.ml_seed_var = fake_var("42")
        app.ml_segments_var = fake_var("client")
        app.ml_checks_var = fake_var("")
        app.status_var = Mock()
        app.update_idletasks = Mock()
        app._append_log = Mock()
        payload = {
            "title": "Monthly backtest",
            "rows": [{"уровень": "портфель × месяц", "Статус": "PASS"}],
            "warnings": [],
            "notes": ["Отчёт: data/evaluations/monthly_aggregate_monthly.json"],
        }
        with patch("gui.run_ml_monthly_backtest", return_value=payload) as run:
            run_ml_sync(app, "ml-monthly-backtest")
        run.assert_called_once_with(
            "configs/model_monthly.yaml",
            None,
            0.05,
            progress=ANY,
        )
        self.assertIn("Monthly backtest", app._append_log.call_args.args[0])

    def test_build_parser_registers_gui_command(self) -> None:
        """Подкоманда gui доступна в CLI."""
        args = build_parser(load_config()).parse_args(["gui"])
        self.assertEqual(args.handler.__name__, "handle_gui")

    def test_build_parser_registers_ml_ets_command(self) -> None:
        """Подкоманда ml-ets доступна в CLI."""
        parser = build_parser(load_config())
        args = parser.parse_args(
            ["ml-ets", "--run-id", "abc123", "--input", "data.parquet"]
        )
        self.assertEqual(args.handler.__name__, "handle_ml_ets")
        self.assertEqual(args.run_id, "abc123")
        self.assertEqual(args.input, "data.parquet")
        self.assertEqual(args.config, "configs/model_hierarchical.yaml")

    def test_ml_train_handler_uses_workflow(self) -> None:
        """CLI-обучение идёт через workflow, чтобы регистрировать запуск."""
        parser = build_parser(load_config())
        args = parser.parse_args(["ml-train"])
        with (
            patch("planner.run_ml_train", return_value={"title": "ML"}) as run,
            patch("planner.print_result"),
        ):
            args.handler(args, load_config())
        run.assert_called_once_with(
            config_path="configs/model_hierarchical.yaml",
            seed=42,
            input_path=None,
            metric=None,
            as_of=None,
        )

    def test_build_parser_accepts_as_of_for_train_and_predict(self) -> None:
        """CLI обучения и прогноза принимает единую дату среза."""
        parser = build_parser(load_config())
        train = parser.parse_args(["ml-train", "--as-of", "2026-06-01"])
        predict = parser.parse_args(["ml-predict", "--run-id", "abc123", "--as-of", "2026-06-01"])
        self.assertEqual(train.as_of, "2026-06-01")
        self.assertEqual(predict.as_of, "2026-06-01")

    def test_build_parser_registers_ml_export_command(self) -> None:
        """Подкоманда ml-export доступна в CLI."""
        args = build_parser(load_config()).parse_args(
            ["ml-export", "--run-id", "abc123", "--max-rows", "10"]
        )
        self.assertEqual(args.handler.__name__, "handle_ml_export")
        self.assertEqual(args.run_id, "abc123")
        self.assertEqual(args.max_rows, 10)
        self.assertEqual(args.horizon, "6w")
