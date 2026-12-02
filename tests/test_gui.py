from __future__ import annotations

"""Тесты графического интерфейса без требования графического дисплея."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui import (
    App,
    DASHBOARD_TABS,
    ML_COMMANDS,
    dashboard_sections,
    dashboard_summary,
    format_result,
    launch,
)
from planner import build_parser
from storage import load_config


def fake_var(value: object) -> Mock:
    """Создаёт заглушку tkinter-переменной с заданным значением."""
    variable = Mock()
    variable.get.return_value = value
    return variable


class GuiTests(unittest.TestCase):
    """Проверяет запуск, сбор параметров и форматирование лога."""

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
        """Нативный дашборд повторяет все шесть разделов HTML-снимка."""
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
            "forecast": {
                "by_date": [{"date": "2026-01-05", "forecast": "1"}],
                "by_client": [{"client": "Клиент", "forecast": "1"}],
                "reason": "",
            },
            "audit": {"status": "PASS", "checks": [{"name": "target", "status": "ok"}]},
            "post_hoc": {"status": "PASS", "rows": [], "errors": []},
            "reconciliation": {"status": "PASS", "deviations": []},
            "history": {"available": "600", "sufficient": True},
            "data_quality": {"rows": [], "sampled": False},
            "exclusions": {"rows": [], "info": ""},
            "hashes": [{"name": "src_sha256", "value": "a" * 64}],
            "environment": [{"name": "Python", "value": "3"}],
            "artifacts": [{"kind": "forecast", "path": "data/f.parquet"}],
            "decisions": [{"decision": "approve", "basis": "manual"}],
        }
        tabs = dashboard_sections(context)
        self.assertEqual([tab["title"] for tab in tabs], list(DASHBOARD_TABS))
        titles = {
            section["title"]
            for tab in tabs
            for section in tab["sections"]
        }
        for title in (
            "Запуски",
            "Средние метрики",
            "Фолды",
            "Сегменты",
            "Важность признаков",
            "Сумма по датам",
            "Аудит утечек",
            "Post-hoc детали",
            "Согласование иерархии",
            "Паспорт источника",
            "Исключённые строки",
            "Паспортные хеши",
            "Артефакты реестра",
            "Решения человека",
        ):
            self.assertIn(title, titles)
        self.assertIn("abc123", dashboard_summary(context))
        self.assertIn("PASS", dashboard_summary(context))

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
        self.assertEqual(params["config_path"], "configs/model.yaml")
        self.assertEqual(params["input_path"], "data.parquet")

    def test_ml_commands_are_registered(self) -> None:
        """В GUI зарегистрированы все шесть отдельных ML-кнопок."""
        self.assertEqual(
            [name for name, _ in ML_COMMANDS],
            [
                "ml-features",
                "ml-train",
                "ml-evaluate",
                "ml-predict",
                "ml-audit",
                "ml-export",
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
        with patch("gui.run_ml_train", return_value=payload):
            app._run_ml_command("ml-train")
        app.ml_run_id_var.set.assert_called_once_with("abc123")
        self.assertIn("ML-обучение", app._append_log.call_args.args[0])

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
            app._run_ml_command("ml-features")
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
            app._run_ml_command("ml-export")
        run.assert_called_once_with(
            "configs/model.yaml", "abc123", "exports/ml_abc123.xlsx", "3w"
        )
        self.assertIn("ML-экспорт", app._append_log.call_args.args[0])

    def test_build_parser_registers_gui_command(self) -> None:
        """Подкоманда gui доступна в CLI."""
        args = build_parser(load_config()).parse_args(["gui"])
        self.assertEqual(args.handler.__name__, "handle_gui")

    def test_build_parser_registers_ml_export_command(self) -> None:
        """Подкоманда ml-export доступна в CLI."""
        args = build_parser(load_config()).parse_args(
            ["ml-export", "--run-id", "abc123", "--max-rows", "10"]
        )
        self.assertEqual(args.handler.__name__, "handle_ml_export")
        self.assertEqual(args.run_id, "abc123")
        self.assertEqual(args.max_rows, 10)
        self.assertEqual(args.horizon, "6w")
