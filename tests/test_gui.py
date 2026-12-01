from __future__ import annotations

"""Тесты графического интерфейса без требования графического дисплея."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui import App, ML_COMMANDS, format_result, launch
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
        app.ml_as_of_var = fake_var("")
        app.ml_seed_var = fake_var(" 7 ")
        app.ml_segments_var = fake_var("client")
        app.ml_checks_var = fake_var("target")
        params = app._collect_ml_params()
        self.assertEqual(params["seed"], 7)
        self.assertIsNone(params["run_id"])
        self.assertIsNone(params["as_of"])
        self.assertEqual(params["config_path"], "configs/model.yaml")
        self.assertEqual(params["input_path"], "data.parquet")

    def test_ml_commands_are_registered(self) -> None:
        """В GUI зарегистрированы все пять отдельных ML-кнопок."""
        self.assertEqual(
            [name for name, _ in ML_COMMANDS],
            ["ml-features", "ml-train", "ml-evaluate", "ml-predict", "ml-audit"],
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

    def test_build_parser_registers_gui_command(self) -> None:
        """Подкоманда gui доступна в CLI."""
        args = build_parser(load_config()).parse_args(["gui"])
        self.assertEqual(args.handler.__name__, "handle_gui")
