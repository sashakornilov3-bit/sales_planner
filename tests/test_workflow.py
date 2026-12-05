from __future__ import annotations

"""Тесты общих последовательностей команд CLI и GUI."""

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Callable
from unittest.mock import Mock, patch

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage import load_config, read_fact
from workflow import (
    _register_ml_run,
    export_dashboard,
    load_dashboard,
    run_baseline,
    run_full_cycle,
    run_ingest,
    run_ml_audit,
    run_ml_ets,
    run_ml_evaluate,
    run_ml_export,
    run_ml_features,
    run_ml_predict,
    run_ml_train,
    run_validate,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class WorkflowTests(unittest.TestCase):
    """Проверяет контракт результата и порядок шагов полного цикла."""

    def setUp(self) -> None:
        """Загружает конфигурацию и путь к синтетическому файлу."""
        self.config = load_config()
        self.source = str(FIXTURES / "sales_fact.csv")

    def test_run_ingest_returns_contract(self) -> None:
        """Ингест возвращает таблицу и пишет факт один раз."""
        with patch("workflow.write_json_atomic") as write:
            result = run_ingest(self.config, self.source)
        self.assertEqual(result["title"], "Ингест факта")
        self.assertEqual(len(result["rows"]), 1)
        self.assertEqual(result["warnings"], [])
        write.assert_called_once()

    def test_run_ingest_passes_sheet(self) -> None:
        """Выбранный лист XLSX передаётся в чтение факта."""
        frame = pd.DataFrame([{"Клиент": "Клиент1"}])
        with (
            patch("workflow.read_fact", return_value=frame) as read,
            patch("workflow.write_json_atomic"),
        ):
            run_ingest(self.config, self.source, "Данные")
        read.assert_called_once_with(self.source, self.config, sheet="Данные")

    def test_run_baseline_reports_promo_warning(self) -> None:
        """Исключение промо попадает в предупреждения результата."""
        frame = read_fact(self.source, self.config)
        payload = {"rows": frame.to_dict("records")}
        with patch("workflow.read_json", return_value=payload), patch("workflow.write_json_atomic"):
            result = run_baseline(self.config, 52, True, "units")
        self.assertTrue(result["rows"][0]["без промо"])
        self.assertTrue(any("Исключено промо-строк" in item for item in result["warnings"]))

    def test_run_validate_rejects_unknown_check(self) -> None:
        """Неизвестная проверка отклоняется до чтения данных."""
        with self.assertRaises(ValueError):
            run_validate(self.config, "unknown_check", "units")

    def test_run_full_cycle_uses_generated_version(self) -> None:
        """Экспорт полного цикла использует версию, созданную прогнозом."""
        calls: list[str] = []
        outcomes = {
            "run_ingest": {"title": "ingest", "rows": [], "warnings": [], "notes": []},
            "run_baseline": {"title": "baseline", "rows": [], "warnings": [], "notes": []},
            "run_season": {"title": "season", "rows": [], "warnings": [], "notes": []},
            "run_forecast": {
                "title": "forecast",
                "rows": [],
                "warnings": [],
                "notes": [],
                "version_id": "v9",
            },
            "run_disaggregate": {"title": "split", "rows": [], "warnings": [], "notes": []},
            "run_validate": {"title": "validate", "rows": [], "warnings": [], "notes": []},
            "run_export": {"title": "export", "rows": [], "warnings": [], "notes": []},
        }

        def step(name: str) -> Callable[..., dict[str, object]]:
            """Создаёт заглушку, запоминающую вызов шага."""
            def side_effect(*args: object, **kwargs: object) -> dict[str, object]:
                """Возвращает подготовленный результат шага."""
                del args, kwargs
                calls.append(name)
                return outcomes[name]

            return side_effect

        with (
            patch("workflow.run_ingest", side_effect=step("run_ingest")) as ingest_mock,
            patch("workflow.run_baseline", side_effect=step("run_baseline")),
            patch("workflow.run_season", side_effect=step("run_season")),
            patch("workflow.run_forecast", side_effect=step("run_forecast")),
            patch("workflow.run_disaggregate", side_effect=step("run_disaggregate")),
            patch("workflow.run_validate", side_effect=step("run_validate")),
            patch("workflow.run_export", side_effect=step("run_export")) as export_mock,
        ):
            results = run_full_cycle(
                self.config, {"input": self.source, "sheet": "Данные"}
            )

        self.assertEqual(ingest_mock.call_args.args, (self.config, self.source, "Данные"))
        self.assertEqual(
            calls,
            [
                "run_ingest",
                "run_baseline",
                "run_season",
                "run_forecast",
                "run_disaggregate",
                "run_validate",
                "run_export",
            ],
        )
        self.assertEqual(len(results), 7)
        self.assertEqual(export_mock.call_args.args[1], "v9")

    def test_ml_features_returns_output_note(self) -> None:
        """ML-признаки возвращают путь к Parquet в примечании."""
        payload = {
            "title": "ML-признаки",
            "rows": [{"строк": 10}],
            "warnings": [],
            "metadata": {
                "output": "data/features/features.parquet",
                "schema": "data/features/features_schema.json",
            },
        }
        with patch("src.features.run_features", return_value=payload) as run:
            result = run_ml_features("configs/model.yaml", "data.parquet", "2024-12-01", "kg")
        run.assert_called_once_with(
            "data.parquet",
            "2024-12-01",
            metric="kg",
            config_path="configs/model.yaml",
        )
        self.assertEqual(
            result["notes"],
            [
                "Файл: data/features/features.parquet",
                "Схема: data/features/features_schema.json",
            ],
        )
        self.assertEqual(result["rows"], payload["rows"])

    def test_ml_train_returns_run_id(self) -> None:
        """ML-обучение прокидывает run_id в контракт результата."""
        payload = {
            "title": "ML-обучение",
            "rows": [{"run_id": "abc123"}],
            "warnings": ["мало данных"],
            "notes": ["seed 7"],
            "run_id": "abc123",
            "metadata": {"seed": 7},
        }
        with (
            patch("ml.train.train_run", return_value=payload) as run,
            patch("workflow._register_ml_run") as register,
        ):
            result = run_ml_train("configs/model.yaml", 7, "data.parquet", "units")
        run.assert_called_once_with(
            config_path="configs/model.yaml",
            seed=7,
            input_path="data.parquet",
            metric="units",
            as_of=None,
        )
        register.assert_called_once_with("abc123", "configs/model.yaml", "trained")
        self.assertEqual(result["run_id"], "abc123")
        self.assertEqual(result["warnings"], ["мало данных"])

    def test_ml_ets_registers_run_and_returns_output(self) -> None:
        """ETS-бенчмарк возвращает путь и обновляет реестр без смены статуса."""
        payload = {
            "title": "ETS-бенчмарк",
            "rows": [{"run_id": "abc123", "WAPE (среднее)": 0.2}],
            "warnings": ["фолд"],
            "run_id": "abc123",
            "output": "data/evaluations/abc123_ets.json",
            "metrics": {"wape": 0.2, "folds": 4},
            "metadata": {
                "run_id": "abc123",
                "as_of": "2026-06-01",
                "horizon_weeks": 6,
                "output": "data/evaluations/abc123_ets.json",
            },
        }
        callback = Mock()
        with (
            patch("src.ets.run_ets", return_value=payload) as run,
            patch("workflow._register_ml_run") as register,
        ):
            result = run_ml_ets(
                "configs/model.yaml", "abc123", "data.parquet", progress=callback
            )
        run.assert_called_once_with(
            run_id="abc123",
            config_path="configs/model.yaml",
            input_path="data.parquet",
            progress=callback,
        )
        register.assert_called_once_with("abc123", "configs/model.yaml", None)
        self.assertEqual(result["run_id"], "abc123")
        self.assertEqual(result["output"], "data/evaluations/abc123_ets.json")
        self.assertEqual(result["metrics"], {"wape": 0.2, "folds": 4})
        self.assertEqual(
            result["notes"],
            [
                "Файл: data/evaluations/abc123_ets.json",
                "Срез: 2026-06-01",
                "Горизонт: 6 нед.",
            ],
        )

    def test_ml_train_and_predict_register_runs(self) -> None:
        """Обучение и прогноз регистрируют запуск для отчёта и дашборда."""
        payload = {
            "title": "ML",
            "rows": [],
            "warnings": [],
            "notes": [],
            "run_id": "abc123",
            "metadata": {"run_id": "abc123"},
        }
        with (
            patch("ml.train.train_run", return_value=payload),
            patch("workflow._register_ml_run") as register,
        ):
            run_ml_train("configs/model.yaml", 7)
        register.assert_called_once_with("abc123", "configs/model.yaml", "trained")
        with (
            patch("ml.predict.predict_run", return_value=payload),
            patch("workflow._register_ml_run") as register,
        ):
            run_ml_predict("configs/model.yaml", "abc123")
        register.assert_called_once_with("abc123", "configs/model.yaml", "completed")

    def test_register_ml_run_calls_registry(self) -> None:
        """Регистрация передаёт run_id, конфиг и статус в реестр."""
        expected = {"run_id": "abc123", "status": "trained"}
        with patch("src.registry.register_run", return_value=expected) as register:
            result = _register_ml_run("abc123", "configs/model.yaml", "trained")
        register.assert_called_once_with(
            "abc123", config_path="configs/model.yaml", status="trained"
        )
        self.assertEqual(result, expected)

    def test_register_ml_run_requires_run_id(self) -> None:
        """Без run_id регистрация не создаёт безымянную запись."""
        with self.assertRaisesRegex(ValueError, "не вернула run_id"):
            _register_ml_run(None, "configs/model.yaml", "trained")

    def test_register_ml_run_reports_registry_error(self) -> None:
        """Ошибка реестра не маскируется успешным обучением."""
        with patch("src.registry.register_run", side_effect=RuntimeError("db locked")):
            with self.assertRaisesRegex(ValueError, "abc123.*db locked"):
                _register_ml_run("abc123", "configs/model.yaml", "completed")

    def test_ml_train_and_predict_pass_as_of(self) -> None:
        """Дата среза передаётся в обучение и прогноз для единого ML-цикла."""
        payload = {
            "title": "ML",
            "rows": [],
            "warnings": [],
            "notes": [],
            "run_id": "abc123",
            "metadata": {"run_id": "abc123"},
        }
        with (
            patch("ml.train.train_run", return_value=payload) as train,
            patch("workflow._register_ml_run"),
        ):
            run_ml_train("configs/model.yaml", 7, "data.parquet", "units", "2026-06-01")
        train.assert_called_once_with(
            config_path="configs/model.yaml",
            seed=7,
            input_path="data.parquet",
            metric="units",
            as_of="2026-06-01",
        )
        with (
            patch("ml.predict.predict_run", return_value=payload) as predict,
            patch("workflow._register_ml_run"),
        ):
            run_ml_predict(
                "configs/model.yaml",
                "abc123",
                "6w",
                "client",
                "data.parquet",
                "2026-06-01",
            )
        predict.assert_called_once_with(
            run_id="abc123",
            horizon="6w",
            level="client",
            config_path="configs/model.yaml",
            input_path="data.parquet",
            as_of="2026-06-01",
        )

    def test_ml_evaluate_and_predict_map_paths(self) -> None:
        """Оценка и прогноз возвращают run_id и путь к результату."""
        report = {
            "run_id": "abc123",
            "rows": [{"метрика": "wape"}],
            "warnings": [],
            "splits": [{"fold": 1}],
        }
        forecast = {
            "title": "ML-прогноз",
            "rows": [{"Неделя": 1}],
            "warnings": [],
            "output": "data/forecasts/abc123/forecast_6w.parquet",
            "metadata": {"run_id": "abc123"},
        }
        with patch("ml.evaluate.evaluate_run", return_value=report):
            evaluated = run_ml_evaluate("configs/model.yaml", "abc123", "client")
        with (
            patch("ml.predict.predict_run", return_value=forecast),
            patch("workflow._register_ml_run"),
        ):
            predicted = run_ml_predict(
                "configs/model.yaml", "abc123", "6w", "client", "data.parquet"
            )
        self.assertEqual(evaluated["notes"], ["Отчёт: data/evaluations/abc123.json"])
        self.assertEqual(predicted["output"], forecast["output"])
        self.assertEqual(predicted["run_id"], "abc123")

    def test_ml_audit_maps_checks_and_status(self) -> None:
        """Аудит возвращает статусы проверок и итоговый статус."""
        report = {
            "run_id": "abc123",
            "status": "warning",
            "warnings": ["post-hoc"],
            "checks": {
                "point-in-time": {"status": "warning"},
                "target": {"status": "ok"},
            },
            "critical": [],
        }
        with patch("ml.leakage_audit.audit_run", return_value=report) as run:
            result = run_ml_audit("configs/model.yaml", "abc123", "point-in-time,target")
        run.assert_called_once_with(
            "abc123", "point-in-time,target", "configs/model.yaml"
        )
        self.assertEqual(result["status"], "warning")
        self.assertEqual(
            result["rows"],
            [
                {"проверка": "point-in-time", "статус": "warning"},
                {"проверка": "target", "статус": "ok"},
            ],
        )

    def test_ml_progress_is_forwarded_to_domain_functions(self) -> None:
        """Callback прогресса доходит до всех семи ML-команд."""
        callback = Mock()
        payload = {
            "title": "ML",
            "rows": [],
            "warnings": [],
            "notes": [],
            "run_id": "abc123",
            "output": "data/exports/ml_abc123.xlsx",
            "metadata": {"run_id": "abc123", "output": "data/features/features.parquet"},
            "checks": {},
            "status": "ok",
        }
        with patch("src.features.run_features", return_value=payload) as run:
            run_ml_features(progress=callback)
        self.assertIs(run.call_args.kwargs["progress"], callback)
        with (
            patch("ml.train.train_run", return_value=payload) as run,
            patch("workflow._register_ml_run"),
        ):
            run_ml_train(progress=callback)
        self.assertIs(run.call_args.kwargs["progress"], callback)
        with (
            patch("src.ets.run_ets", return_value=payload) as run,
            patch("workflow._register_ml_run"),
        ):
            run_ml_ets(progress=callback)
        self.assertIs(run.call_args.kwargs["progress"], callback)
        with patch("ml.evaluate.evaluate_run", return_value=payload) as run:
            run_ml_evaluate(progress=callback)
        self.assertIs(run.call_args.kwargs["progress"], callback)
        with (
            patch("ml.predict.predict_run", return_value=payload) as run,
            patch("workflow._register_ml_run"),
        ):
            run_ml_predict(progress=callback)
        self.assertIs(run.call_args.kwargs["progress"], callback)
        with patch("ml.leakage_audit.audit_run", return_value=payload) as run:
            run_ml_audit(progress=callback)
        self.assertIs(run.call_args.kwargs["progress"], callback)
        with patch("ml.export.export_run", return_value=payload) as run:
            run_ml_export(progress=callback)
        self.assertIs(run.call_args.kwargs["progress"], callback)

    def test_run_ml_export_returns_output_path(self) -> None:
        """ML-экспорт прокидывает параметры и путь XLSX в результат."""
        payload = {
            "title": "ML-экспорт",
            "rows": [{"run_id": "abc123"}],
            "warnings": ["прогноз не найден"],
            "notes": ["Листы: Сводка"],
            "run_id": "abc123",
            "output": "exports/ml_abc123.xlsx",
        }
        with patch("ml.export.export_run", return_value=payload) as run:
            result = run_ml_export(
                "configs/model.yaml", "abc123", "exports/ml_abc123.xlsx", "3w", 100
            )
        run.assert_called_once_with(
            run_id="abc123",
            config_path="configs/model.yaml",
            output="exports/ml_abc123.xlsx",
            horizon="3w",
            max_rows=100,
        )
        self.assertEqual(result["run_id"], "abc123")
        self.assertEqual(result["output"], "exports/ml_abc123.xlsx")
        self.assertEqual(result["warnings"], ["прогноз не найден"])

    def test_load_dashboard_delegates_to_report_context(self) -> None:
        """GUI получает контекст дашборда через общий workflow."""
        payload = {"selected": "abc123", "runs": []}
        with patch(
            "src.report.build_dashboard_context", return_value=payload
        ) as build:
            result = load_dashboard("configs/model.yaml", "abc123")
        build.assert_called_once_with("configs/model.yaml", run_id="abc123")
        self.assertEqual(result, payload)

    def test_export_dashboard_returns_html_contract(self) -> None:
        """Экспорт дашборда возвращает путь HTML и статус приёмки."""
        payload = {
            "selected": "abc123",
            "html": "data/reports/dashboard.html",
            "runs": 1,
            "acceptance_status": "PASS",
        }
        with patch(
            "src.report.generate_static_dashboard", return_value=payload
        ) as generate:
            result = export_dashboard("configs/model.yaml", "abc123")
        generate.assert_called_once_with(
            "configs/model.yaml", run_id="abc123", output_dir=None
        )
        self.assertEqual(result["html"], payload["html"])
        self.assertEqual(result["output"], payload["html"])
        self.assertEqual(result["selected"], "abc123")
        self.assertEqual(result["acceptance_status"], "PASS")
        self.assertEqual(result["rows"][0]["запусков"], 1)

    def test_run_full_cycle_accepts_export_fixture(self) -> None:
        """Полный цикл проходит на 28-колоночной выгрузке во временном data-root."""
        source = str(FIXTURES / "sales_fact_export.csv")
        with tempfile.TemporaryDirectory() as folder:
            with patch("storage.data_root", return_value=Path(folder)):
                results = run_full_cycle(self.config, {"input": source})
            exported = list((Path(folder) / "data" / "exports").glob("v*.xlsx"))
        self.assertEqual(len(results), 7)
        self.assertEqual(results[0]["rows"][0]["колонок"], 28)
        self.assertEqual(len(exported), 1)
