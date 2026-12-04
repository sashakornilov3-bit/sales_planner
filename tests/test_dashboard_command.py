from __future__ import annotations

"""Тесты автоматического выбора запуска и CLI-команды dashboard."""

import argparse
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planner import build_parser, handle_dashboard
from storage import load_config
from workflow import resolve_dashboard_run, run_dashboard

PATHS = {
    "paths": {
        "latest_model": "data/models/latest.json",
        "forecasts": "data/forecasts",
    }
}


class DashboardCommandTests(unittest.TestCase):
    """Проверяет выбор run_id и контракт команды dashboard."""

    def _resolve(
        self,
        runs: list[dict[str, object]],
        latest: object = None,
        forecast_ids: set[str] | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        """Вызывает resolver с подменённым реестром и latest-моделью."""
        allowed = forecast_ids or set()

        def has_forecast(candidate: str, _paths: dict[str, object]) -> bool:
            """Сообщает, есть ли прогноз у кандидата."""
            return candidate in allowed

        latest_side_effect = (
            latest
            if isinstance(latest, Exception)
            else (lambda _path: latest)
        )
        with (
            patch("workflow.load_yaml_config", return_value=PATHS),
            patch("src.dashboard_data.read_runs", return_value=runs),
            patch("workflow.read_json", side_effect=latest_side_effect),
            patch("workflow._has_forecast", side_effect=has_forecast),
        ):
            return resolve_dashboard_run("configs/model.yaml", run_id)

    def test_resolve_dashboard_run_uses_explicit_id(self) -> None:
        """Явный run_id используется, если он есть в реестре."""
        result = self._resolve(
            [{"run_id": "aaaa"}], forecast_ids={"aaaa"}, run_id="aaaa"
        )
        self.assertEqual(result["run_id"], "aaaa")
        self.assertEqual(result["source"], "explicit")
        self.assertTrue(result["registered"])

    def test_resolve_dashboard_run_rejects_unknown_explicit_id(self) -> None:
        """Явный run_id вне реестра не подменяется другим запуском."""
        with self.assertRaises(ValueError):
            self._resolve([{"run_id": "aaaa"}], run_id="bbbb")

    def test_resolve_dashboard_run_prefers_registered_latest_model(self) -> None:
        """Зарегистрированная latest-модель с прогнозом выбирается первой."""
        result = self._resolve(
            [{"run_id": "old1"}, {"run_id": "new1"}],
            latest={"run_id": "new1"},
            forecast_ids={"old1", "new1"},
        )
        self.assertEqual(result["run_id"], "new1")
        self.assertEqual(result["source"], "latest_model")
        self.assertTrue(result["forecast"])

    def test_resolve_dashboard_run_falls_back_to_registered_forecast(self) -> None:
        """Незарегистрированная latest-модель не скрывает запуск из реестра."""
        result = self._resolve(
            [{"run_id": "old1"}],
            latest={"run_id": "new1"},
            forecast_ids={"old1"},
        )
        self.assertEqual(result["run_id"], "old1")
        self.assertEqual(result["source"], "registry")
        self.assertTrue(
            any("new1 не зарегистрирована" in item for item in result["warnings"])
        )

    def test_resolve_dashboard_run_uses_latest_model_with_empty_registry(self) -> None:
        """При пустом реестре остаётся fallback на latest-модель."""
        result = self._resolve(
            [],
            latest={"run_id": "new1"},
            forecast_ids={"new1"},
        )
        self.assertEqual(result["run_id"], "new1")
        self.assertEqual(result["source"], "latest_model_fallback")
        self.assertFalse(result["registered"])
        self.assertTrue(result["forecast"])

    def test_resolve_dashboard_run_requires_model_or_registry(self) -> None:
        """Без модели и реестра возвращается понятная ошибка."""
        with self.assertRaises(ValueError):
            self._resolve([], latest=ValueError("нет файла"))

    def test_run_dashboard_passes_registered_id(self) -> None:
        """Для зарегистрированного запуска ID передаётся в экспорт."""
        resolved = {
            "run_id": "aaaa",
            "source": "latest_model",
            "registered": True,
            "forecast": True,
            "warnings": [],
        }
        exported = {
            "selected": "aaaa",
            "html": "data/reports/dashboard.html",
            "acceptance_status": "PASS",
            "runs": 2,
            "warnings": [],
        }
        with (
            patch("workflow.resolve_dashboard_run", return_value=resolved),
            patch("workflow.export_dashboard", return_value=exported) as export,
        ):
            result = run_dashboard("configs/model.yaml")
        export.assert_called_once_with("configs/model.yaml", "aaaa", None)
        self.assertEqual(result["run_id"], "aaaa")
        self.assertEqual(result["html"], "data/reports/dashboard.html")

    def test_run_dashboard_uses_latest_fallback_without_explicit_id(self) -> None:
        """Fallback latest-модели не передаётся как явный ID вне реестра."""
        resolved = {
            "run_id": "aaaa",
            "source": "latest_model_fallback",
            "registered": False,
            "forecast": True,
            "warnings": [],
        }
        exported = {
            "selected": "aaaa",
            "html": "data/reports/dashboard.html",
            "acceptance_status": "PENDING",
            "runs": 0,
            "warnings": [],
        }
        with (
            patch("workflow.resolve_dashboard_run", return_value=resolved),
            patch("workflow.export_dashboard", return_value=exported) as export,
        ):
            result = run_dashboard("configs/model.yaml")
        export.assert_called_once_with("configs/model.yaml", None, None)
        self.assertEqual(result["run_id"], "aaaa")

    def test_build_parser_registers_dashboard_command(self) -> None:
        """Подкоманда dashboard принимает run_id, output-dir и open."""
        args = build_parser(load_config()).parse_args(
            [
                "dashboard",
                "--run-id",
                "abc123",
                "--output-dir",
                "data/reports/archive",
                "--open",
            ]
        )
        self.assertEqual(args.handler.__name__, "handle_dashboard")
        self.assertEqual(args.run_id, "abc123")
        self.assertEqual(args.output_dir, "data/reports/archive")
        self.assertTrue(args.open)

    def test_handle_dashboard_opens_html_only_with_flag(self) -> None:
        """Браузер открывается только при --open."""
        result = {
            "title": "ML-дашборд",
            "rows": [],
            "warnings": [],
            "notes": [],
            "html": "data/reports/dashboard.html",
        }
        args = argparse.Namespace(
            config="configs/model.yaml",
            run_id="abc123",
            output_dir=None,
            open=False,
        )
        with (
            patch("planner.run_dashboard", return_value=result),
            patch("planner.print_result"),
            patch("planner.webbrowser.open") as browser,
        ):
            handle_dashboard(args, {})
        browser.assert_not_called()

        args.open = True
        with (
            patch("planner.run_dashboard", return_value=result),
            patch("planner.print_result"),
            patch(
                "planner.resolve_writable",
                return_value=Path("/tmp/dashboard.html"),
            ),
            patch("planner.webbrowser.open", return_value=True) as browser,
        ):
            handle_dashboard(args, {})
        browser.assert_called_once()


if __name__ == "__main__":
    unittest.main()
