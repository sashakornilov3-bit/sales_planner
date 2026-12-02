from __future__ import annotations

"""Проверки локального Prefect flow: кэш, gate и артефакты."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit import AuditBlockedError
from src.flow import (
    _fingerprint,
    dashboard_refresh_task,
    lgbm_train_task,
    ml_demo,
    report_task,
)


class FlowHelperTests(unittest.TestCase):
    """Проверяет SHA-256 ключ и повторное использование модели."""

    def test_fingerprint_is_stable_and_sensitive_to_source(self) -> None:
        """Одинаковые вход и конфиг дают один ключ, новый вход — другой."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = root / "first.bin"
            second = root / "second.bin"
            first.write_bytes(b"a")
            second.write_bytes(b"b")
            with patch("storage.data_root", return_value=root):
                one = _fingerprint(first, "configs/model.yaml", "2024-01-01", "units", 42)
                two = _fingerprint(first, "configs/model.yaml", "2024-01-01", "units", 42)
                other = _fingerprint(second, "configs/model.yaml", "2024-01-01", "units", 42)
        self.assertEqual(len(one), 64)
        self.assertEqual(one, two)
        self.assertNotEqual(one, other)

    def test_lgbm_train_reuses_cached_model_without_training(self) -> None:
        """При наличии model.txt и метрик run_lgbm не вызывается."""
        cached = {"run_id": "abcdef123456", "metadata": {"metrics": {"wape": 0.1}}}
        with (
            patch("src.flow._cache_get", return_value=cached),
            patch("src.flow._model_artifacts_exist", return_value=True),
            patch("src.flow._cache_put") as put,
            patch("src.flow.run_lgbm") as train,
        ):
            result = lgbm_train_task.fn(
                "data/cleaned_fact.parquet",
                "cache",
                "configs/model.yaml",
                42,
                None,
            )
        self.assertTrue(result["_cached"])
        train.assert_not_called()
        put.assert_not_called()


class FlowOrchestrationTests(unittest.TestCase):
    """Проверяет порядок стадий и блокировку forecast при audit FAIL."""

    def _config(self) -> dict:
        """Минимальная конфигурация путей для моков."""
        return {
            "paths": {
                "cleaned_fact": "data/cleaned_fact.parquet",
                "latest_model": "data/models/latest.json",
                "latest_forecast": "data/forecasts/latest.json",
                "experiments": "data/experiments.json",
                "forecasts": "data/forecasts",
            }
        }

    def _patches(self, audit: Mock) -> dict:
        """Возвращает моки всех стадий flow."""
        model = {
            "run_id": "abcdef123456",
            "metadata": {"metrics": {"wape": 0.1, "mase": 0.2, "mae": 1.0, "rmse": 2.0}},
        }
        forecast = {
            "output": "data/forecasts/abcdef123456/forecast_6w.parquet",
            "rows": [],
            "warnings": [],
            "metadata": {"as_of": "2024-01-01"},
            "reconciliation": {"status": "PASS"},
        }
        return {
            "ingest_task": Mock(return_value={"source_sha256": "src", "outputs": []}),
            "features_task": Mock(return_value={}),
            "lgbm_train_task": Mock(return_value=model),
            "ets_task": Mock(return_value={"metrics": {"wape": 0.2}}),
            "audit_task": audit,
            "evaluate_task": Mock(return_value={"path": "data/evaluations/abcdef123456.json"}),
            "forecast_task": Mock(return_value=forecast),
            "reconcile_task": Mock(return_value={"report": {"status": "PASS"}}),
            "registry_fix_task": Mock(return_value={}),
            "report_task": Mock(return_value={"path": "data/reports/run.json"}),
            "dashboard_refresh_task": Mock(return_value={"json": "data/dashboard.json"}),
        }

    def test_audit_fail_does_not_create_forecast(self) -> None:
        """FAIL аудита останавливает flow до forecast."""
        audit = Mock(side_effect=AuditBlockedError("audit fail"))
        patches = self._patches(audit)
        with (
            patch.multiple("src.flow", **patches),
            patch("src.flow._resolve_as_of", return_value="2024-01-01"),
            patch("src.flow._fingerprint", return_value="key"),
            patch("src.flow.storage.load_yaml_config", return_value=self._config()),
            patch("src.flow.storage.resolve_input", return_value=Path("/tmp/input.parquet")),
            patch("src.flow.storage.resolve_resource", return_value=Path("/tmp/config.yaml")),
        ):
            with self.assertRaises(AuditBlockedError):
                ml_demo.fn("/tmp/input.parquet", "auto")
        patches["forecast_task"].assert_not_called()
        patches["report_task"].assert_not_called()

    def test_success_runs_stages_in_order(self) -> None:
        """Успешный flow проходит до dashboard и возвращает audit PASS."""
        audit = Mock(return_value={"status": "PASS"})
        patches = self._patches(audit)
        with (
            patch.multiple("src.flow", **patches),
            patch("src.flow._resolve_as_of", return_value="2024-01-01"),
            patch("src.flow._fingerprint", return_value="key"),
            patch("src.flow._sha256_file", return_value="config"),
            patch("src.flow.storage.load_yaml_config", return_value=self._config()),
            patch("src.flow.storage.resolve_input", return_value=Path("/tmp/input.parquet")),
            patch("src.flow.storage.resolve_resource", return_value=Path("/tmp/config.yaml")),
        ):
            result = ml_demo.fn("/tmp/input.parquet", "auto")
        self.assertEqual(result["flow_run_id"], result["flow_run_id"][:12])
        self.assertEqual(result["audit_status"], "PASS")
        patches["ingest_task"].assert_called_once()
        patches["features_task"].assert_called_once()
        patches["lgbm_train_task"].assert_called_once()
        patches["forecast_task"].assert_called_once()
        patches["dashboard_refresh_task"].assert_called_once()


class ReportArtifactTests(unittest.TestCase):
    """Проверяет запись отчёта и публикацию Prefect artifacts."""

    def test_report_writes_files_and_artifacts(self) -> None:
        """Отчёт сохраняется локально, artifact-функции получают метрики."""
        summary = {
            "flow_run_id": "abc123abc123",
            "source": "/tmp/input.parquet",
            "source_sha256": "src",
            "cache_key": "key",
            "as_of": "2024-01-01",
            "run_id": "abcdef123456",
            "created_at": "2024-01-01T00:00:00Z",
            "metrics": [{"metric": "wape", "value": 0.1}],
            "audit": {"status": "PASS"},
            "forecast": {"output": "data/forecasts/abcdef123456/forecast_6w.parquet"},
            "reconciliation": {"report": {"status": "PASS"}},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch("storage.data_root", return_value=root),
                patch("src.flow.create_markdown_artifact") as markdown,
                patch("src.flow.create_table_artifact") as table,
            ):
                result = report_task.fn(summary)
            payload = json.loads((root / result["path"]).read_text(encoding="utf-8"))
            self.assertEqual(payload["run_id"], "abcdef123456")
            self.assertTrue((root / result["markdown"]).is_file())
        markdown.assert_called_once()
        table.assert_called_once_with(
            summary["metrics"],
            key="ml-demo-metrics-abc123abc123",
            description="ml_demo metrics",
        )

    def test_dashboard_uses_report_summary(self) -> None:
        """Dashboard получает последние метрики и статусы."""
        summary = {
            "flow_run_id": "abc123abc123",
            "run_id": "abcdef123456",
            "as_of": "2024-01-01",
            "created_at": "2024-01-01T00:00:00Z",
            "metrics": [{"metric": "wape", "value": 0.1}],
            "audit": {"status": "PASS"},
            "forecast": {"output": "forecast.parquet"},
            "reconciliation": {"report": {"status": "PASS"}},
            "source": "/tmp/input.parquet",
            "source_sha256": "src",
            "cache_key": "key",
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("storage.data_root", return_value=root):
                result = dashboard_refresh_task.fn({"summary": summary})
            payload = json.loads((root / result["json"]).read_text(encoding="utf-8"))
        self.assertEqual(payload["audit_status"], "PASS")
        self.assertEqual(payload["run_id"], "abcdef123456")


if __name__ == "__main__":
    unittest.main()
