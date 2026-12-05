from __future__ import annotations

"""Проверки SQLite-реестра запусков и манифестов воспроизводимости."""

import hashlib
import json
import sqlite3
import sys
from contextlib import closing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import registry


SOURCE_SHA = "a" * 64
CLEANED_SHA = "b" * 64
EXCLUDED_SHA = "c" * 64


def _write_json(path: Path, payload: dict) -> None:
    """Пишет JSON-фикстуру."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _prepare_run(
    root: Path,
    run_id: str,
    *,
    completed: bool = True,
    sampled: bool = False,
    wape: float = 0.20,
) -> None:
    """Создаёт минимальный набор артефактов запуска под временным data_root."""
    source = root / "input.parquet"
    source.write_bytes(b"source")
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data/cleaned_fact.parquet").write_bytes(b"cleaned")
    (root / "data/excluded_rows.parquet").write_bytes(b"excluded")
    _write_json(
        root / "data/ingest_log.json",
        {
            "source_sha256": SOURCE_SHA,
            "cleaned_sha256": CLEANED_SHA,
            "excluded_sha256": EXCLUDED_SHA,
            "history": {"available_days": 600},
        },
    )
    model_dir = root / f"data/models/{run_id}"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.txt").write_text("model", encoding="utf-8")
    _write_json(
        model_dir / "metadata.json",
        {
            "created_at": "2026-01-01T00:00:00Z",
            "data_input": str(source),
            "fold_metrics": [{"fold": index} for index in range(1, 5)],
            "sampling": {"illustrative": sampled},
        },
    )
    _write_json(
        model_dir / "params.json",
        {
            "history_days": 600,
            "training_rows": 120,
            "sampling_flag": sampled,
        },
    )
    _write_json(
        root / f"data/evaluations/{run_id}.json",
        {
            "splits": [
                {
                    "fold": index,
                    "metrics": {"wape": wape, "mase": 0.5, "mae": 1.0, "rmse": 2.0},
                    "coverage": 0.8,
                }
                for index in range(1, 5)
            ]
        },
    )
    _write_json(root / f"data/audits/{run_id}_leakage.json", {"status": "PASS"})
    if completed:
        forecast_dir = root / f"data/forecasts/{run_id}"
        forecast_dir.mkdir(parents=True, exist_ok=True)
        (forecast_dir / "forecast_6w.parquet").write_bytes(b"forecast")
        _write_json(
            forecast_dir / "forecast_6w_metadata.json",
            {"run_id": run_id, "status": "draft"},
        )
        _write_json(forecast_dir / "reconciliation_check.json", {"status": "PASS"})


class RegistryTests(unittest.TestCase):
    """Проверяет схему, манифест, latest и приёмку."""

    def test_completed_run_writes_schema_manifest_and_latest(self) -> None:
        """Завершённый запуск получает PASS, манифест и оба latest-указателя."""
        run_id = "abcdef123456"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root, run_id)
            with patch("storage.data_root", return_value=root):
                registry.add_decision(
                    run_id,
                    "ослабить min_train_weeks",
                    "врач-аналитик",
                    "подтверждено письменно",
                )
                result = registry.register_run(
                    run_id,
                    "configs/model.yaml",
                    status="completed",
                    flow_run_id="flow12345678",
                )
            database = root / "data/registry.sqlite"
            manifest_path = root / f"data/manifests/{run_id}.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            latest_model = json.loads(
                (root / "data/models/latest.json").read_text(encoding="utf-8")
            )
            latest_forecast = json.loads(
                (root / "data/forecasts/latest.json").read_text(encoding="utf-8")
            )
            with closing(sqlite3.connect(database)) as connection:
                tables = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                artifacts = connection.execute(
                    "SELECT COUNT(*) FROM artifacts WHERE run_id = ?", (run_id,)
                ).fetchone()[0]
                metrics = connection.execute(
                    "SELECT COUNT(*) FROM metrics WHERE run_id = ?", (run_id,)
                ).fetchone()[0]

        self.assertEqual(result["acceptance_status"], "PASS")
        self.assertEqual(result["status"], "completed")
        self.assertTrue({"runs", "artifacts", "metrics", "decisions"} <= tables)
        self.assertGreater(artifacts, 0)
        self.assertGreater(metrics, 0)
        self.assertEqual(manifest["run_id"], run_id)
        self.assertEqual(manifest["flow_run_id"], "flow12345678")
        self.assertEqual(manifest["acceptance_status"], "PASS")
        self.assertEqual(manifest["hashes"]["src_sha256"], SOURCE_SHA)
        self.assertEqual(manifest["hashes"]["cleaned_sha256"], CLEANED_SHA)
        self.assertRegex(manifest["hashes"]["config_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(manifest["hashes"]["env_lock_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(manifest["hashes"]["code_sha256"], r"^[0-9a-f]{64}$")
        self.assertTrue(manifest["pip_freeze"])
        self.assertEqual(manifest["decisions"][0]["decided_by"], "врач-аналитик")
        self.assertEqual(latest_model["run_id"], run_id)
        self.assertEqual(latest_model["manifest"], f"data/manifests/{run_id}.json")
        self.assertEqual(latest_forecast["run_id"], run_id)
        self.assertEqual(latest_forecast["forecast"], f"data/forecasts/{run_id}/forecast_6w.parquet")

    def test_manifest_includes_ets_artifact(self) -> None:
        """ETS-отчёт попадает в манифест с корректным SHA-256."""
        run_id = "abcdef123456"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root, run_id)
            ets_path = root / f"data/evaluations/{run_id}_ets.json"
            _write_json(ets_path, {"run_id": run_id, "model": "ets"})
            ets_sha = hashlib.sha256(ets_path.read_bytes()).hexdigest()
            with patch("storage.data_root", return_value=root):
                registry.register_run(run_id, "configs/model.yaml", status="trained")
            manifest = json.loads(
                (root / f"data/manifests/{run_id}.json").read_text(encoding="utf-8")
            )
        artifacts = {item["kind"]: item for item in manifest["artifacts"]}
        self.assertIn("ets", artifacts)
        self.assertEqual(artifacts["ets"]["path"], f"data/evaluations/{run_id}_ets.json")
        self.assertEqual(artifacts["ets"]["sha256"], ets_sha)

    def test_missing_manifest_makes_acceptance_fail(self) -> None:
        """Отсутствие манифеста — безусловный FAIL приёмки."""
        run_id = "abcdef123456"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root, run_id)
            with patch("storage.data_root", return_value=root):
                registry.register_run(run_id, "configs/model.yaml", status="completed")
                manifest = root / f"data/manifests/{run_id}.json"
                manifest.unlink()
                result = registry.check_acceptance(run_id, "configs/model.yaml")
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(any("манифест отсутствует" in reason for reason in result["reasons"]))

    def test_trained_run_without_forecast_is_pending(self) -> None:
        """Обученная модель без прогноза остаётся PENDING, а не PASS."""
        run_id = "abcdef123456"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root, run_id, completed=False)
            with patch("storage.data_root", return_value=root):
                result = registry.register_run(run_id, "configs/model.yaml", status="trained")
                check = registry.check_acceptance(run_id, "configs/model.yaml")
        self.assertEqual(result["acceptance_status"], "PENDING")
        self.assertEqual(check["status"], "PENDING")

    def test_sampled_or_slow_run_fails_acceptance(self) -> None:
        """Иллюстративная выборка и превышение WAPE дают FAIL с причинами."""
        run_id = "abcdef123456"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root, run_id, sampled=True, wape=0.50)
            with patch("storage.data_root", return_value=root):
                result = registry.register_run(run_id, "configs/model.yaml", status="completed")
        self.assertEqual(result["acceptance_status"], "FAIL")
        self.assertTrue(any("выборка" in reason for reason in result["acceptance_reasons"]))
        self.assertTrue(any("WAPE" in reason for reason in result["acceptance_reasons"]))


if __name__ == "__main__":
    unittest.main()
