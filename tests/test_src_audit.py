from __future__ import annotations

"""Тесты строгого аудита утечек src.audit."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml.train import train_run
from ml_fixtures import make_sales_frame
from src.audit import AuditBlockedError, assert_downstream_allowed, run_audit
from storage import load_yaml_config


def _config(post_hoc: bool = True) -> dict:
    """Готовит быструю конфигурацию с управляемым post-hoc блоком."""
    config = copy.deepcopy(load_yaml_config("configs/model.yaml"))
    config["model"]["tuning"]["enabled"] = False
    config["model"]["params"].update(
        {"n_estimators": 10, "max_depth": 3, "num_leaves": 7}
    )
    config["features"]["post_hoc"]["enabled"] = post_hoc
    config["features"]["post_hoc"]["unit_price"] = post_hoc
    return config


class AuditTests(unittest.TestCase):
    """Проверяет PASS/FAIL, исключение post-hoc и блокировку downstream."""

    def _train(self, root: Path, config: dict) -> tuple[str, Path]:
        """Обучает минимальную модель во временном data-root."""
        frame = make_sales_frame(days=600, clients=2, skus=2, nonpromo_marker="")
        source = root / "input.parquet"
        frame.to_parquet(source, index=False)
        trained = train_run(
            config_path="configs/model.yaml",
            seed=42,
            input_path=str(source),
        )
        return str(trained["run_id"]), source

    def _run(self, root: Path, config: dict) -> tuple[str, Path, dict]:
        """Обучает run и выполняет аудит в одном временном окружении."""
        with (
            patch("storage.data_root", return_value=root),
            patch("ml.train.load_yaml_config", return_value=config),
            patch("src.audit.load_yaml_config", return_value=config),
        ):
            run_id, source = self._train(root, config)
            report = run_audit(run_id)
        return run_id, source, report

    def test_clean_run_passes_all_three_checks(self) -> None:
        """Без post-hoc и с корректными фолдами все проверки PASS."""
        config = _config(post_hoc=False)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_id, _, report = self._run(root, config)
            path = root / f"data/audits/{run_id}_leakage.json"
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(report["status"], "PASS")
        self.assertEqual(set(report["checks"]), {"point-in-time", "group-overlap", "post-hoc"})
        self.assertTrue(all(item["status"] == "PASS" for item in report["checks"].values()))
        self.assertFalse(report["downstream_blocked"])
        self.assertFalse(report["acceptance_blocked"])
        self.assertEqual(payload["status"], "PASS")
        self.assertIsNone(payload["excluded_status"])
        assert_downstream_allowed(report)

    def test_unconfirmed_post_hoc_fails_and_is_excluded(self) -> None:
        """Без письменного подтверждения post-hoc получает EXCLUDED_PENDING_AUDIT."""
        config = _config(post_hoc=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, _, report = self._run(root, config)

        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["checks"]["point-in-time"]["status"], "PASS")
        self.assertEqual(report["checks"]["post-hoc"]["status"], "FAIL")
        excluded = {item["logical"] for item in report["excluded_features"]}
        self.assertEqual(
            excluded,
            {"shelf_life", "return_amount", "shortfall_qty", "unit_price"},
        )
        self.assertTrue(
            all(item["status"] == "EXCLUDED_PENDING_AUDIT" for item in report["excluded_features"])
        )
        self.assertEqual(report["excluded_status"], "EXCLUDED_PENDING_AUDIT")
        self.assertTrue(report["downstream_blocked"])
        self.assertTrue(report["acceptance_blocked"])
        with self.assertRaises(AuditBlockedError):
            assert_downstream_allowed(report)

    def test_written_confirmation_allows_post_hoc(self) -> None:
        """Полное письменное подтверждение на дату прогноза даёт PASS."""
        config = _config(post_hoc=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("src.audit.load_yaml_config", return_value=config),
            ):
                run_id, _ = self._train(root, config)
                metadata = json.loads(
                    (root / f"data/models/{run_id}/metadata.json").read_text(
                        encoding="utf-8"
                    )
                )
                audit_dir = root / "data/audits"
                audit_dir.mkdir(parents=True, exist_ok=True)
                confirmation = {
                    "forecast_date": metadata["as_of"],
                    "features": {
                        name: {
                            "available_on_forecast_date": True,
                            "document": f"docs/confirmations/{name}.pdf",
                            "confirmed_by": "Аналитик",
                            "confirmed_at": metadata["as_of"],
                        }
                        for name in (
                            "shelf_life",
                            "return_amount",
                            "shortfall_qty",
                            "unit_price",
                        )
                    },
                }
                (audit_dir / f"{run_id}_post_hoc_confirmation.json").write_text(
                    json.dumps(confirmation, ensure_ascii=False),
                    encoding="utf-8",
                )
                report = run_audit(run_id)

        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["checks"]["post-hoc"]["status"], "PASS")
        self.assertEqual(len(report["checks"]["post-hoc"]["confirmed"]), 4)
        self.assertEqual(report["excluded_features"], [])
        self.assertFalse(report["downstream_blocked"])

    def test_group_overlap_failure_blocks_downstream(self) -> None:
        """Пересечение train/test делает group-overlap FAIL и блокирует прогноз."""
        config = _config(post_hoc=False)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("src.audit.load_yaml_config", return_value=config),
            ):
                run_id, _ = self._train(root, config)
                folds_path = root / f"data/models/{run_id}/folds.json"
                payload = json.loads(folds_path.read_text(encoding="utf-8"))
                payload["folds"][0]["train_end"] = payload["folds"][0]["test_start"]
                folds_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                report = run_audit(run_id)

        self.assertEqual(report["checks"]["group-overlap"]["status"], "FAIL")
        self.assertIn("group-overlap", report["blocking_checks"])
        self.assertEqual(report["status"], "FAIL")
        self.assertTrue(report["downstream_blocked"])

    def test_future_source_lag_fails_point_in_time(self) -> None:
        """Отрицательный лаг источника делает point-in-time FAIL."""
        config = _config(post_hoc=False)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("src.audit.load_yaml_config", return_value=config),
            ):
                run_id, _ = self._train(root, config)
                registry_path = root / f"data/models/{run_id}/feature_registry.json"
                payload = json.loads(registry_path.read_text(encoding="utf-8"))
                payload["features"][0]["max_source_lag_days"] = -1
                registry_path.write_text(
                    json.dumps(payload, ensure_ascii=False),
                    encoding="utf-8",
                )
                report = run_audit(run_id)

        self.assertEqual(report["checks"]["point-in-time"]["status"], "FAIL")
        self.assertIn("point-in-time", report["blocking_checks"])
        self.assertEqual(report["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
