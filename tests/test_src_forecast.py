from __future__ import annotations

"""Сквозной тест дневного прогноза и top-down согласования."""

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
from src.audit import AuditBlockedError
from src.forecast import run_forecast
from storage import load_yaml_config


class ForecastTests(unittest.TestCase):
    """Проверяет 42 дня, draft-статус, интервал и reconciliation_check."""

    def test_forecast_and_reconciliation_contract(self) -> None:
        """Прогноз содержит 42 дня, статус draft и PASS по согласованию."""
        config = copy.deepcopy(load_yaml_config("configs/model.yaml"))
        config["model"]["tuning"]["enabled"] = False
        config["model"]["params"].update(
            {"n_estimators": 10, "max_depth": 3, "num_leaves": 7}
        )
        config["features"]["post_hoc"]["enabled"] = False
        config["features"]["post_hoc"]["unit_price"] = False
        frame = make_sales_frame(days=600, clients=2, skus=2, nonpromo_marker="")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("ml.predict.load_yaml_config", return_value=config),
                patch("src.audit.load_yaml_config", return_value=config),
                patch("src.forecast.load_yaml_config", return_value=config),
            ):
                trained = train_run(
                    config_path="configs/model.yaml",
                    seed=42,
                    input_path=str(source),
                )
                run_id = str(trained["run_id"])
                result = run_forecast(
                    run_id,
                    config_path="configs/model.yaml",
                    input_path=str(source),
                )
                audit_path = root / f"data/audits/{run_id}_leakage.json"
                blocked = json.loads(audit_path.read_text(encoding="utf-8"))
                blocked = {
                    **blocked,
                    "status": "FAIL",
                    "downstream_blocked": True,
                    "blocking_checks": ["post-hoc"],
                }
                audit_path.write_text(
                    json.dumps(blocked, ensure_ascii=False),
                    encoding="utf-8",
                )
                with self.assertRaises(AuditBlockedError):
                    run_forecast(
                        run_id,
                        config_path="configs/model.yaml",
                        input_path=str(source),
                    )
            output = result["forecast"]
            parquet_path = root / f"data/forecasts/{run_id}/forecast_6w.parquet"
            check_path = root / f"data/forecasts/{run_id}/reconciliation_check.json"
            check = json.loads(check_path.read_text(encoding="utf-8"))
            saved = pd.read_parquet(parquet_path)

        self.assertEqual(len(output), 4 * 42)
        self.assertEqual(output["Дата"].nunique(), 42)
        self.assertEqual(set(output["Статус"]), {"draft"})
        self.assertFalse(output[["Прогноз шт", "Прогноз кг", "Прогноз сумма без НДС"]].lt(0).any().any())
        self.assertTrue((output["Нижняя граница 80%"] <= output["Верхняя граница 80%"]).all())
        self.assertEqual(len(saved), len(output))
        self.assertEqual(result["output"], f"data/forecasts/{run_id}/forecast_6w.parquet")
        self.assertEqual(check["status"], "PASS")
        self.assertEqual(check["method"], "top_down_proportional")
        self.assertEqual(check["tolerance"], 0.005)
        self.assertEqual(check["parent_levels"], ["Категория"])
        self.assertGreater(check["history_rows"], 0)
        self.assertIn("negative_values_clipped", check)
        self.assertTrue(
            all(value <= 0.005 for value in check["max_relative_deviation"].values())
        )
        self.assertEqual(result["metadata"]["horizon_days"], 42)
        self.assertEqual(result["metadata"]["history_window_days"], 120)
        self.assertEqual(result["metadata"]["residual_quantiles"], [0.1, 0.9])
        self.assertEqual(result["metadata"]["status"], "draft")
        self.assertEqual(result["metadata"]["reconciliation_status"], "PASS")
        self.assertEqual(result["metadata"]["audit_status"], "PASS")


if __name__ == "__main__":
    unittest.main()
