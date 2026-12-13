from __future__ import annotations

"""Проверки объединённого LightGBM-обучения и оценки."""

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

from ml_fixtures import make_sales_frame
from src.lgbm import run_lgbm
from storage import load_yaml_config


class LgbmRunTests(unittest.TestCase):
    """Проверяет артефакты, конфигурацию и метрики run_lgbm."""

    def test_run_lgbm_writes_model_params_and_evaluation(self) -> None:
        """Один прогон создаёт model.txt, params.json и evaluation JSON."""
        frame = make_sales_frame(days=600, clients=2, skus=2, nonpromo_marker="")
        config = copy.deepcopy(load_yaml_config("configs/model.yaml"))
        config["model"]["tuning"]["enabled"] = False
        config["model"]["params"].update(
            {"n_estimators": 20, "max_depth": 3, "num_leaves": 7}
        )
        config["metrics"]["bootstrap_iterations"] = 20
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            with (
                patch("storage.data_root", return_value=root),
                patch("src.lgbm.load_yaml_config", return_value=config),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("ml.evaluate.load_yaml_config", return_value=config),
            ):
                result = run_lgbm(input_path=str(source))
            run_id = result["run_id"]
            model_dir = root / f"data/models/{run_id}"
            params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
            evaluation = json.loads(
                (root / f"data/evaluations/{run_id}.json").read_text(encoding="utf-8")
            )
            predictions = pd.read_parquet(model_dir / "fold_predictions.parquet")
            artifacts = {
                "model": (model_dir / "model.txt").is_file(),
                "params": (model_dir / "params.json").is_file(),
                "predictions": (model_dir / "fold_predictions.parquet").is_file(),
                "evaluation": (root / f"data/evaluations/{run_id}.json").is_file(),
            }

        self.assertTrue(all(artifacts.values()))
        self.assertFalse(predictions.empty)
        self.assertEqual(params["seed"], 42)
        self.assertEqual(params["num_threads"], 1)
        self.assertIs(params["deterministic"], True)
        self.assertEqual(params["grid"], config["model"]["tuning"]["grid"])
        self.assertGreater(params["training_rows"], 0)
        self.assertGreater(params["history_days"], 0)
        self.assertIn("sampling_flag", params)
        self.assertEqual(len(params["fold_params"]), 4)
        self.assertEqual(evaluation["run_id"], run_id)
        self.assertEqual(len(evaluation["splits"]), 4)
        for name in ("wape", "mase", "mae", "rmse"):
            self.assertIn(name, result["metadata"]["metrics"])
        self.assertTrue(any("Строк обучения" in note for note in result["notes"]))
        self.assertTrue(any("Дней истории" in note for note in result["notes"]))
        self.assertTrue(any("Сэмплирование" in note for note in result["notes"]))


if __name__ == "__main__":
    unittest.main()
