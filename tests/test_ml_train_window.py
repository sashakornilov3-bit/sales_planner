from __future__ import annotations

"""Тесты ограничения окна обучения и весов свежести."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml.features import DATE
from ml.train import _time_decay_weights, train_run
from storage import load_yaml_config, read_json
from tests.test_ml_pipeline import make_sales_frame


class MlTrainWindowTests(unittest.TestCase):
    """Проверяет train_start/max_train_weeks и time-decay веса."""

    def test_time_decay_weights_prefers_recent_rows(self) -> None:
        """Свежие наблюдения получают больший вес, чем старые."""
        frame = pd.DataFrame(
            {DATE: pd.to_datetime(["2024-01-01", "2024-07-01", "2024-12-30"])}
        )
        config = {
            "model": {
                "sample_weight": {
                    "enabled": True,
                    "mode": "time_decay",
                    "half_life_weeks": 26,
                    "min_weight": 0.1,
                }
            }
        }
        weights = _time_decay_weights(frame, config)
        self.assertIsNotNone(weights)
        assert weights is not None
        self.assertAlmostEqual(float(weights[-1]), 1.0)
        self.assertLess(float(weights[0]), float(weights[1]))
        self.assertLess(float(weights[1]), float(weights[2]))
        self.assertGreaterEqual(float(weights.min()), 0.1)

    def test_time_decay_weights_disabled_returns_none(self) -> None:
        """Выключенные веса не влияют на обучение."""
        frame = pd.DataFrame({DATE: pd.to_datetime(["2024-01-01", "2024-01-02"])})
        self.assertIsNone(_time_decay_weights(frame, {"model": {"sample_weight": {"enabled": False}}}))

    def test_train_run_applies_max_train_weeks_and_sample_weight(self) -> None:
        """Окно обучения и веса свежести применяются и попадают в metadata."""
        frame = make_sales_frame(days=500, clients=2, skus=2, nonpromo_marker="")
        config = copy.deepcopy(load_yaml_config("configs/model.yaml"))
        config["model"]["tuning"]["enabled"] = False
        config["model"]["params"].update({"n_estimators": 10, "max_depth": 3, "num_leaves": 7})
        config["validation"].update({"min_train_weeks": 52, "test_window_weeks": 1, "step_weeks": 1, "n_folds": 4})
        config["data"]["max_train_weeks"] = 90
        config["model"]["sample_weight"] = {
            "enabled": True,
            "mode": "time_decay",
            "half_life_weeks": 8,
            "min_weight": 0.1,
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            as_of = (frame["Дата"].max() - pd.Timedelta(days=30)).date().isoformat()
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("src.sufficiency.run_sufficiency", return_value={"verdict": {"selected_mode": "full", "calendar_days": 500, "regime": {"ml_allowed": True}, "override": {"applied": False}}, "warnings": []}),
                patch("src.sufficiency.apply_sufficiency_to_model_config", side_effect=lambda cfg, verdict: cfg),
            ):
                trained = train_run("configs/model.yaml", seed=7, input_path=str(source), as_of=as_of)
                self.assertTrue(any("max_train_weeks=90" in w for w in trained["warnings"]))
                self.assertTrue(any("Включены веса свежести" in w for w in trained["warnings"]))
                metadata = read_json(str(root / f"data/models/{trained['run_id']}/metadata.json"))
                self.assertEqual(metadata["train_window"]["max_train_weeks"], 90)
                self.assertTrue(metadata["sample_weight"]["enabled"])

    def test_train_run_applies_train_start(self) -> None:
        """Нижняя граница окна обучения отсекает старую историю."""
        frame = make_sales_frame(days=500, clients=2, skus=2, nonpromo_marker="")
        config = copy.deepcopy(load_yaml_config("configs/model.yaml"))
        config["model"]["tuning"]["enabled"] = False
        config["model"]["params"].update({"n_estimators": 10, "max_depth": 3, "num_leaves": 7})
        config["validation"].update({"min_train_weeks": 52, "test_window_weeks": 1, "step_weeks": 1, "n_folds": 4})
        config["data"]["train_start"] = "2023-01-01"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            as_of = (frame["Дата"].max() - pd.Timedelta(days=30)).date().isoformat()
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("src.sufficiency.run_sufficiency", return_value={"verdict": {"selected_mode": "full", "calendar_days": 500, "regime": {"ml_allowed": True}, "override": {"applied": False}}, "warnings": []}),
                patch("src.sufficiency.apply_sufficiency_to_model_config", side_effect=lambda cfg, verdict: cfg),
            ):
                trained = train_run("configs/model.yaml", seed=7, input_path=str(source), as_of=as_of)
                self.assertTrue(any("train_start=2023-01-01" in w for w in trained["warnings"]))
                metadata = read_json(str(root / f"data/models/{trained['run_id']}/metadata.json"))
                self.assertEqual(metadata["train_window"]["train_start"], "2023-01-01")


if __name__ == "__main__":
    unittest.main()
