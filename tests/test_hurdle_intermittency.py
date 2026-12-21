from __future__ import annotations

"""Тесты intermittency-признаков и hurdle-фильтра."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ml.train import train_run
from ml.predict import predict_run
from storage import load_yaml_config, read_json
from tests.test_ml_pipeline import make_sales_frame


class HurdleIntermittencyTests(unittest.TestCase):
    """Проверяет признаки ритма заказов и hurdle-модель."""

    def test_train_and_predict_with_hurdle_and_intermittency(self) -> None:
        """Hurdle-модель сохраняется и применяется при прогнозе."""
        frame = make_sales_frame(days=500, clients=2, skus=2, nonpromo_marker="")
        config = copy.deepcopy(load_yaml_config("configs/model.yaml"))
        config["model"]["tuning"]["enabled"] = False
        config["model"]["params"].update({"n_estimators": 10, "max_depth": 3, "num_leaves": 7})
        config["validation"].update({"min_train_weeks": 52, "test_window_weeks": 1, "step_weeks": 1, "n_folds": 4})
        config["model"]["hurdle"] = {"enabled": True, "tau": 0.35}
        config["features"]["intermittency"] = {"enabled": True, "windows": [7, 14], "alpha": 0.2}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            as_of = (frame["Дата"].max() - pd.Timedelta(days=30)).date().isoformat()
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("ml.predict.load_yaml_config", return_value=config),
                patch("src.sufficiency.run_sufficiency", return_value={"verdict": {"selected_mode": "full", "calendar_days": 500, "regime": {"ml_allowed": True}, "override": {"applied": False}}, "warnings": []}),
                patch("src.sufficiency.apply_sufficiency_to_model_config", side_effect=lambda cfg, verdict: cfg),
            ):
                trained = train_run("configs/model.yaml", seed=7, input_path=str(source), as_of=as_of)
                run_id = trained["run_id"]
                meta = read_json(str(root / f"data/models/{run_id}/metadata.json"))
                self.assertTrue(meta["hurdle"]["enabled"])
                model_dir = root / f"data/models/{run_id}"
                if meta["hurdle"]["model_file"]:
                    self.assertTrue((model_dir / "model_hurdle.txt").is_file())
                pred = predict_run(run_id=run_id, horizon="2w", level="sku,client", config_path="configs/model.yaml", as_of=as_of)
                self.assertIn("hurdle", pred["metadata"])
                self.assertTrue(any("Hurdle" in w for w in pred.get("warnings", [])))


if __name__ == "__main__":
    unittest.main()
