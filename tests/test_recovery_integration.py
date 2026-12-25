"""Integration with a deterministic test double, not a trained forecasting model."""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml.predict import predict_run
from ml.train import train_run
from storage import load_yaml_config
from tests.ml_fixtures import make_sales_frame


class FrozenTestBooster:
    def __init__(self, model_file=None):
        pass

    def predict(self, matrix):
        return pd.to_numeric(matrix["lag_1"], errors="coerce").fillna(0).to_numpy() + 1

    def save_model(self, path):
        Path(path).write_text("TEST DOUBLE ONLY", encoding="utf-8")

    def feature_importance(self, importance_type=None):
        return np.ones(len(self.columns))


def fit_test_double(_train, columns, *_args, **_kwargs):
    model = FrozenTestBooster()
    model.columns = columns
    return model


class RecoveryIntegrationTests(unittest.TestCase):
    def test_train_save_predict_conservation_and_cold_start(self):
        config = load_yaml_config("configs/model_hierarchical.yaml")
        config["features"]["calendar"] = False  # holidays unavailable in QA
        config["model"]["params"]["n_estimators"] = 3
        fact = make_sales_frame(days=800, clients=1, skus=2, nonpromo_marker="")
        fact["Вид операции (промо)"] = ""
        origin = fact["Дата"].max().normalize()
        origin -= pd.Timedelta(days=(origin.dayofweek - 1) % 7)
        # New SKU enters the final test windows: never drop it due to insufficient lags.
        new = fact[(fact["Номенклатура"] == "SKU0") & (fact["Дата"] > origin - pd.Timedelta(days=35))].copy()
        new["Номенклатура"] = "SKU_NEW"
        fact = pd.concat([fact, new], ignore_index=True)
        regime = {"regime": {"ml_allowed": True, "allow_yearly_lag": False}, "selected_mode": "synthetic"}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "fact.parquet"
            fact.to_parquet(source)
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("ml.predict.load_yaml_config", return_value=config),
                patch("src.sufficiency.run_sufficiency", return_value={"verdict": regime}),
                patch("src.ingest.prepare_fact", return_value={"cleaned_fact": str(source), "as_of": str(origin.date())}),
                patch("ml.train._library_version", return_value="TEST_DOUBLE_ONLY"),
                patch("ml.train._fit_model", side_effect=fit_test_double),
                patch.dict(sys.modules, {"lightgbm": types.SimpleNamespace(Booster=FrozenTestBooster)}),
            ):
                trained = train_run("configs/model_hierarchical.yaml", 42, str(source), as_of=str(origin.date()))
                run_id = trained["run_id"]
                model_dir = root / "data/models" / run_id
                frozen = pd.read_parquet(model_dir / "fold_predictions.parquet")
                self.assertEqual(len(frozen["fold"].unique()), 4)
                self.assertTrue(frozen["forecast_cold_start"].any())
                self.assertTrue((frozen.loc[frozen["forecast_cold_start"], "y_pred"] == 0).all())
                self.assertEqual(set(frozen["horizon_week"]), set(range(1, 7)))
                self.assertFalse((root / "data/models/latest.json").exists())
                result = predict_run(run_id, "6w", config_path="configs/model_hierarchical.yaml",
                                     input_path=str(source), as_of=str(origin.date()))
                self.assertEqual(result["metadata"]["promotion_status"], "HOLD")
                self.assertEqual(result["metadata"]["available_through"], str((origin - pd.Timedelta(days=7)).date()))
                self.assertAlmostEqual(result["metadata"]["sum_control"]["total_before"],
                                       result["forecast"]["Прогноз шт"].sum())
                self.assertEqual(result["forecast"]["Дата"].min(), origin + pd.Timedelta(days=1))
                self.assertEqual(result["forecast"]["Дата"].max(), origin + pd.Timedelta(days=42))
                with self.assertRaisesRegex(ValueError, "уже существует"):
                    predict_run(run_id, "6w", config_path="configs/model_hierarchical.yaml",
                                input_path=str(source), as_of=str(origin.date()))
                from ml.export import export_run
                with self.assertRaisesRegex(ValueError, "точный прогноз"):
                    export_run(run_id, "configs/model_hierarchical.yaml", horizon="3w")
                artifact_dir = os.environ.get("RECOVERY_QA_ARTIFACTS")
                if artifact_dir:
                    dest = Path(artifact_dir)
                    dest.mkdir(parents=True, exist_ok=True)
                    frozen["evidence_type"] = "SYNTHETIC_TEST_DOUBLE_NOT_MODEL_QUALITY"
                    frozen.to_csv(dest / "BENCHMARK_SYNTHETIC.csv", index=False)
                    result["forecast"].assign(evidence_type="SYNTHETIC_TEST_DOUBLE_NOT_MODEL_QUALITY").to_csv(
                        dest / "FORECAST_SYNTHETIC.csv", index=False
                    )
                    (dest / "smoke_summary.txt").write_text(
                        f"TEST DOUBLE ONLY\nrun_id={run_id}\nfolds={len(frozen['fold'].unique())}\n"
                        f"frozen_rows={len(frozen)}\ncold_start_rows={frozen['forecast_cold_start'].sum()}\n"
                        f"forecast_rows={len(result['forecast'])}\norigin={origin.date()}\n"
                        f"available_through={result['metadata']['available_through']}\n"
                        f"sum_before={result['metadata']['sum_control']['total_before']}\n"
                        f"sum_after={result['forecast']['Прогноз шт'].sum()}\nstatus=HOLD\n",
                        encoding="utf-8",
                    )


if __name__ == "__main__":
    unittest.main()
