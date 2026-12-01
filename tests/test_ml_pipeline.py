from __future__ import annotations

"""Сквозной синтетический тест ML-контура."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml.evaluate import evaluate_run
from ml.features import feature_dataset_run
from ml.leakage_audit import audit_run
from ml.predict import predict_run
from ml.train import train_run
from ml_fixtures import make_sales_frame
from storage import load_yaml_config


class MlPipelineTests(unittest.TestCase):
    """Проверяет признаки → train → audit → evaluate → predict."""

    def test_full_ml_cycle_on_synthetic_data(self) -> None:
        """Полный цикл создаёт модель, отчёты и прогноз с валидным контрактом."""
        frame = make_sales_frame(days=600, clients=2, skus=2)
        config = copy.deepcopy(load_yaml_config("configs/model.yaml"))
        config["model"]["tuning"]["enabled"] = False
        config["model"]["params"].update({"n_estimators": 20, "max_depth": 3, "num_leaves": 7})
        config["metrics"]["bootstrap_iterations"] = 50
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("ml.evaluate.load_yaml_config", return_value=config),
                patch("ml.predict.load_yaml_config", return_value=config),
                patch("ml.leakage_audit.load_yaml_config", return_value=config),
                patch("ml.features.load_yaml_config", return_value=config),
            ):
                features = feature_dataset_run(input_path=str(source))
                self.assertTrue((root / "data/features/features.parquet").is_file())
                self.assertGreater(features["metadata"]["rows"], 0)
                trained = train_run("configs/model.yaml", seed=11, input_path=str(source))
                run_id = trained["run_id"]
                self.assertTrue((root / f"data/models/{run_id}/model.txt").is_file())
                report = audit_run(run_id)
                self.assertNotEqual(report["status"], "critical")
                evaluation = evaluate_run(run_id, "client")
                self.assertTrue(evaluation["splits"])
                latest_evaluation = evaluate_run(None, "category")
                self.assertEqual(latest_evaluation["run_id"], run_id)
                self.assertFalse(
                    any(
                        row["метрика"] == "wape" and pd.isna(row["значение"])
                        for row in evaluation["rows"]
                        if row["разбиение"].startswith("fold ")
                    )
                )
                forecast = predict_run(
                    run_id,
                    "1w",
                    "client,sku",
                    input_path=str(source),
                )
                output = forecast["forecast"]
                self.assertEqual(len(output), 28)
                self.assertTrue((root / f"data/forecasts/{run_id}/forecast_1w.parquet").is_file())
                required = {
                    "Клиент",
                    "Номенклатура",
                    "Адрес доставки",
                    "Дата",
                    "Прогноз шт",
                    "Прогноз кг",
                    "Прогноз сумма без НДС",
                    "Нижняя граница 80%",
                    "Верхняя граница 80%",
                    "Версия",
                    "Статус",
                }
                self.assertTrue(required.issubset(output.columns))
                self.assertFalse(output["Прогноз шт"].isna().any())
                self.assertTrue((output["Прогноз шт"] >= 0).all())
                self.assertTrue((output["Прогноз кг"] >= 0).all())
                self.assertTrue((output["Прогноз сумма без НДС"] >= 0).all())

    def test_audit_detects_short_history_before_training(self) -> None:
        """Короткая история не даёт обучить модель и не создаёт артефакты."""
        frame = make_sales_frame(days=120, clients=1, skus=1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "short.parquet"
            frame.to_parquet(source, index=False)
            with patch("storage.data_root", return_value=root):
                with self.assertRaises(ValueError):
                    train_run("configs/model.yaml", seed=3, input_path=str(source))


if __name__ == "__main__":
    unittest.main()
