from __future__ import annotations

"""Тесты bias-коррекции прогноза."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ml.predict import _apply_bias_correction, _load_bias_correction


class BiasCorrectionTests(unittest.TestCase):
    """Проверяет расчёт и применение коэффициента смещения."""

    def test_load_bias_correction_uses_last_validation_folds(self) -> None:
        """Коэффициент считается по последним validation-folds и клипается."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pred = pd.DataFrame(
                {
                    "fold": [1, 1, 2, 2, 3, 3],
                    "y_true": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
                    "y_pred": [50.0, 50.0, 80.0, 80.0, 80.0, 80.0],
                }
            )
            path = root / "data/models/run1/fold_predictions.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pred.to_parquet(path, index=False)
            config = {"forecast": {"bias_correction": {"enabled": True, "folds": 2, "clip_min": 0.7, "clip_max": 1.3}}}
            with patch("storage.data_root", return_value=root):
                result = _load_bias_correction("run1", {"models": "data/models"}, config)
            self.assertTrue(result["applied"])
            self.assertEqual(result["folds_used"], 2)
            self.assertAlmostEqual(result["factor_raw"], 1.25)
            self.assertAlmostEqual(result["factor"], 1.25)

    def test_apply_bias_correction_scales_forecast_columns(self) -> None:
        """Коррекция масштабирует прогноз и интервалы."""
        output = pd.DataFrame(
            {
                "Прогноз шт": [10.0, 0.0],
                "Нижняя граница 80%": [8.0, 0.0],
                "Верхняя граница 80%": [12.0, 0.0],
                "Дата": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            }
        )
        corrected = _apply_bias_correction(output, {"applied": True, "factor": 1.2})
        self.assertAlmostEqual(corrected["Прогноз шт"].iloc[0], 12.0)
        self.assertAlmostEqual(corrected["Нижняя граница 80%"].iloc[0], 9.6)
        self.assertAlmostEqual(corrected["Верхняя граница 80%"].iloc[0], 14.4)
        self.assertTrue(pd.Timestamp("2024-01-01") == corrected["Дата"].iloc[0])

    def test_bias_correction_disabled_by_default(self) -> None:
        """Без включения флага коррекция не применяется."""
        result = _load_bias_correction("run1", {"models": "data/models"}, {"forecast": {}})
        self.assertFalse(result["applied"])
        self.assertEqual(result["reason"], "disabled")


if __name__ == "__main__":
    unittest.main()
