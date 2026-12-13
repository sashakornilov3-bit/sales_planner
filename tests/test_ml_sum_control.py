from __future__ import annotations

"""Тесты контроля дневного итога non-promo прогноза."""

import sys
import unittest
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.features import DATE
from ml.predict import _apply_sum_control, _reference_totals


class SumControlTests(unittest.TestCase):
    """Проверяет reference и пропорциональное ограничение суммы."""

    def test_reference_falls_back_to_day_of_week(self) -> None:
        """Короткая история использует day-of-week fallback."""
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        panel = pd.DataFrame({DATE: dates, "y_nonpromo": [10.0] * len(dates)})
        future = pd.date_range("2024-01-11", periods=2, freq="D")
        config = {
            "forecast": {
                "sum_control": {
                    "enabled": True,
                    "method": "ets",
                    "min_history_days": 56,
                    "fallback_window_days": 56,
                }
            }
        }
        reference, method, warnings_list = _reference_totals(panel, future, config)
        self.assertEqual(method, "dow")
        self.assertTrue(warnings_list)
        self.assertTrue((reference == 10.0).all())

    def test_apply_sum_control_scales_components(self) -> None:
        """Превышение reference ограничивается пропорционально."""
        prediction = pd.DataFrame(
            {
                "_primary": [100.0],
                "_nonpromo": [100.0],
                "_lower": [90.0],
                "_upper": [110.0],
            }
        )
        result = _apply_sum_control(prediction, reference_total=10.0, max_ratio=2.0)
        self.assertTrue(bool(result.loc[0, "_control_applied"]))
        self.assertAlmostEqual(float(result.loc[0, "_primary"]), 20.0)
        self.assertAlmostEqual(float(result.loc[0, "_nonpromo"]), 20.0)
        self.assertAlmostEqual(float(result.loc[0, "_lower"]), 18.0)
        self.assertAlmostEqual(float(result.loc[0, "_upper"]), 22.0)

    def test_apply_sum_control_keeps_total_below_limit(self) -> None:
        """Итог ниже reference*max_ratio не масштабируется."""
        prediction = pd.DataFrame(
            {
                "_primary": [10.0],
                "_nonpromo": [10.0],
                "_lower": [9.0],
                "_upper": [11.0],
            }
        )
        result = _apply_sum_control(prediction, reference_total=10.0, max_ratio=2.0)
        self.assertFalse(bool(result.loc[0, "_control_applied"]))
        self.assertAlmostEqual(float(result.loc[0, "_primary"]), 10.0)

    def test_reconcile_scales_up_and_down_to_reference(self) -> None:
        """Reconcile приводит дневной итог к reference в обе стороны."""
        prediction = pd.DataFrame(
            {
                "_primary": [5.0, 20.0],
                "_nonpromo": [5.0, 20.0],
                "_lower": [4.0, 16.0],
                "_upper": [6.0, 24.0],
            }
        )
        result = _apply_sum_control(
            prediction, reference_total=10.0, max_ratio=2.0, mode="reconcile"
        )
        self.assertTrue(bool(result.loc[0, "_control_applied"]))
        self.assertAlmostEqual(float(result["_primary"].sum()), 10.0)
        self.assertAlmostEqual(float(result["_nonpromo"].sum()), 10.0)


if __name__ == "__main__":
    unittest.main()
