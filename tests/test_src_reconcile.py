from __future__ import annotations

"""Проверки top-down согласования прогноза."""

import sys
import unittest
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reconcile import reconcile_forecast


class ReconcileTests(unittest.TestCase):
    """Проверяет обрезку отрицательных значений и допуск."""

    def _frame(self, quantity: float) -> pd.DataFrame:
        """Готовит две сущности одной категории на одну дату."""
        return pd.DataFrame(
            {
                "Клиент": ["C1", "C1"],
                "Номенклатура": ["S1", "S2"],
                "Адрес доставки": ["A1", "A2"],
                "Дата": [pd.Timestamp("2024-12-31")] * 2,
                "Категория": ["К1", "К1"],
                "Прогноз шт": [quantity, 10.0],
                "Прогноз кг": [quantity / 2, 5.0],
                "Прогноз сумма без НДС": [quantity * 10, 100.0],
                "Нижняя граница 80%": [quantity / 2, 5.0],
                "Верхняя граница 80%": [quantity, 10.0],
            }
        )

    def test_negative_values_clipped_and_totals_preserved(self) -> None:
        """Отрицательное значение обрезается, родительский итог сохраняется."""
        history = pd.DataFrame(
            {
                "Клиент": ["C1", "C1"],
                "Номенклатура": ["S1", "S2"],
                "Адрес доставки": ["A1", "A2"],
                "Дата": [pd.Timestamp("2024-12-30")] * 2,
                "Категория": ["К1", "К1"],
                "qty": [5.0, 5.0],
                "kg": [2.5, 2.5],
                "amount_no_vat": [50.0, 50.0],
            }
        )
        config = {
            "reconciliation": {
                "method": "top_down_proportional",
                "hierarchy_tolerance": 0.005,
            }
        }
        frame = self._frame(-5.0)
        result, report = reconcile_forecast(frame, history, config, "run")
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["negative_values_clipped"]["Прогноз шт"], 1)
        self.assertGreaterEqual(result["Прогноз шт"].min(), 0)
        self.assertAlmostEqual(result["Прогноз шт"].sum(), 10.0)
        self.assertLessEqual(
            max(report["max_relative_deviation"].values()),
            0.005,
        )

    def test_unknown_method_rejected(self) -> None:
        """Неизвестный метод не маскируется под top-down."""
        config = {"reconciliation": {"method": "unknown"}}
        with self.assertRaises(ValueError):
            reconcile_forecast(self._frame(1.0), None, config, "run")


if __name__ == "__main__":
    unittest.main()
