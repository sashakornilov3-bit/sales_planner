from __future__ import annotations

"""Тесты intermittent ETS (Croston-SBA)."""

import unittest

import numpy as np

from src.ets import _croston_sba, _fit_forecast


class CrostonSbaTests(unittest.TestCase):
    """Проверяет Croston-SBA для разреженных рядов."""

    def test_croston_sba_returns_non_negative_constant_forecast(self) -> None:
        """SBA даёт неотрицательный прогноз для прерывистого ряда."""
        values = np.array([0, 0, 10, 0, 0, 0, 12, 0, 0, 8, 0, 0], dtype=float)
        forecast = _croston_sba(values, 4)
        self.assertEqual(len(forecast), 4)
        self.assertTrue(np.all(forecast >= 0))
        self.assertTrue(np.allclose(forecast, forecast[0]))

    def test_fit_forecast_supports_croston_method(self) -> None:
        """_fit_forecast выбирает Croston-SBA по имени метода."""
        values = np.array([0, 5, 0, 0, 7, 0, 0, 6, 0, 0, 0, 5], dtype=float)
        forecast, seasonality, _, fallback, _ = _fit_forecast(values, 3, method="croston_sba")
        self.assertEqual(seasonality, "croston_sba")
        self.assertFalse(fallback)
        self.assertEqual(len(forecast), 3)
        self.assertTrue(np.all(forecast >= 0))


if __name__ == "__main__":
    unittest.main()
