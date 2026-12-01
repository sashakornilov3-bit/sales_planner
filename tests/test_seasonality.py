from __future__ import annotations

"""Тесты сезонных индексов методом отношения к скользящему среднему."""

import math
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seasonality import apply_indices, compute_indices
from storage import load_config


def make_daily_baseline(weeks: int, amplitude: float = 0.2) -> dict:
    """Создаёт синтетическую ежедневную базовую линию заданной длины."""
    start = pd.Timestamp("2025-01-06")
    rows = []
    for offset in range(weeks * 7):
        date = start + pd.Timedelta(days=offset)
        seasonal = 1 + amplitude * math.sin(2 * math.pi * (offset // 7) / max(weeks, 1))
        rows.append(
            {
                "Клиент": "Клиент1",
                "Номенклатура": "SKU-1",
                "Адрес доставки": "Доставка1",
                "Дата": date.strftime("%Y-%m-%d"),
                "value": 10 * seasonal / 7,
            }
        )
    return {"rows": rows}


class SeasonalityTests(unittest.TestCase):
    """Проверяет расчёт и применение сезонных индексов."""

    def setUp(self) -> None:
        """Загружает конфигурацию."""
        self.config = load_config()

    def test_compute_indices_52_weeks(self) -> None:
        """Годовая история даёт нормализованные индексы по неделям."""
        result = compute_indices(make_daily_baseline(52), self.config)
        self.assertEqual(result["status"], "ok")
        self.assertGreaterEqual(len(result["indices"]), 50)
        mean_index = sum(result["indices"].values()) / len(result["indices"])
        self.assertAlmostEqual(mean_index, 1.0, delta=0.01)

    def test_compute_indices_short_history_marks_insufficient(self) -> None:
        """Короткая история помечается как недостаточная."""
        result = compute_indices(make_daily_baseline(10), self.config)
        self.assertEqual(result["status"], "[НЕДОСТАТОЧНО ДАННЫХ]")
        self.assertTrue(result["warnings"])

    def test_apply_indices_multiplies_value(self) -> None:
        """Индекс умножает недельное значение плана."""
        rows = [{"week_start": "2025-01-06", "value": 10.0}]
        adjusted = apply_indices(rows, {"2": 1.5}, self.config)
        self.assertEqual(adjusted[0]["value"], 15.0)
        self.assertEqual(rows[0]["value"], 10.0)

    def test_compute_indices_zero_series_skips(self) -> None:
        """Ряд из нулей не вызывает деления на ноль."""
        baseline = make_daily_baseline(52, amplitude=0.0)
        for row in baseline["rows"]:
            row["value"] = 0.0
        result = compute_indices(baseline, self.config)
        self.assertEqual(result["status"], "[НЕДОСТАТОЧНО ДАННЫХ]")
        self.assertEqual(result["indices"], {})


if __name__ == "__main__":
    unittest.main()
