from __future__ import annotations

"""Тесты дезагрегации шестинедельного плана в трёхнедельные интервалы."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from disaggregate import disaggregate
from storage import load_config

WEEK_STARTS = [
    "2026-01-05",
    "2026-01-12",
    "2026-01-19",
    "2026-01-26",
    "2026-02-02",
    "2026-02-09",
]


def make_plan(values: list[float]) -> dict:
    """Создаёт синтетический шестинедельный план."""
    return {
        "rows": [
            {
                "Клиент": "Клиент1",
                "Номенклатура": "SKU-1",
                "week_start": week,
                "value": value,
            }
            for week, value in zip(WEEK_STARTS, values)
        ],
        "warnings": [],
    }


def make_history() -> dict:
    """Создаёт историю только в первом трёхнедельном интервале."""
    return {
        "rows": [
            {
                "Клиент": "Клиент1",
                "Номенклатура": "SKU-1",
                "Адрес доставки": "Доставка1",
                "Дата": date,
                "value": 70.0,
            }
            for date in ("2026-01-05", "2026-01-12", "2026-01-19")
        ]
    }


class DisaggregateTests(unittest.TestCase):
    """Проверяет сохранение суммы и выбор весов дезагрегации."""

    def setUp(self) -> None:
        """Загружает конфигурацию."""
        self.config = load_config()

    def test_disaggregate_sum_preserved(self) -> None:
        """Сумма интервалов равна сумме исходного плана."""
        result = disaggregate(make_plan([10.0] * 6), make_history(), self.config)
        self.assertTrue(math.isclose(result["total"], 60.0, abs_tol=0.01))

    def test_disaggregate_proportional_by_history(self) -> None:
        """История в первом интервале даёт больший вес первому ведру."""
        result = disaggregate(make_plan([10.0] * 6), make_history(), self.config)
        first, second = (bucket["total"] for bucket in result["buckets"])
        self.assertGreater(first, second)
        self.assertAlmostEqual(second, 0.0, places=2)

    def test_disaggregate_uniform_fallback_without_history(self) -> None:
        """Без истории ведра равны и есть предупреждение."""
        result = disaggregate(make_plan([10.0] * 6), {"rows": []}, self.config)
        self.assertTrue(all(math.isclose(bucket["total"], 30.0, abs_tol=0.01) for bucket in result["buckets"]))
        self.assertTrue(result["warnings"])

    def test_disaggregate_zero_plan_returns_zeros(self) -> None:
        """Нулевой план остаётся нулевым."""
        result = disaggregate(make_plan([0.0] * 6), make_history(), self.config)
        self.assertEqual(result["total"], 0.0)

    def test_disaggregate_rounding_residual(self) -> None:
        """Остаток округления не теряет копейки."""
        result = disaggregate(make_plan([0.01, 0.01, 0.01, 0.01, 0.01, 0.0]), {"rows": []}, self.config)
        self.assertTrue(math.isclose(result["total"], 0.05, abs_tol=0.01))


if __name__ == "__main__":
    unittest.main()
