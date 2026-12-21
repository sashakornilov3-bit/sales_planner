from __future__ import annotations

"""Тесты ансамбля недельного прогноза LightGBM и ETS."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.ensemble import blend_forecast, read_ets_forecast, select_weight
from ml.features import DATE, ENTITY_KEYS


def _future_frame() -> pd.DataFrame:
    """Возвращает двухстрочную недельную панель LightGBM."""
    rows = []
    for index, (client, sku, value) in enumerate(
        [("Клиент1", "SKU1", 100.0), ("Клиент2", "SKU2", 50.0)]
    ):
        rows.append(
            {
                ENTITY_KEYS[0]: client,
                ENTITY_KEYS[1]: sku,
                ENTITY_KEYS[2]: "Все",
                DATE: pd.Timestamp("2024-01-09") + pd.Timedelta(days=index * 7),
                "_primary": value,
                "_primary_raw": value,
                "_nonpromo": value,
                "_promo": 0.0,
                "_lower": value * 0.9,
                "_upper": value * 1.1,
                "_control_applied": False,
            }
        )
    return pd.DataFrame(rows)


def _ets_frame() -> pd.DataFrame:
    """Возвращает таблицу ETS для всех строк тестовой панели."""
    return pd.DataFrame(
        {
            ENTITY_KEYS[0]: ["Клиент1", "Клиент2"],
            ENTITY_KEYS[1]: ["SKU1", "SKU2"],
            ENTITY_KEYS[2]: ["Все", "Все"],
            DATE: [pd.Timestamp("2024-01-09"), pd.Timestamp("2024-01-16")],
            "_ets_primary": [200.0, 30.0],
        }
    )


def _ets_rows(metric: str = "units") -> list[dict[str, object]]:
    """Возвращает тестовый ETS-прогноз на две недели."""
    return [
        {
            ENTITY_KEYS[0]: "Клиент1",
            ENTITY_KEYS[1]: "SKU1",
            ENTITY_KEYS[2]: "Все",
            "week_end": "2024-01-09",
            "forecast": 200.0,
        },
        {
            ENTITY_KEYS[0]: "Клиент2",
            ENTITY_KEYS[1]: "SKU2",
            ENTITY_KEYS[2]: "Все",
            "week_end": "2024-01-16",
            "forecast": 30.0,
        },
    ]


class EnsembleTests(unittest.TestCase):
    """Проверяет веса, чтение ETS и блендинг прогноза."""

    def test_blend_forecast_combines_primary_and_scales_components(self) -> None:
        """Строки с ETS получают взвешенный прогноз и итоги."""
        result, warnings_list = blend_forecast(_future_frame(), _ets_frame(), 0.5)
        self.assertEqual(warnings_list, [])
        self.assertAlmostEqual(float(result.loc[0, "_primary"]), 150.0)
        self.assertAlmostEqual(float(result.loc[0, "_nonpromo"]), 150.0)
        self.assertAlmostEqual(float(result.loc[0, "_lower"]), 135.0)
        self.assertAlmostEqual(float(result.loc[0, "_upper"]), 165.0)
        self.assertAlmostEqual(float(result.loc[1, "_primary"]), 40.0)

    def test_blend_forecast_keeps_rows_without_ets(self) -> None:
        """Для строк без ETS прогноз LightGBM остаётся прежним."""
        result, warnings_list = blend_forecast(_future_frame(), _ets_frame().head(1), 0.5)
        self.assertTrue(warnings_list)
        self.assertAlmostEqual(float(result.loc[1, "_primary"]), 50.0)
        self.assertAlmostEqual(float(result.loc[1, "_nonpromo"]), 50.0)
        self.assertEqual(float(result.loc[1, "_ensemble_weight"]), 0.0)

    def test_select_weight_validation_uses_last_fresh_fold(self) -> None:
        """Вес validation берётся по последнему свежему фолду, а не по среднему."""
        evaluation = {
            "rows": [
                {
                    "модель": "lightgbm",
                    "метрика": "wape",
                    "разбиение": "fold 1",
                    "значение": 0.8,
                },
                {
                    "модель": "lightgbm",
                    "метрика": "wape",
                    "разбиение": "fold 2",
                    "значение": 0.6,
                },
            ]
        }
        ets_report = {
            "run_id": "run1",
            "metric": "units",
            "as_of": "2024-01-02",
            "horizon_weeks": 6,
            "metrics": {"wape": 0.5},
            "folds": [
                {"fold": 1, "metrics": {"wape": 0.2}},
                {"fold": 2, "metrics": {"wape": 0.4}},
            ],
            "forecast": _ets_rows(),
        }
        config = {
            "forecast": {
                "ensemble": {
                    "enabled": True,
                    "weight_mode": "validation",
                    "min_weight": 0.0,
                    "max_weight": 0.8,
                }
            }
        }

        def fake_read(path: str) -> dict[str, object]:
            return ets_report if path.endswith("_ets.json") else evaluation

        with mock.patch("ml.ensemble.read_json", side_effect=fake_read):
            weight, mode, warnings_list = select_weight(
                config, "run1", {"evaluations": "data/evaluations"}, "units", "2024-01-02", 42
            )
        self.assertEqual(mode, "validation")
        self.assertAlmostEqual(weight, 0.6 / (0.6 + 0.4))
        self.assertTrue(any("последнему свежему фолду" in item for item in warnings_list))

    def test_select_weight_auto_disables_ets_when_worse_on_last_fold(self) -> None:
        """ETS отключается, если на последнем свежем фолде он хуже LightGBM."""
        evaluation = {
            "rows": [
                {"модель": "lightgbm", "метрика": "wape", "разбиение": "fold 1", "значение": 0.4},
                {"модель": "lightgbm", "метрика": "wape", "разбиение": "fold 2", "значение": 0.5},
            ]
        }
        ets_report = {
            "run_id": "run1",
            "metric": "units",
            "as_of": "2024-01-02",
            "horizon_weeks": 6,
            "metrics": {"wape": 0.4},
            "folds": [
                {"fold": 1, "metrics": {"wape": 0.3}},
                {"fold": 2, "metrics": {"wape": 0.8}},
            ],
            "forecast": _ets_rows(),
        }
        config = {
            "forecast": {
                "ensemble": {
                    "enabled": True,
                    "weight_mode": "validation",
                    "min_weight": 0.1,
                    "max_weight": 0.8,
                }
            }
        }

        def fake_read(path: str) -> dict[str, object]:
            return ets_report if path.endswith("_ets.json") else evaluation

        with mock.patch("ml.ensemble.read_json", side_effect=fake_read):
            weight, mode, warnings_list = select_weight(
                config, "run1", {"evaluations": "data/evaluations"}, "units", "2024-01-02", 42
            )
        self.assertEqual(mode, "validation")
        self.assertEqual(weight, 0.0)
        self.assertTrue(any("отключён" in item.lower() for item in warnings_list))

    def test_select_weight_validation_mean_scope_keeps_average(self) -> None:
        """Явный scope mean сохраняет прежнее среднее по всем фолдам."""
        evaluation = {
            "rows": [
                {"модель": "lightgbm", "метрика": "wape", "разбиение": "fold 1", "значение": 0.4},
                {"модель": "lightgbm", "метрика": "wape", "разбиение": "fold 2", "значение": 0.6},
            ]
        }
        ets_report = {
            "run_id": "run1",
            "metric": "units",
            "as_of": "2024-01-02",
            "horizon_weeks": 6,
            "metrics": {"wape": 0.8},
            "folds": [
                {"fold": 1, "metrics": {"wape": 0.7}},
                {"fold": 2, "metrics": {"wape": 0.9}},
            ],
            "forecast": _ets_rows(),
        }
        config = {
            "forecast": {
                "ensemble": {
                    "enabled": True,
                    "weight_mode": "validation",
                    "validation_scope": "mean",
                    "min_weight": 0.0,
                    "max_weight": 0.8,
                }
            }
        }

        def fake_read(path: str) -> dict[str, object]:
            return ets_report if path.endswith("_ets.json") else evaluation

        with mock.patch("ml.ensemble.read_json", side_effect=fake_read):
            weight, _, warnings_list = select_weight(
                config, "run1", {"evaluations": "data/evaluations"}, "units", "2024-01-02", 42
            )
        self.assertAlmostEqual(weight, 0.5 / 1.3)
        self.assertTrue(any("среднему WAPE" in item for item in warnings_list))

    def test_select_weight_rejects_metric_mismatch(self) -> None:
        """Несовпадение метрики ETS и модели завершается ошибкой."""
        ets_report = {
            "run_id": "run1",
            "metric": "kg",
            "as_of": "2024-01-02",
            "horizon_weeks": 6,
            "metrics": {"wape": 0.8},
            "forecast": _ets_rows(),
        }
        config = {
            "forecast": {
                "ensemble": {
                    "enabled": True,
                    "weight_mode": "validation",
                }
            }
        }

        def fake_read(path: str) -> dict[str, object]:
            return ets_report if path.endswith("_ets.json") else {"rows": []}

        with mock.patch("ml.ensemble.read_json", side_effect=fake_read):
            with self.assertRaises(ValueError):
                select_weight(
                    config, "run1", {"evaluations": "data/evaluations"}, "units", "2024-01-02", 42
                )

    def test_read_ets_forecast_filters_invalid_rows(self) -> None:
        """Чтение ETS отбрасывает строки без даты и значения."""
        rows = _ets_rows()
        rows.append({**rows[0], "week_end": "bad", "forecast": 10.0})
        rows.append({**rows[0], "week_end": "2024-01-23", "forecast": None})
        report = {
            "run_id": "run1",
            "metric": "units",
            "as_of": "2024-01-02",
            "horizon_weeks": 6,
            "forecast": rows,
        }
        with mock.patch("ml.ensemble.read_json", return_value=report):
            frame = read_ets_forecast(
                "run1", {"evaluations": "data/evaluations"}, "units", "2024-01-02", 42
            )
        self.assertEqual(len(frame), 2)
        self.assertTrue((frame[DATE] <= pd.Timestamp("2024-01-16")).all())


if __name__ == "__main__":
    unittest.main()
