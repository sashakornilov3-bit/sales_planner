from __future__ import annotations

"""Тесты недельной иерархической панели и развёртки прогноза."""

import sys
import unittest
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.features import DATE, ENTITY_KEYS, prepare_panel
from ml.hierarchical import (
    _allocation_table,
    aggregate_weekly_frame,
    disaggregate_forecast,
)
from ml.train import _candidate_params, _native_params
from storage import load_config


def _config() -> dict:
    """Возвращает минимальную конфигурацию иерархического режима."""
    return {
        "data": {"frequency": "W", "metric": "units"},
        "target": {"censoring_days": 7},
        "metric_columns": {"units": "Отгружено шт"},
        "forecast": {
            "promo_scenario": "none",
            "hierarchical": {
                "enabled": True,
                "address_share_window_days": 84,
                "day_share_alpha": 0.0,
            },
        },
    }


def _frame() -> pd.DataFrame:
    """Строит синтетический факт с адресами и промо-строкой."""
    dates = pd.date_range("2024-01-03", "2024-02-20", freq="D")
    rows = []
    for client in ("Клиент1", "Клиент2"):
        for sku in ("SKU1", "SKU2"):
            for address in ("Адрес1", "Адрес2"):
                for date in dates:
                    rows.append(
                        {
                            "Клиент": client,
                            "Номенклатура": sku,
                            "Адрес доставки": address,
                            DATE: date,
                            "Отгружено шт": 1.0,
                            "Отгружено кг": 0.5,
                            "Сумма без НДС": 10.0,
                            "Вид операции (промо)": "",
                            "Тип промо": "",
                            "Статья промо": "",
                            "Супер Категория": "Супер",
                            "Категория": "Категория",
                            "Группа": "Группа",
                            "Торговая марка": "Марка",
                            "Канал продаж": "Канал",
                            "ФорматТТ": "Формат",
                            "Область": address,
                        }
                    )
    frame = pd.DataFrame(rows)
    frame.loc[frame.index[:3], "Вид операции (промо)"] = "Промо"
    return frame


class HierarchicalTests(unittest.TestCase):
    """Проверяет агрегацию, доли и сохранение суммы при развёртке."""

    def setUp(self) -> None:
        self.horizons = load_config()
        self.config = _config()

    def test_weekly_aggregation_collapses_addresses(self) -> None:
        """Недельная панель суммирует дни и заменяет адрес на «Все»."""
        frame = _frame()
        weekly = aggregate_weekly_frame(
            frame, self.horizons, self.config, "units", "2024-02-20"
        )
        self.assertTrue(weekly[ENTITY_KEYS[2]].eq("Все").all())
        self.assertTrue(weekly[DATE].dt.day_of_week.eq(1).all())
        self.assertGreater(len(weekly), 0)
        self.assertLess(weekly["Отгружено шт"].sum(), frame["Отгружено шт"].sum())

    def test_allocation_shares_sum_to_one(self) -> None:
        """Доли адресов по дням недели нормированы на каждом ключе."""
        allocation = _allocation_table(
            _frame(), self.horizons, self.config, "units", "2024-02-20"
        )
        totals = allocation.groupby([ENTITY_KEYS[0], ENTITY_KEYS[1]])["share"].sum()
        self.assertTrue((totals.sub(1.0).abs() < 1e-9).all())
        self.assertEqual(set(allocation[ENTITY_KEYS[2]]), {"Адрес1", "Адрес2"})

    def test_disaggregation_preserves_total_and_adds_days(self) -> None:
        """Развёртка сохраняет недельный итог и даёт 7 дней на неделю."""
        frame = _frame()
        weekly = aggregate_weekly_frame(
            frame, self.horizons, self.config, "units", "2024-02-20"
        )
        week_end = weekly[DATE].max()
        forecast = weekly[weekly[DATE].eq(week_end)][[*ENTITY_KEYS, DATE, "Отгружено шт"]].copy()
        forecast = forecast.rename(columns={"Отгружено шт": "Прогноз шт"})
        forecast["Прогноз шт"] = 700.0
        forecast["Версия"] = "test"
        forecast["Статус"] = "требует валидации"
        for name in (
            "Супер Категория",
            "Категория",
            "Группа",
            "Торговая марка",
            "Канал продаж",
            "ФорматТТ",
            "Область",
        ):
            forecast[name] = "значение"
        output = disaggregate_forecast(
            forecast, frame, self.horizons, self.config, "units", week_end
        )
        self.assertAlmostEqual(
            float(output["Прогноз шт"].sum()), float(forecast["Прогноз шт"].sum())
        )
        self.assertEqual(output[DATE].nunique(), 7)
        self.assertGreater(output[ENTITY_KEYS[2]].nunique(), 1)

    def test_candidate_params_keep_configured_l1_objective(self) -> None:
        """Конфиг с отключённым tuning сохраняет regression_l1."""
        config = _config()
        config["model"] = {
            "params": {"objective": "regression_l1", "n_estimators": 10},
            "tuning": {"enabled": False},
            "deterministic": True,
            "num_threads": 1,
        }
        params = _candidate_params(config, 42)[0]
        self.assertEqual(params["objective"], "regression_l1")
        native, rounds = _native_params(params, 42)
        self.assertEqual(native["objective"], "regression_l1")
        self.assertEqual(rounds, 10)

    def test_prepare_panel_uses_weekly_calendar(self) -> None:
        """prepare_panel строит календарь с недельным шагом."""
        frame = _frame()
        weekly = aggregate_weekly_frame(
            frame, self.horizons, self.config, "units", "2024-02-20"
        )
        panel = prepare_panel(
            weekly, self.horizons, self.config, "units", "2024-02-20"
        )
        gaps = panel.sort_values(DATE).groupby(list(ENTITY_KEYS))[DATE].diff().dropna()
        self.assertTrue(gaps.dt.days.eq(7).all())

    def test_weekly_aggregation_keeps_promo_rows_when_historical(self) -> None:
        """Исторический promo-scenario сохраняет промо-строки в недельной панели."""
        frame = _frame()
        config = _config()
        config["forecast"]["promo_scenario"] = "historical"
        weekly = aggregate_weekly_frame(frame, self.horizons, config, "units", "2024-02-20")
        panel = prepare_panel(weekly, self.horizons, config, "units", "2024-02-20")
        self.assertTrue(weekly[ENTITY_KEYS[2]].eq("Все").all())
        self.assertGreater(float(panel["is_promo"].sum()), 0.0)
        self.assertGreater(float(panel["y_promo"].sum()), 0.0)
        # promo rows were included, so total should match full non-empty frame sum
        # (3 promo rows * 1.0 each were previously dropped)
        weekly_none = aggregate_weekly_frame(frame, self.horizons, _config(), "units", "2024-02-20")
        self.assertGreater(float(weekly["Отгружено шт"].sum()), float(weekly_none["Отгружено шт"].sum()))


if __name__ == "__main__":
    unittest.main()
