import unittest

import pandas as pd

from ml.hierarchical import aggregate_weekly_frame


def _horizons():
    return {
        "columns": {
            "date": "Дата",
            "qty": "Отгружено, шт",
            "kg": "Отгружено, кг",
            "amount_no_vat": "Сумма без НДС",
            "promo_operation": "Вид операции (промо)",
            "promo_type": "Тип акции",
            "promo_article": "Артикул промо",
            "super_category": "Супер Категория",
            "category": "Категория",
            "group": "Группа",
            "brand": "Торговая марка",
            "channel": "Канал продаж",
            "store_format": "ФорматТТ",
            "region": "Область",
        },
        "promo_columns": {},
    }


def _config(level="client_sku"):
    return {
        "data": {"frequency": "W"},
        "target": {"column": "Отгружено шт", "metric_columns": {"units": "Отгружено шт"}},
        "metric_columns": {"units": "Отгружено шт"},
        "forecast": {"promo_scenario": "none", "hierarchical": {"aggregation_level": level}},
        "features": {},
    }


class HierarchicalAggregationTests(unittest.TestCase):
    def test_sku_week_control_sum_and_keys(self):
        frame = pd.DataFrame(
            {
                "Клиент": ["A", "B", "A", "B"],
                "Номенклатура": ["S1", "S1", "S1", "S2"],
                "Адрес доставки": ["X", "Y", "X", "Z"],
                "Дата": ["2024-01-02", "2024-01-03", "2024-01-08", "2024-01-08"],
                "Отгружено шт": [10, 5, 7, 3],
                "Отгружено, шт": [10, 5, 7, 3],
                "Отгружено, кг": [1, 2, 3, 4],
                "Сумма без НДС": [100, 200, 300, 400],
                "Вид операции (промо)": ["", "", "", ""],
                "Тип акции": ["", "", "", ""],
                "Артикул промо": ["", "", "", ""],
                "Супер Категория": ["SC", "SC", "SC", "SC"],
                "Категория": ["C", "C", "C", "C"],
                "Группа": ["G", "G", "G", "G"],
                "Торговая марка": ["B", "B", "B", "B"],
                "Канал продаж": ["CH", "CH", "CH", "CH"],
                "ФорматТТ": ["F", "F", "F", "F"],
                "Область": ["R", "R", "R", "R"],
            }
        )
        out = aggregate_weekly_frame(frame, _horizons(), _config("sku_week"), "units", "2024-01-31")
        self.assertAlmostEqual(float(out["Отгружено шт"].sum()), 25.0, places=9)
        self.assertEqual(sorted(out["Клиент"].unique().tolist()), ["Все"])
        self.assertEqual(sorted(out["Адрес доставки"].unique().tolist()), ["Все"])
        # S1 has two weeks (W-TUE 2024-01-02, 2024-01-09?) depending on week boundary
        self.assertEqual(out["Номенклатура"].nunique(), 2)

    def test_client_sku_default_unchanged_shape(self):
        frame = pd.DataFrame(
            {
                "Клиент": ["A", "B"],
                "Номенклатура": ["S1", "S1"],
                "Адрес доставки": ["X", "Y"],
                "Дата": ["2024-01-02", "2024-01-03"],
                "Отгружено шт": [10, 5],
                "Отгружено, шт": [10, 5],
                "Отгружено, кг": [1, 2],
                "Сумма без НДС": [100, 200],
                "Вид операции (промо)": ["", ""],
                "Тип акции": ["", ""],
                "Артикул промо": ["", ""],
                "Супер Категория": ["SC", "SC"],
                "Категория": ["C", "C"],
                "Группа": ["G", "G"],
                "Торговая марка": ["B", "B"],
                "Канал продаж": ["CH", "CH"],
                "ФорматТТ": ["F", "F"],
                "Область": ["R", "R"],
            }
        )
        out = aggregate_weekly_frame(frame, _horizons(), _config("client_sku"), "units", "2024-01-31")
        self.assertAlmostEqual(float(out["Отгружено шт"].sum()), 15.0, places=9)
        self.assertEqual(out["Клиент"].nunique(), 2)
        self.assertEqual(sorted(out["Адрес доставки"].unique().tolist()), ["Все"])


if __name__ == "__main__":
    unittest.main()
