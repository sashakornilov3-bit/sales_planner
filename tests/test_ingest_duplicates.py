from __future__ import annotations

"""Тесты очистки факта: дубли должны складываться, а не конкатенироваться."""

import unittest

import pandas as pd

from src.ingest import _mark_rows
from storage import load_config, load_yaml_config


class IngestDuplicateTests(unittest.TestCase):
    """Проверяет агрегацию строк с одинаковым grain."""

    def test_duplicate_metrics_are_summed_as_numbers(self) -> None:
        """Строки-дубли складываются по числовым метрикам."""
        model = load_yaml_config("configs/model.yaml")
        horizons = load_config()
        columns = horizons["columns"]
        frame = pd.DataFrame(
            [
                {
                    columns["client"]: "Клиент1",
                    columns["sku"]: "SKU1",
                    columns["delivery_address"]: "Адрес1",
                    columns["date"]: "2024-01-02",
                    columns["qty"]: "2226",
                    columns["kg"]: "333.9",
                    columns["amount_no_vat"]: "129775.8",
                    columns["promo_operation"]: "",
                },
                {
                    columns["client"]: "Клиент1",
                    columns["sku"]: "SKU1",
                    columns["delivery_address"]: "Адрес1",
                    columns["date"]: "2024-01-02",
                    columns["qty"]: "1104",
                    columns["kg"]: "165.6",
                    columns["amount_no_vat"]: "64363.2",
                    columns["promo_operation"]: "",
                },
            ]
        )
        clean, excluded, counts = _mark_rows(
            frame, model, horizons, pd.Timestamp("2024-12-30")
        )

        self.assertEqual(len(clean), 1)
        self.assertAlmostEqual(float(clean.iloc[0][columns["qty"]]), 3330.0)
        self.assertAlmostEqual(float(clean.iloc[0][columns["kg"]]), 499.5)
        self.assertAlmostEqual(float(clean.iloc[0][columns["amount_no_vat"]]), 194139.0)
        self.assertEqual(counts.get("rows_before_aggregate"), 2)
        self.assertEqual(counts.get("rows_after_aggregate"), 1)
        self.assertEqual(len(excluded), 0)


if __name__ == "__main__":
    unittest.main()
