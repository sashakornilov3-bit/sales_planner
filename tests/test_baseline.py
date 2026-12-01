from __future__ import annotations

"""Тесты очистки факта и расчёта базовой линии."""

import sys
import unittest
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline import build_baseline
from storage import (
    datetime_series,
    load_config,
    missing_columns,
    numeric_series,
    read_fact,
    read_json,
    resolve_metric,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class BaselineTests(unittest.TestCase):
    """Проверяет поведение базовой линии при промо и в разных метриках."""

    def setUp(self) -> None:
        """Загружает конфигурацию и синтетический факт."""
        self.config = load_config()
        self.frame = read_fact(str(FIXTURES / "sales_fact.csv"), self.config)

    def test_build_baseline_exclude_promo_removes_promo_rows(self) -> None:
        """Промо-строки исключаются до агрегации."""
        result = build_baseline(self.frame, self.config, exclude_promo=True)
        self.assertEqual(round(sum(row["value"] for row in result["rows"]), 2), 69.0)
        promo_keys = [
            row for row in result["rows"]
            if row["Клиент"] == "Клиент2"
            and row["Номенклатура"] == "SKU-1"
            and row["Дата"] == "2026-01-01"
        ]
        self.assertEqual(promo_keys, [])

    def test_build_baseline_include_promo_keeps_rows(self) -> None:
        """Без флага исключения промо-строка остаётся в базовой линии."""
        result = build_baseline(self.frame, self.config, exclude_promo=False)
        self.assertEqual(round(sum(row["value"] for row in result["rows"]), 2), 89.0)

    def test_build_baseline_metric_amount(self) -> None:
        """Метрика amount использует 'Сумма без НДС'."""
        self.assertEqual(resolve_metric("amount", self.config), "Сумма без НДС")
        result = build_baseline(self.frame, self.config, metric="amount", exclude_promo=True)
        self.assertEqual(round(sum(row["value"] for row in result["rows"]), 2), 6900.0)

    def test_numeric_series_parses_export_formats(self) -> None:
        """Пробелы, NBSP, запятая и процент разбираются как числа."""
        values = numeric_series(
            pd.Series(["9\xa0999", "85 573,26", "0,00%", "-", ""])
        )
        self.assertEqual(values.tolist(), [9999.0, 85573.26, 0.0, 0.0, 0.0])

    def test_datetime_series_prefers_day_first(self) -> None:
        """Дата 02.01.2024 читается как 2 января, а не 1 февраля."""
        dates = datetime_series(pd.Series(["02.01.2024", "2024-01-03"]))
        self.assertEqual(dates.iloc[0].strftime("%Y-%m-%d"), "2024-01-02")
        self.assertEqual(dates.iloc[1].strftime("%Y-%m-%d"), "2024-01-03")

    def test_build_baseline_parses_export_fixture(self) -> None:
        """Выгрузка с DMY-датами и русскими числами попадает в базовую линию."""
        frame = read_fact(str(FIXTURES / "sales_fact_export.csv"), self.config)
        result = build_baseline(frame, self.config, metric="units")
        dates = {row["Дата"] for row in result["rows"]}
        self.assertIn("2024-01-02", dates)
        self.assertNotIn("2024-02-01", dates)
        self.assertEqual(round(sum(row["value"] for row in result["rows"]), 2), 45499.0)

    def test_build_baseline_export_amount(self) -> None:
        """Русский формат сумм используется метрикой amount."""
        frame = read_fact(str(FIXTURES / "sales_fact_export.csv"), self.config)
        result = build_baseline(frame, self.config, metric="amount")
        self.assertEqual(
            round(sum(row["value"] for row in result["rows"]), 2), 440573.26
        )

    def test_build_baseline_dash_remains_promo(self) -> None:
        """Строка с '-' в промо исключается как промо-строка."""
        frame = read_fact(str(FIXTURES / "sales_fact_export.csv"), self.config)
        result = build_baseline(frame, self.config, exclude_promo=True)
        keys = {
            (row["Клиент"], row["Номенклатура"], row["Дата"])
            for row in result["rows"]
        }
        self.assertNotIn(("Клиент2", "SKU-1", "2024-01-02"), keys)
        self.assertEqual(round(sum(row["value"] for row in result["rows"]), 2), 13499.0)
        self.assertTrue(any("Исключено промо-строк: 2" in item for item in result["warnings"]))

    def test_build_baseline_missing_column_raises(self) -> None:
        """Отсутствие обязательной колонки приводит к ошибке данных."""
        reduced = self.frame.drop(columns=[self.config["columns"]["sku"]])
        self.assertIn("Номенклатура", missing_columns(reduced, self.config))
        with self.assertRaises((KeyError, ValueError)):
            build_baseline(reduced, self.config)

    def test_read_fact_empty_file_raises(self) -> None:
        """Пустой входной файл не превращается в пустой успешный результат."""
        with self.assertRaises(ValueError):
            read_fact(str(FIXTURES / "empty.csv"), self.config)

    def test_read_json_corrupted_file_raises(self) -> None:
        """Повреждённый JSON выявляется при чтении."""
        with self.assertRaises(ValueError):
            read_json("tests/fixtures/corrupted.json")


if __name__ == "__main__":
    unittest.main()
