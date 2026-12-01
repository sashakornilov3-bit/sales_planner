from __future__ import annotations

"""Тесты автоопределения кодировки, разделителя и листа входного факта."""

import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline import build_baseline
from storage import load_config, missing_columns, read_fact

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture_rows() -> list[list[str]]:
    """Возвращает строки синтетического факта без BOM."""
    with (FIXTURES / "sales_fact.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        return list(csv.reader(handle))


def write_delimited(
    path: Path,
    rows: list[list[str]],
    delimiter: str,
    encoding: str,
) -> None:
    """Записывает таблицу с заданными разделителем и кодировкой."""
    with path.open("w", encoding=encoding, newline="") as handle:
        csv.writer(handle, delimiter=delimiter).writerows(rows)


def write_workbook(path: Path, rows: list[list[str]]) -> None:
    """Создаёт XLSX с первым служебным и вторым рабочим листом."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame({"Служебно": ["нет"]}).to_excel(
            writer, sheet_name="Инструкция", index=False
        )
        pd.DataFrame(rows[1:], columns=rows[0]).to_excel(
            writer, sheet_name="Данные", index=False
        )


class InputFormatTests(unittest.TestCase):
    """Проверяет устойчивость чтения CSV/XLSX без ручного пересохранения."""

    def setUp(self) -> None:
        """Загружает конфигурацию и эталонную таблицу."""
        self.config = load_config()
        self.rows = fixture_rows()

    def test_read_fact_semicolon_csv(self) -> None:
        """CSV с точкой с запятой читается как 25 колонок."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            write_delimited(path, self.rows, ";", "utf-8")
            frame = read_fact(str(path), self.config)
        self.assertEqual(len(frame.columns), 25)

    def test_read_fact_tab_and_pipe_csv(self) -> None:
        """CSV с табуляцией и вертикальной чертой читается без настройки."""
        for delimiter in ("\t", "|"):
            with self.subTest(delimiter=delimiter):
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "sales.csv"
                    write_delimited(path, self.rows, delimiter, "utf-8")
                    frame = read_fact(str(path), self.config)
                self.assertEqual(len(frame.columns), 25)

    def test_read_fact_cp1251_csv(self) -> None:
        """CSV в Windows-1251 с точкой с запятой читается без ошибки."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            write_delimited(path, self.rows, ";", "cp1251")
            frame = read_fact(str(path), self.config)
        self.assertEqual(len(frame.columns), 25)

    def test_read_fact_utf8_bom_crlf_csv(self) -> None:
        """BOM и CRLF не мешают автоопределению разделителя."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            buffer = io.StringIO()
            csv.writer(buffer, delimiter=";", lineterminator="\r\n").writerows(
                self.rows
            )
            path.write_bytes(b"\xef\xbb\xbf" + buffer.getvalue().encode("utf-8"))
            frame = read_fact(str(path), self.config)
        self.assertEqual(len(frame.columns), 25)

    def test_read_fact_normalizes_header_whitespace(self) -> None:
        """NBSP, zero-width и лишние пробелы в заголовках устраняются."""
        rows = [list(row) for row in self.rows]
        rows[0][0] = "\ufeff \u00a0Клиент  "
        rows[0][2] = "Адрес\u200b"
        rows[0][4] = "Супер  Категория"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            write_delimited(path, rows, ",", "utf-8")
            frame = read_fact(str(path), self.config)
        self.assertEqual(list(frame.columns), list(self.config["columns"].values()))

    def test_read_fact_comma_regression(self) -> None:
        """Обычный CSV сохраняет прежнюю базовую линию."""
        frame = read_fact(str(FIXTURES / "sales_fact.csv"), self.config)
        result = build_baseline(frame, self.config, exclude_promo=True)
        total = round(sum(row["value"] for row in result["rows"]), 2)
        self.assertEqual(total, 69.0)

    def test_read_fact_export_headers_without_return_share(self) -> None:
        """Выгрузка 1С принимается без необязательной 'Доля возврата'."""
        frame = read_fact(str(FIXTURES / "sales_fact_export.csv"), self.config)
        self.assertEqual(len(frame.columns), 28)
        self.assertNotIn("Доля возврата", frame.columns)
        self.assertIn("Доля согласованного возврата, руб. с НДС", frame.columns)
        self.assertEqual(missing_columns(frame, self.config), [])

    def test_read_fact_preserves_both_return_columns(self) -> None:
        """Отдельная колонка согласованного возврата не подменяет каноническую."""
        rows = [list(row) for row in self.rows]
        extra = "Доля согласованного возврата, руб. с НДС"
        rows[0].append(extra)
        for row in rows[1:]:
            row.append("0,00%")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            write_delimited(path, rows, ",", "utf-8")
            frame = read_fact(str(path), self.config)
        self.assertIn("Доля возврата", frame.columns)
        self.assertIn(extra, frame.columns)

    def test_read_fact_export_still_requires_calculation_columns(self) -> None:
        """После послабления для 'Доля возврата' расчётные колонки обязательны."""
        frame = read_fact(str(FIXTURES / "sales_fact_export.csv"), self.config)
        reduced = frame.drop(columns=[self.config["columns"]["sku"]])
        self.assertIn("Номенклатура", missing_columns(reduced, self.config))

    def test_read_fact_xlsx_selects_sheet(self) -> None:
        """XLSX читается по имени, 1-based номеру и индексу листа."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.xlsx"
            write_workbook(path, self.rows)
            by_name = read_fact(str(path), self.config, sheet="Данные")
            by_number = read_fact(str(path), self.config, sheet="2")
            by_index = read_fact(str(path), self.config, sheet=2)
        self.assertEqual(len(by_name.columns), 25)
        self.assertEqual(len(by_number.columns), 25)
        self.assertEqual(len(by_index.columns), 25)

    def test_read_fact_xlsx_missing_sheet_lists_available(self) -> None:
        """Отсутствующий лист даёт ошибку со списком доступных."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.xlsx"
            write_workbook(path, self.rows)
            with self.assertRaisesRegex(ValueError, "Данные"):
                read_fact(str(path), self.config, sheet="Нет такого")

    def test_read_fact_sheet_rejected_for_csv(self) -> None:
        """Параметр sheet не применяется к CSV."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            write_delimited(path, self.rows, ",", "utf-8")
            with self.assertRaisesRegex(ValueError, "только к XLSX"):
                read_fact(str(path), self.config, sheet="Данные")

    def test_read_fact_missing_column_still_raises(self) -> None:
        """Отсутствующая обязательная колонка по-прежнему отклоняется."""
        rows = [list(row) for row in self.rows]
        index = rows[0].index("Номенклатура")
        rows[0] = rows[0][:index] + rows[0][index + 1:]
        rows[1:] = [row[:index] + row[index + 1:] for row in rows[1:]]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            write_delimited(path, rows, ",", "utf-8")
            with self.assertRaisesRegex(ValueError, "Номенклатура"):
                read_fact(str(path), self.config)

    def test_read_fact_empty_file_remains_error(self) -> None:
        """Пустой файл не становится успешным пустым результатом."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.csv"
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "пуст"):
                read_fact(str(path), self.config)

    def test_read_fact_single_column_adds_delimiter_hint(self) -> None:
        """Одна колонка в результате даёт подсказку о разделителе."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.csv"
            path.write_text("Клиент\nКлиент1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "не разделён"):
                read_fact(str(path), self.config)


if __name__ == "__main__":
    unittest.main()
