from __future__ import annotations

"""Тесты общего callback-контракта прогресса ML."""

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.progress import report_progress


class MlProgressTests(unittest.TestCase):
    """Проверяет нормализацию и передачу процента выполнения."""

    def test_report_progress_clamps_and_formats(self) -> None:
        """Процент ограничивается диапазоном 0–100 и округляется."""
        events: list[tuple[int, str]] = []
        report_progress(lambda value, text: events.append((value, text)), -5, "старт")
        report_progress(lambda value, text: events.append((value, text)), 42.6, 7)
        report_progress(lambda value, text: events.append((value, text)), 150, "финиш")
        self.assertEqual(events, [(0, "старт"), (43, "7"), (100, "финиш")])

    def test_report_progress_without_callback_is_noop(self) -> None:
        """Отсутствие callback не мешает ML-расчёту."""
        report_progress(None, 50, "середина")


if __name__ == "__main__":
    unittest.main()
