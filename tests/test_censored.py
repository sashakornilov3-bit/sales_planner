from __future__ import annotations

"""Тесты маркировки недогрузов и диагностики потерь продаж."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.censored import (
    attach_censoring_flags,
    build_censored_report,
    build_lost_sales_frame,
    mark_censored_rows,
    run_censored_pipeline,
)
from storage import load_config


class CensoredTests(unittest.TestCase):
    def _frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Клиент": ["C1", "C1", "C2"],
                "Номенклатура": ["SKU", "SKU", "SKU"],
                "Адрес доставки": ["A1", "A1", "A2"],
                "Дата": ["2024-01-01", "2024-01-02", "2024-01-01"],
                "Отгружено шт": [10.0, 8.0, 12.0],
                "Недогруз, шт": [0.0, 3.0, 2.0],
            }
        )

    def test_mark_censored_rows_keeps_shipment_target(self) -> None:
        horizons = load_config()
        frame = self._frame()
        marked = mark_censored_rows(frame, "Недогруз шт", horizons=horizons)
        self.assertEqual(marked["Отгружено шт"].tolist(), frame["Отгружено шт"].tolist())
        self.assertEqual(marked["is_censored"].tolist(), [False, True, True])
        self.assertEqual(marked["shortfall_qty"].tolist(), [0.0, 3.0, 2.0])

    def test_build_lost_sales_frame_order_proxy(self) -> None:
        horizons = load_config()
        lost = build_lost_sales_frame(
            self._frame(),
            qty_column="Отгружено шт",
            shortfall_column="Недогруз шт",
            date_column="Дата",
            horizons=horizons,
        )
        self.assertEqual(lost["order_qty_proxy"].tolist(), [10.0, 11.0, 14.0])
        self.assertEqual(lost["lost_sales_qty"].tolist(), [0.0, 3.0, 2.0])
        self.assertEqual(lost["Отгружено шт"].tolist(), [10.0, 8.0, 12.0])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(lost["Дата"]))

    def test_build_lost_sales_frame_rejects_missing_shortfall(self) -> None:
        frame = self._frame().drop(columns=["Недогруз, шт"])
        with self.assertRaisesRegex(ValueError, "Недогруз шт"):
            build_lost_sales_frame(
                frame,
                qty_column="Отгружено шт",
                shortfall_column="Недогруз шт",
                date_column="Дата",
            )

    def test_build_censored_report_diagnostics(self) -> None:
        lost = build_lost_sales_frame(
            self._frame(),
            qty_column="Отгружено шт",
            shortfall_column="Недогруз шт",
            date_column="Дата",
            horizons=load_config(),
        )
        predictions = pd.DataFrame(
            {
                "y_true": [10.0, 8.0, 12.0],
                "y_pred": [10.0, 6.0, 0.0],
                "is_censored": [False, True, True],
            }
        )
        report = build_censored_report(lost, prediction_frame=predictions)
        self.assertEqual(report["target_policy"], "shipment_target_unchanged")
        self.assertAlmostEqual(report["censored_share_rows"], 2 / 3)
        diagnostics = report["diagnostics"]
        self.assertEqual(diagnostics["status"], "ok")
        self.assertEqual(diagnostics["uncensored_subset"]["rows"], 1)
        self.assertAlmostEqual(diagnostics["uncensored_subset"]["wape"], 0.0)
        self.assertGreater(diagnostics["censored_subset"]["wape"], 0.0)
        self.assertGreater(diagnostics["censored_abs_error_share"], 0.0)

    def test_attach_censoring_flags_requires_join_columns(self) -> None:
        predictions = pd.DataFrame({"Клиент": ["C1"], "Дата": ["2024-01-01"]})
        lost = pd.DataFrame({"is_censored": [True]})
        with self.assertRaisesRegex(ValueError, "Номенклатура"):
            attach_censoring_flags(predictions, lost, ["Клиент", "Номенклатура"], "Дата")

    def test_run_censored_pipeline_writes_artifacts(self) -> None:
        frame = self._frame()
        with (
            patch("src.censored.read_parquet", return_value=frame),
            patch(
                "src.censored.write_parquet_atomic",
                return_value=Path("data/lost_sales.parquet"),
            ) as write_frame,
            patch(
                "src.censored.write_json_atomic",
                return_value=Path("data/censored_report.json"),
            ) as write_report,
        ):
            report = run_censored_pipeline()
        self.assertEqual(report["rows_censored"], 2)
        self.assertEqual(report["artifacts"]["lost_sales"], "data/lost_sales.parquet")
        written = write_frame.call_args.args[1]
        self.assertEqual(written["order_qty_proxy"].tolist(), [10.0, 11.0, 14.0])
        payload = write_report.call_args.args[1]
        self.assertEqual(payload["target_policy"], "shipment_target_unchanged")
        self.assertEqual(json.loads(json.dumps(payload))["rows_total"], 3)


if __name__ == "__main__":
    unittest.main()
