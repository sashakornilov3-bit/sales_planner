from __future__ import annotations

"""Тесты месячного backtest KPI портфеля."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ml.evaluate import evaluate_monthly_backtest
from ml.monthly import monthly_backtest_from_frame
from ml.splits import rolling_origin_monthly_folds
from workflow import run_ml_monthly_backtest


def _monthly_frame() -> pd.DataFrame:
    """Создаёт длинный дневной ряд для месячных фолдов."""
    dates = pd.date_range("2022-01-01", "2024-06-30", freq="D")
    return pd.DataFrame(
        {
            "Клиент": ["A"] * len(dates),
            "Номенклатура": ["N1"] * len(dates),
            "Адрес доставки": ["P1"] * len(dates),
            "Дата": dates,
            "y": range(len(dates)),
        }
    )


class MonthlyBacktestTests(unittest.TestCase):
    """Проверяет месячные фолды и агрегированную оценку."""

    def test_rolling_origin_monthly_folds_builds_calendar_months(self) -> None:
        """Месячные фолды используют календарные границы и embargo."""
        config = {
            "validation": {
                "scheme": "rolling_origin_monthly",
                "min_train_months": 18,
                "test_window_months": 1,
                "step_months": 1,
                "n_folds": 6,
                "embargo_days": 7,
                "group_key": ["Клиент", "Номенклатура", "Адрес доставки"],
            }
        }

        folds = rolling_origin_monthly_folds(_monthly_frame(), config)

        self.assertEqual(len(folds), 6)
        self.assertEqual(folds[-1]["test_month"], "2024-06")
        self.assertEqual(folds[0]["test_month"], "2024-01")
        for fold in folds:
            train_end = pd.Timestamp(fold["train_end"])
            test_start = pd.Timestamp(fold["test_start"])
            test_end = pd.Timestamp(fold["test_end"])
            self.assertGreaterEqual((test_start - train_end).days, 8)
            self.assertEqual(test_start.day, 1)
            self.assertEqual(test_end.day, test_end.days_in_month)

    def test_rolling_origin_monthly_folds_rejects_short_history(self) -> None:
        """Короткая история даёт понятную ошибку, а не тихий результат."""
        dates = pd.date_range("2024-01-01", "2024-03-31", freq="D")
        frame = _monthly_frame().iloc[: len(dates)].copy()
        frame["Дата"] = dates
        config = {
            "validation": {
                "scheme": "rolling_origin_monthly",
                "min_train_months": 18,
                "test_window_months": 1,
                "step_months": 1,
                "n_folds": 6,
                "embargo_days": 7,
                "group_key": ["Клиент", "Номенклатура", "Адрес доставки"],
            }
        }

        with self.assertRaises(ValueError) as ctx:
            rolling_origin_monthly_folds(frame, config)

        self.assertIn("НЕДОСТАТОЧНО ДАННЫХ", str(ctx.exception))

    def test_evaluate_monthly_backtest_returns_mean_and_pooled(self) -> None:
        """Monthly backtest считает mean-of-fold и pooled для портфеля."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models" / "run1"
            evaluations = root / "evaluations"
            models.mkdir(parents=True)
            evaluations.mkdir()
            predictions = pd.DataFrame(
                {
                    "Дата": pd.to_datetime(
                        ["2024-01-10", "2024-01-17", "2024-02-07", "2024-02-14"]
                    ),
                    "fold": [1, 1, 2, 2],
                    "y_true": [100.0, 100.0, 100.0, 100.0],
                    "y_pred": [90.0, 110.0, 95.0, 105.0],
                    "Категория": ["A", "A", "A", "A"],
                }
            )
            predictions.to_parquet(models / "fold_predictions.parquet", index=False)
            (models / "metadata.json").write_text(
                '{"metric": "units", "promo_scenario": "none"}',
                encoding="utf-8",
            )
            config = {
                "paths": {
                    "models": str(root / "models"),
                    "evaluations": str(evaluations),
                    "latest_model": str(root / "latest.json"),
                },
                "validation": {"scheme": "rolling_origin_monthly"},
                "acceptance": {
                    "portfolio_month_wape_mean_max": 0.05,
                    "portfolio_month_wape_pooled_max": 0.05,
                    "category_month_wape_report_only": True,
                },
            }
            (root / "latest.json").write_text('{"run_id": "run1"}', encoding="utf-8")

            def _read_json(path: str) -> dict[str, object]:
                return json.loads(Path(path).read_text(encoding="utf-8"))

            def _write_json(path: str, payload: dict[str, object]) -> None:
                Path(path).write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            with (
                patch("ml.evaluate.load_yaml_config", return_value=config),
                patch("ml.evaluate.read_json", side_effect=_read_json),
                patch("ml.evaluate.read_parquet", side_effect=pd.read_parquet),
                patch("ml.evaluate.write_json_atomic", side_effect=_write_json),
            ):
                report = evaluate_monthly_backtest("run1", "ignored.yaml")

            portfolio = report["portfolio_month"]
            self.assertAlmostEqual(portfolio["wape_mean"], 0.0, places=6)
            self.assertAlmostEqual(portfolio["wape_pooled"], 0.0, places=6)
            self.assertEqual(portfolio["status"], "pass")
            self.assertTrue((evaluations / "run1_monthly.json").exists())

    def test_run_ml_monthly_backtest_returns_result_contract(self) -> None:
        """Workflow возвращает Result с PASS/FAIL и путём отчёта."""
        from unittest.mock import patch

        payload = {
            "run_id": "abc",
            "output": "data/evaluations/abc_monthly.json",
            "portfolio_month": {
                "wape_mean": 0.04,
                "wape_pooled": 0.03,
                "bias_mean": -0.01,
                "acceptance_max": 0.05,
                "status": "pass",
            },
            "category_month": {
                "wape_mean": 0.1,
                "wape_pooled": 0.09,
                "bias_mean": 0.0,
            },
            "warnings": [],
        }
        with patch("ml.monthly.run_monthly_backtest", return_value=payload):
            result = run_ml_monthly_backtest("configs/model_monthly.yaml", "abc", 0.05)

        self.assertEqual(result["title"], "Monthly backtest")
        self.assertEqual(result["run_id"], "abc")
        self.assertEqual(result["rows"][0]["Статус"], "PASS")
        self.assertTrue(any("портфель × месяц" in note for note in result["notes"]))

    def test_monthly_aggregate_backtest_meets_five_percent(self) -> None:
        """Агрегированный ETS проходит гейт 5% на стабильном ряду."""
        months = pd.period_range("2022-01", "2024-11", freq="M")
        rows = []
        for index, month in enumerate(months):
            value = 1000.0 * (1.0 + 0.05 * math.sin(index / 12.0 * math.pi * 2))
            rows.append({"Дата": month.to_timestamp(how="end"), "Отгружено шт": value})
        config = {
            "data": {"metric": "units"},
            "metric_columns": {"units": "Отгружено шт"},
            "validation": {
                "min_train_months": 18,
                "test_window_months": 1,
                "step_months": 1,
                "n_folds": 6,
            },
            "monthly": {
                "method": "ets",
                "trend": "none",
                "seasonal": "mul",
                "seasonal_periods": 12,
            },
            "acceptance": {
                "portfolio_month_wape_mean_max": 0.05,
                "portfolio_month_wape_pooled_max": 0.05,
            },
        }
        report = monthly_backtest_from_frame(pd.DataFrame(rows), config)

        portfolio = report["portfolio_month"]
        self.assertEqual(len(portfolio["folds"]), 6)
        self.assertLess(portfolio["wape_mean"], 0.05)
        self.assertLess(portfolio["wape_pooled"], 0.05)
        self.assertEqual(portfolio["status"], "pass")

    def test_monthly_aggregate_backtest_rejects_partial_last_month(self) -> None:
        """Неполный последний месяц не попадает в KPI-фолды."""
        months = pd.period_range("2022-01", "2024-12", freq="M")
        rows = []
        for index, month in enumerate(months):
            day = 30 if month.month == 12 else month.days_in_month
            rows.append(
                {
                    "Дата": pd.Timestamp(month.year, month.month, day),
                    "Отгружено шт": 1000.0 + index,
                }
            )
        config = {
            "data": {"metric": "units"},
            "metric_columns": {"units": "Отгружено шт"},
            "validation": {
                "min_train_months": 18,
                "test_window_months": 1,
                "step_months": 1,
                "n_folds": 6,
            },
            "monthly": {"seasonal_periods": 12},
            "acceptance": {},
        }
        report = monthly_backtest_from_frame(pd.DataFrame(rows), config)

        self.assertEqual(report["months"][-1], "2024-11")
        self.assertEqual(report["portfolio_month"]["folds"][-1]["months"], ["2024-11"])


if __name__ == "__main__":
    unittest.main()
