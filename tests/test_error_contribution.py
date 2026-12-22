from __future__ import annotations

"""Тесты обязательного разреза вклада в WAPE."""

import math
import unittest

import pandas as pd

from ml.evaluate import _error_contribution_report


class ErrorContributionTests(unittest.TestCase):
    """Проверяет разложение WAPE по бакетам."""

    def test_contributions_sum_to_total_and_rank_by_pp(self) -> None:
        """Сумма вкладов равна WAPE_total; приоритет по п.п., не по WAPE бакета."""
        frame = pd.DataFrame(
            {
                "y_true": [100.0, 0.0, 10.0, 0.0],
                "y_pred": [80.0, 5.0, 20.0, 0.0],
                "fold": [1, 1, 2, 2],
                "Дата": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-08", "2024-01-08"]),
                "Категория": ["A", "A", "B", "B"],
                "is_promo": [0, 0, 0, 0],
                "promo_type": ["none", "none", "none", "none"],
                "promo_subgroup": ["none", "none", "none", "none"],
                "promo_status": ["none", "none", "none", "none"],
                "zero_share_bucket": ["<=30%", ">60%", "30-60%", ">60%"],
            }
        )
        report = _error_contribution_report(
            frame,
            actual_col="y_true",
            pred_col="y_pred",
            requested_segments=["Категория", "zero_share"],
            acceptance_wape=0.35,
            run_id="test",
        )
        total = report["WAPE_total"]
        self.assertTrue(math.isfinite(total))
        # total abs err = |20|+|5|+|10|+|0| = 35, total abs actual=110
        self.assertAlmostEqual(total, 35.0 / 110.0, places=12)
        for dim in report["dimensions"]:
            self.assertLess(abs(dim["residual"]), 1e-9, dim["dimension"])
            self.assertAlmostEqual(dim["contribution_sum"], total, places=12)

        cat = next(dim for dim in report["dimensions"] if dim["dimension"] == "segment:Категория")
        by_bucket = {row["bucket"]: row for row in cat["rows"]}
        # A: actual 100, err 25, bucket WAPE 0.25, contribution 25/110
        self.assertAlmostEqual(by_bucket["A"]["WAPE_bucket"], 0.25, places=12)
        self.assertAlmostEqual(by_bucket["A"]["contribution_to_total_wape"], 25.0 / 110.0, places=12)
        # B: actual 10, err 10, bucket WAPE 1.0, contribution 10/110
        self.assertAlmostEqual(by_bucket["B"]["WAPE_bucket"], 1.0, places=12)
        self.assertAlmostEqual(by_bucket["B"]["contribution_to_total_wape"], 10.0 / 110.0, places=12)
        # Priority by contribution pp => A first despite lower WAPE bucket.
        self.assertEqual(cat["rows"][0]["bucket"], "A")
        self.assertEqual(cat["rows"][0]["priority_by_pp"], 1)

        # Reachability: needed WAPE for bucket A given acceptance 0.35.
        # needed = (acceptance - total + contribution_A) / weight_A
        weight_a = 100.0 / 110.0
        contribution_a = 25.0 / 110.0
        expected_needed = (0.35 - total + contribution_a) / weight_a
        self.assertAlmostEqual(by_bucket["A"]["WAPE_needed_for_acceptance"], expected_needed, places=12)

        # Global ranking excludes single-bucket promo windows.
        dims = {r["dimension"] for r in report["priority_ranking"]}
        self.assertNotIn("promo_window", dims)
        self.assertTrue(report["priority_ranking"])


if __name__ == "__main__":
    unittest.main()
