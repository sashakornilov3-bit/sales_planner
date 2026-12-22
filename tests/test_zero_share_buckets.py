from __future__ import annotations

"""Регрессионный тест схемы бакетов zero_share."""

import unittest

import pandas as pd


def bucket_zero_share_canonical(value: object) -> str:
    """Каноническая 4-бакетная схема (mass = share of Σ|y|).

    Схема зафиксирована по error_contribution_523fd779c764.md.
    """
    if pd.isna(value):
        return "не указано"
    share = float(value)
    if share == 0.0:
        return "0% (no zeros)"
    if share <= 0.3:
        return "(0-30%]"
    if share <= 0.6:
        return "(30-60%]"
    return "(60-100%]"


class ZeroShareBucketTests(unittest.TestCase):
    """Проверяет каноническую схему бакетов и сумму вкладов."""

    def test_canonical_bucket_boundaries(self) -> None:
        """Границы 4-бакетной схемы фиксированы."""
        cases = {
            0.0: "0% (no zeros)",
            0.1: "(0-30%]",
            0.3: "(0-30%]",
            0.3000001: "(30-60%]",
            0.6: "(30-60%]",
            0.6000001: "(60-100%]",
            1.0: "(60-100%]",
            None: "не указано",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(bucket_zero_share_canonical(value), expected)

    def test_contributions_sum_to_pooled_wape(self) -> None:
        """Сумма contribution_pp по бакетам равна pooled WAPE при массе Σ|y|."""
        frame = pd.DataFrame(
            {
                "bucket": ["0% (no zeros)", "(0-30%]", "(30-60%]", "(60-100%]"],
                "sum_y": [100.0, 50.0, 30.0, 20.0],
                "sum_abs_error": [10.0, 20.0, 15.0, 18.0],
            }
        )
        total_y = frame["sum_y"].sum()
        total_err = frame["sum_abs_error"].sum()
        pooled_wape = total_err / total_y * 100.0
        frame["contribution_pp"] = frame["sum_abs_error"] / total_y * 100.0
        frame["share_actual_pct"] = frame["sum_y"] / total_y * 100.0
        self.assertAlmostEqual(frame["contribution_pp"].sum(), pooled_wape, places=12)
        self.assertAlmostEqual(frame["share_actual_pct"].sum(), 100.0, places=12)


if __name__ == "__main__":
    unittest.main()
