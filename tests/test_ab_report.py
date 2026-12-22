from __future__ import annotations

"""Тесты генератора AB-отчёта: delta должна быть разностью WAPE на одной панели."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.generate_ab_hier_promo_vs_none import _add_horizon_week, _wape_bias, build_report


def _folds_json(tmp_path: Path) -> Path:
    path = tmp_path / "folds.json"
    path.write_text(
        '{"folds":[{"fold":1,"test_start":"2024-01-01","test_end":"2024-01-14","train_start":"2023-01-01","train_end":"2023-12-24","embargo_days":7}]}',
        encoding="utf-8",
    )
    return path


def _pred_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Клиент": ["A", "A", "A", "A"],
            "Номенклатура": ["S1", "S1", "S1", "S1"],
            "Адрес доставки": ["X", "X", "X", "X"],
            "Дата": pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-01", "2024-01-08"]),
            "fold": [1, 1, 1, 1],
            "is_promo": [0, 0, 0, 0],
            "y_true_nonpromo": [100.0, 100.0, 100.0, 100.0],
            "y_pred_nonpromo_raw": [80.0, 90.0, 120.0, 110.0],
        }
    )


class AbReportTests(unittest.TestCase):
    """Проверяет арифметику delta и агрегацию горизонтов."""

    def test_delta_equals_wape_difference_with_tolerance_1e_9(self) -> None:
        """Delta равна разности WAPE_new и WAPE_base."""
        base = _pred_frame()
        new = base.copy()
        new["y_pred_nonpromo_raw"] = [70.0, 80.0, 130.0, 120.0]
        mb = _wape_bias(base["y_true_nonpromo"], base["y_pred_nonpromo_raw"])
        mn = _wape_bias(new["y_true_nonpromo"], new["y_pred_nonpromo_raw"])
        delta = float(mn["wape_pct"]) - float(mb["wape_pct"])
        # base abs errors: 20,10,20,10 => 60/400=15%; new: 30,20,30,20 => 100/400=25%
        self.assertAlmostEqual(delta, 10.0, delta=1e-9)

    def test_all_1_6_is_pooled_not_mean_of_horizon_deltas(self) -> None:
        """ALL_1_6 считается pooled по строкам, а не средним по горизонтам."""
        tmp = Path(self._tmp_dir())
        folds = _folds_json(tmp)
        # H1: y=100, base err 10 => 10%; new err 20 => 20%; delta +10pp.
        # H2: y=1000, base err 100 => 10%; new err 0 => 0%; delta -10pp.
        # Mean delta = 0pp. Pooled: base 110/1100=10%, new 20/1100=1.818..%, delta=-8.1818pp.
        base = pd.DataFrame(
            {
                "Клиент": ["A", "A"],
                "Номенклатура": ["S1", "S1"],
                "Адрес доставки": ["X", "X"],
                "Дата": pd.to_datetime(["2024-01-01", "2024-01-08"]),
                "fold": [1, 1],
                "is_promo": [0, 0],
                "y_true_nonpromo": [100.0, 1000.0],
                "y_pred_nonpromo_raw": [90.0, 1100.0],
            }
        )
        new = base.copy()
        new["y_pred_nonpromo_raw"] = [80.0, 1000.0]
        root = tmp / "repo"
        (root / "data/models/base").mkdir(parents=True)
        (root / "data/models/new").mkdir(parents=True)
        base.to_parquet(root / "data/models/base/fold_predictions.parquet", index=False)
        new.to_parquet(root / "data/models/new/fold_predictions.parquet", index=False)
        folds_payload = folds.read_text(encoding="utf-8")
        (root / "data/models/base/folds.json").write_text(folds_payload, encoding="utf-8")
        (root / "data/models/new/folds.json").write_text(folds_payload, encoding="utf-8")

        report = build_report(
            root,
            "base",
            "new",
            "base_keys_all_rows",
            "y_true_nonpromo",
            "y_pred_nonpromo_raw",
            "y_pred_nonpromo_raw",
        )
        rows = {r["horizon_week"]: r for r in report["rows"]}
        self.assertAlmostEqual(rows["1"]["delta_wape_pp_new_minus_base"], 10.0, delta=1e-9)
        self.assertAlmostEqual(rows["2"]["delta_wape_pp_new_minus_base"], -10.0, delta=1e-9)
        mean_delta = (10.0 + (-10.0)) / 2.0
        pooled_delta = (20.0 / 1100.0 * 100.0) - (110.0 / 1100.0 * 100.0)
        self.assertAlmostEqual(rows["ALL_1_6"]["delta_wape_pp_new_minus_base"], pooled_delta, delta=1e-9)
        self.assertNotAlmostEqual(rows["ALL_1_6"]["delta_wape_pp_new_minus_base"], mean_delta, delta=1e-6)

    def _tmp_dir(self) -> str:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        return self._tmp.name


if __name__ == "__main__":
    unittest.main()
