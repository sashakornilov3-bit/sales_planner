from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import storage
from src.sufficiency import apply_sufficiency_to_model_config, build_history_coverage, build_sufficiency_verdict, run_sufficiency


class SufficiencyTests(unittest.TestCase):
    def _frame(self, start: str, days: int) -> pd.DataFrame:
        dates = pd.date_range(start, periods=days, freq="D")
        return pd.DataFrame({
            "Дата": dates,
            "Клиент": ["C"] * len(dates),
            "Номенклатура": ["SKU"] * len(dates),
            "Адрес доставки": ["A"] * len(dates),
            "Отгружено шт": [1.0] * len(dates),
        })

    def test_history_coverage_detects_gaps_and_week_coverage(self) -> None:
        config = storage.load_config("configs/horizons.yaml")
        frame = self._frame("2022-01-03", 40)
        frame = frame[(frame["Дата"] < pd.Timestamp("2022-01-10")) | (frame["Дата"] > pd.Timestamp("2022-01-25"))].copy()
        coverage = build_history_coverage(frame, config)
        self.assertGreaterEqual(coverage["weeks_total"], 2)
        self.assertTrue(any(gap["gap_days"] > 7 for gap in coverage["gaps"]))
        self.assertIn("week_coverage", coverage)

    def test_selects_full_weekly_only_and_ets_only_modes(self) -> None:
        coverage_730 = {"calendar_days": 730, "continuity_2022_2024": True, "covers_2022_2024": True}
        coverage_500 = {"calendar_days": 500, "continuity_2022_2024": False, "covers_2022_2024": False}
        coverage_100 = {"calendar_days": 100, "continuity_2022_2024": False, "covers_2022_2024": False}
        self.assertEqual(build_sufficiency_verdict(coverage_730)["selected_mode"], "full")
        verdict = build_sufficiency_verdict(coverage_500)
        self.assertEqual(verdict["selected_mode"], "weekly_only")
        self.assertFalse(verdict["regime"]["allow_yearly_lag"])
        self.assertTrue(verdict["regime"]["allow_ets_yearly_seasonality"] is False)
        verdict2 = build_sufficiency_verdict(coverage_100)
        self.assertEqual(verdict2["selected_mode"], "ets_only")
        self.assertFalse(verdict2["regime"]["ml_allowed"])

    def test_apply_sufficiency_to_model_config_adds_or_removes_lag_364(self) -> None:
        config = {"features": {"lags": [7, 14, 28]}, "model": {}}
        full = apply_sufficiency_to_model_config(config, {"calendar_days": 800, "regime": {"mode": "full", "allow_yearly_lag": True, "allow_weekly_seasonal_indices": True, "ml_allowed": True, "allow_ets_yearly_seasonality": True}})
        weekly = apply_sufficiency_to_model_config(config, {"calendar_days": 500, "regime": {"mode": "weekly_only", "allow_yearly_lag": False, "allow_weekly_seasonal_indices": True, "ml_allowed": True, "allow_ets_yearly_seasonality": False}})
        self.assertIn(364, full["features"]["lags"])
        self.assertNotIn(364, weekly["features"]["lags"])
        self.assertFalse(weekly["model"]["ml_allowed"] is False)

    def test_apply_sufficiency_to_model_config_uses_weekly_yearly_lag(self) -> None:
        full_config = {
            "data": {"frequency": "W"},
            "features": {"lags": [1, 2, 12, 364]},
            "model": {},
        }
        full = apply_sufficiency_to_model_config(full_config, {"calendar_days": 800, "regime": {"mode": "full", "allow_yearly_lag": True, "allow_weekly_seasonal_indices": True, "ml_allowed": True, "allow_ets_yearly_seasonality": True}})
        self.assertIn(52, full["features"]["lags"])
        self.assertNotIn(364, full["features"]["lags"])
        self.assertEqual(full["sufficiency"]["yearly_lag"], 52)
        weekly_config = {
            "data": {"frequency": "W"},
            "features": {"lags": [1, 2, 12, 52, 364]},
            "model": {},
        }
        weekly = apply_sufficiency_to_model_config(weekly_config, {"calendar_days": 500, "regime": {"mode": "weekly_only", "allow_yearly_lag": False, "allow_weekly_seasonal_indices": True, "ml_allowed": True, "allow_ets_yearly_seasonality": False}})
        self.assertNotIn(52, weekly["features"]["lags"])
        self.assertNotIn(364, weekly["features"]["lags"])

    def test_explicit_opt_out_disables_yearly_lag_in_full_regime(self) -> None:
        config = {
            "data": {"frequency": "W"},
            "features": {"lags": [1, 4, 12], "allow_yearly_lag": False},
            "model": {},
        }
        verdict = {"calendar_days": 800, "regime": {
            "mode": "full", "allow_yearly_lag": True,
            "allow_weekly_seasonal_indices": True,
            "ml_allowed": True, "allow_ets_yearly_seasonality": True,
        }}
        applied = apply_sufficiency_to_model_config(config, verdict)
        self.assertNotIn(52, applied["features"]["lags"])
        self.assertFalse(applied["features"]["allow_yearly_lag"])
        self.assertTrue(applied["sufficiency"]["yearly_lag_explicit"])
        self.assertEqual(applied["sufficiency"]["mode"], "full")

    def test_run_sufficiency_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "configs").mkdir()
            frame = self._frame("2022-01-03", 800)
            frame.to_parquet(root / "data/cleaned_fact.parquet", index=False)
            cfg = storage.load_yaml_config("configs/model.yaml")
            cfg["paths"]["registry"] = "data/registry.sqlite"
            cfg["data"]["input"] = "data/cleaned_fact.parquet"
            import yaml
            (root / "configs/model.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
            (root / "configs/horizons.yaml").write_text(Path("configs/horizons.yaml").read_text(encoding="utf-8"), encoding="utf-8")
            old = Path.cwd()
            try:
                import os
                os.chdir(root)
                result = run_sufficiency("data/cleaned_fact.parquet", "configs/model.yaml")
            finally:
                os.chdir(old)
            self.assertTrue(Path(result["artifacts"]["history_coverage"]).is_file())
            self.assertTrue(Path(result["artifacts"]["sufficiency_verdict"]).is_file())
            self.assertEqual(result["verdict"]["selected_mode"], "full")


if __name__ == "__main__":
    unittest.main()
