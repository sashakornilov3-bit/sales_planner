"""Recovery regression with explicit synthetic inputs; no quality claims."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from ml.features import DATE, ENTITY_KEYS, TARGET, prepare_panel
from ml.hierarchical import aggregate_weekly_frame
from storage import load_config, load_yaml_config
from tests.ml_fixtures import make_sales_frame


class LagPlusOne:
    """Frozen deterministic test double; not a trained LightGBM model."""
    def predict(self, matrix):
        return matrix["lag_1"].to_numpy(float) + 1


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.horizons = load_config()
        self.config = load_yaml_config("configs/model_hierarchical.yaml")
        self.config["features"]["calendar"] = False  # holidays unavailable; real configuration untouched

    def _panel(self):
        fact = make_sales_frame(days=150, clients=1, skus=2, nonpromo_marker="")
        # keep nonpromo only and make actuals deterministic; use real aggregate/prepare path
        fact["Вид операции (промо)"] = ""
        fact["Отгружено шт"] = np.where(fact["Номенклатура"] == "SKU0", 3, 5)
        cutoff = pd.Timestamp("2023-05-30")
        weekly = aggregate_weekly_frame(fact, self.horizons, self.config, "units", cutoff)
        return prepare_panel(weekly, self.horizons, self.config, "units", cutoff)

    def test_reference_is_not_routing(self):
        self.assertEqual(self.horizons["defaults"]["ml_config"], "configs/model_hierarchical.yaml")
        self.assertTrue(self.config["validation"]["fixed_origin_simulation"])
        self.assertFalse(self.horizons["defaults"]["ml_ensemble_enabled"])
        from ml.recovery import validate_recovery_config
        self.assertTrue(validate_recovery_config(self.config))

    def test_reject_unsupported_modes(self):
        from ml.recovery import validate_recovery_config
        for key in ("routing", "hurdle", "direct_horizon", "per_horizon_models"):
            with self.subTest(key=key):
                cfg = copy.deepcopy(self.config)
                cfg["model"][key] = {"enabled": True}
                with self.assertRaisesRegex(ValueError, "HOLD"):
                    validate_recovery_config(cfg)
        cfg = copy.deepcopy(self.config)
        cfg["forecast"]["ensemble"]["enabled"] = True
        with self.assertRaisesRegex(ValueError, "ensemble"):
            validate_recovery_config(cfg)

    def test_future_actuals_and_embargo_do_not_affect_recursive_predictions(self):
        from ml.predict import _recovery_recursive, _simulate_fixed_fold
        panel = self._panel()
        available = pd.Timestamp("2023-04-11")
        dates = pd.date_range("2023-04-25", periods=6, freq="7D")  # skip an embargo week
        test = panel[panel[DATE].isin(dates)].sample(frac=1, random_state=17)
        history = panel[panel[DATE] <= available].copy()
        a, cold = _simulate_fixed_fold(panel, test, available, self.horizons, self.config,
                                        "units", ["lag_1"], [], {}, LagPlusOne())
        self.assertEqual(cold, 0)
        changed = panel.copy()
        changed.loc[changed[DATE] > available, [TARGET, "y_nonpromo", "y_gross", "qty"]] = 99999
        b, _ = _simulate_fixed_fold(changed, test, available, self.horizons, self.config,
                                    "units", ["lag_1"], [], {}, LagPlusOne())
        np.testing.assert_array_equal(a, b)
        direct = _recovery_recursive(history, dates, self.horizons, self.config,
                                     "units", ["lag_1"], [], {}, LagPlusOne())
        from ml.recovery import align_predictions
        aligned, _ = align_predictions(test, direct)
        np.testing.assert_array_equal(a, aligned)
        last = history.sort_values(DATE).drop_duplicates(list(ENTITY_KEYS), keep="last")
        self.assertEqual(len(direct), 12)
        for sku, part in direct.groupby("Номенклатура"):
            initial = float(last.loc[last["Номенклатура"] == sku, TARGET].iloc[0])
            np.testing.assert_allclose(part.sort_values(DATE)["_primary"], initial + np.arange(2, 8))
        history_changed = panel.copy()
        history_changed.loc[history_changed[DATE] == available, TARGET] += 10
        c, _ = _simulate_fixed_fold(history_changed, test, available, self.horizons, self.config,
                                     "units", ["lag_1"], [], {}, LagPlusOne())
        np.testing.assert_allclose(c, a + 10)

    def test_frozen_naive_and_alignment(self):
        from ml.recovery import align_predictions, last_available
        panel = self._panel()
        history = panel[panel[DATE] <= pd.Timestamp("2023-04-11")]
        test = panel[panel[DATE] > pd.Timestamp("2023-04-11")].copy()
        test.loc[:, TARGET] = 100000
        values = last_available(history, test, TARGET)
        self.assertNotEqual(float(values.max()), 100000)
        forecast = test[[*ENTITY_KEYS, DATE]].copy()
        forecast["_primary"] = 1.0
        with self.assertRaisesRegex(ValueError, "пропуск"):
            align_predictions(test, forecast.iloc[1:])
        with self.assertRaisesRegex(ValueError, "дубли"):
            align_predictions(test, pd.concat([forecast, forecast.iloc[:1]]))
        novel = test.iloc[:1].copy()
        novel["Номенклатура"] = "NEW"
        values, cold = align_predictions(pd.concat([test, novel]), forecast)
        self.assertEqual(cold, 1)
        self.assertEqual(values[-1], 0)

    def test_ets_gap_and_target(self):
        from ml.train import _ets_total
        train = pd.DataFrame({DATE: pd.date_range("2023-01-03", periods=16, freq="7D"),
                              TARGET: 1000, "y_nonpromo": 10.0})
        dates = pd.date_range(train[DATE].max() + pd.Timedelta(days=14), periods=3, freq="7D")
        test = pd.DataFrame({DATE: dates, TARGET: 90000, "y_nonpromo": [2., 3., 4.]})
        with patch("src.ets._fit_ets", side_effect=lambda values, steps, seasonal: np.arange(1, steps + 1)) as fit:
            result = _ets_total(train, test, self.config)
        self.assertEqual(fit.call_args.args[1], 4)
        self.assertEqual(result["forecast"], [2., 3., 4.])
        self.assertEqual(result["wape"], 0)
        with patch("src.ets._fit_ets", side_effect=ValueError("fit failed")):
            result = _ets_total(train, test, self.config)
        self.assertEqual(result["status"], "UNAVAILABLE")
        self.assertIn("fit failed", result["reason"])

    def test_snapshot_hash_and_explicit_run_selection(self):
        from ml.predict import _load_run_config, predict_run
        from ml.recovery import config_hash
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / "models" / "test"
            run.mkdir(parents=True)
            data = copy.deepcopy(self.config)
            data["paths"]["models"] = "models"
            path = run / "resolved_config.yaml"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            metadata = {"config_hash": config_hash(data)}
            with patch("storage.data_root", return_value=root):
                self.assertEqual(_load_run_config(data["paths"], "test", metadata), data)
                data["model"]["params"]["n_estimators"] = 1
                path.write_text(yaml.safe_dump(data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "хеш"):
                    _load_run_config(data["paths"], "test", metadata)
        with self.assertRaisesRegex(ValueError, "явный run_id"):
            predict_run(config_path="configs/model_hierarchical.yaml")

    def test_panel_excludes_future_and_partial_weeks(self):
        fact = make_sales_frame(days=150, clients=1, skus=1, nonpromo_marker="")
        fact["Вид операции (промо)"] = ""
        cutoff = pd.Timestamp("2023-05-28")  # Sunday, partial last week
        weekly = aggregate_weekly_frame(fact, self.horizons, self.config, "units", cutoff)
        self.assertEqual(weekly[DATE].max(), pd.Timestamp("2023-05-23"))
        self.assertEqual(weekly[DATE].min(), pd.Timestamp("2023-01-10"))


if __name__ == "__main__":
    unittest.main()
