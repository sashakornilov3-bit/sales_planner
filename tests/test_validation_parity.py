from __future__ import annotations

import copy
import unittest

import numpy as np
import pandas as pd

from ml.features import DATE, TARGET, build_features, prepare_panel
from storage import load_config, load_yaml_config
from tests.test_ml_train_window import make_sales_frame


class ValidationParityTests(unittest.TestCase):
    """Проверки point-in-time/fixed-origin для Stage 02."""

    def test_future_target_mutation_does_not_change_past_features(self) -> None:
        cfg = load_yaml_config("configs/model_hierarchical.yaml", required=("data", "target", "validation", "model", "features", "paths"))
        horizons = load_config()
        frame = make_sales_frame(days=120, clients=1, skus=2, nonpromo_marker="")
        panel = prepare_panel(frame, horizons, cfg, "units", frame["Дата"].max().normalize())
        feat, _ = build_features(panel, horizons, cfg, "units")
        cut = feat[DATE].max().normalize() - pd.Timedelta(days=14)
        past = feat[DATE] <= cut
        before = feat.loc[past].copy()
        mut = panel.copy()
        mut.loc[mut[DATE] > cut, "Отгружено шт"] = 999999
        feat2, _ = build_features(mut, horizons, cfg, "units")
        after = feat2.loc[past]
        ignore = {"Отгружено шт", "y", "y_nonpromo", "y_gross", "y_return", "y_net", "_target_actual"}
        cols = [c for c in before.columns if c in after.columns and c not in ignore]
        for c in cols:
            b = before[c]
            a = after[c]
            if pd.api.types.is_numeric_dtype(b) or pd.api.types.is_numeric_dtype(a):
                bn = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
                an = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
                self.assertTrue(np.allclose(bn, an, equal_nan=True), msg=c)
            else:
                self.assertTrue(b.fillna("__NA__").astype(str).equals(a.fillna("__NA__").astype(str)), msg=c)


    def test_predict_model_is_deterministic(self) -> None:
        """Одинаковый вход и модель дают одинаковый прогноз (parity sanity)."""
        from ml.features import categorical_columns, feature_columns
        from ml.train import _fit_model, _predict_model

        cfg = load_yaml_config("configs/model_hierarchical.yaml", required=("data", "target", "validation", "model", "features", "paths"))
        horizons = load_config()
        frame = make_sales_frame(days=160, clients=1, skus=2, nonpromo_marker="")
        panel = prepare_panel(frame, horizons, cfg, "units", frame["Дата"].max().normalize())
        feat, reg = build_features(panel, horizons, cfg, "units")
        cols = feature_columns(feat, reg)
        cat = categorical_columns(reg)
        feat = feat.dropna(subset=["lag_1"]).copy()
        train = feat.iloc[: max(20, len(feat) // 2)].copy()
        test = feat.iloc[max(20, len(feat) // 2):].copy()
        if train.empty or test.empty:
            self.skipTest("not enough rows")
        model = _fit_model(train, cols, cat, {"objective": "regression_l1", "n_estimators": 10, "num_leaves": 7, "min_child_samples": 2}, 42, target_name="y_nonpromo", config=cfg)
        p1, _ = _predict_model(model, test, cols, cat, clip_negative=True)
        p2, _ = _predict_model(model, test, cols, cat, clip_negative=True)
        self.assertTrue(np.allclose(p1, p2, equal_nan=True))


if __name__ == "__main__":
    unittest.main()
