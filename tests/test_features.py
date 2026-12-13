from __future__ import annotations

"""Тесты point-in-time признаков и rolling-origin."""

import sys
import unittest
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml.features import (
    DATE,
    ENTITY_KEYS,
    TARGET,
    add_nonpromo_demand,
    build_features,
    categorical_columns,
    extend_future_panel,
    feature_columns,
    limit_entities,
    prepare_panel,
    prepare_training_data,
    promo_scenario,
)
from ml.splits import (
    assert_no_entity_date_overlap,
    inner_tuning_folds,
    rolling_origin_folds,
    select_fold,
)
from ml_fixtures import make_sales_frame
from storage import load_config, load_yaml_config


class FeatureTests(unittest.TestCase):
    """Проверяет отсутствие будущих данных и границы среза."""

    def setUp(self) -> None:
        """Готовит конфигурации и короткую синтетическую панель."""
        self.horizons = load_config()
        self.config = load_yaml_config("configs/model.yaml")
        self.frame = make_sales_frame(days=120, clients=2, skus=2)

    def test_lag_uses_only_past_rows(self) -> None:
        """lag_7 на дату D равен target за D-7, а не текущему значению."""
        panel = prepare_panel(
            self.frame,
            self.horizons,
            self.config,
            "units",
            self.frame[DATE].max(),
        )
        featured, registry = build_features(
            panel, self.horizons, self.config, "units"
        )
        one = featured[
            (featured["Клиент"] == "C0")
            & (featured["Номенклатура"] == "SKU0")
        ].sort_values(DATE)
        self.assertEqual(one.iloc[10]["lag_7"], one.iloc[3][TARGET])
        self.assertIn("lag_7", {item["feature"] for item in registry})

    def test_nonpromo_demand_ignores_promo_zero_days(self) -> None:
        """Лаги non-promo не обнуляются на промо-днях и не видят будущее."""
        panel = pd.DataFrame(
            {
                "Клиент": ["C0"] * 6,
                "Номенклатура": ["SKU0"] * 6,
                "Адрес доставки": ["A0"] * 6,
                DATE: pd.date_range("2024-01-01", periods=6),
                TARGET: [10, 10, 10, 20, 20, 30],
                "y_nonpromo": [10, 0, 0, 20, 0, 30],
                "is_promo": [0, 1, 1, 0, 1, 0],
            }
        )
        demand = add_nonpromo_demand(panel, self.config)
        self.assertEqual(demand.tolist(), [10.0, 10.0, 10.0, 15.0, 15.0, 20.0])
        changed = panel.copy()
        changed.loc[5, "y_nonpromo"] = 999
        changed_demand = add_nonpromo_demand(changed, self.config)
        self.assertEqual(changed_demand.iloc[:5].tolist(), demand.iloc[:5].tolist())

    def test_training_drops_censored_days_and_warmup(self) -> None:
        """Последние 7 дней и первые 42 дня лагов не попадают в обучение."""
        training, _, columns, _ = prepare_training_data(
            self.frame,
            self.horizons,
            self.config,
            "units",
            self.frame[DATE].max(),
        )
        self.assertLessEqual(
            training[DATE].max(),
            self.frame[DATE].max() - pd.Timedelta(days=7),
        )
        self.assertNotIn(TARGET, columns)
        self.assertNotIn("Сумма с НДС", columns)
        self.assertIn("posthoc_return_amount", columns)

    def test_as_of_after_last_date_raises(self) -> None:
        """Срез позже данных не создаёт фантомные будущие нули."""
        with self.assertRaises(ValueError):
            prepare_panel(
                self.frame,
                self.horizons,
                self.config,
                "units",
                self.frame[DATE].max() + pd.Timedelta(days=1),
            )

    def test_limit_entities_keeps_whole_time_series(self) -> None:
        """Сэмплирование режет сущности целиком, а не отдельные строки."""
        config = {**self.config, "data": {**self.config["data"], "max_rows_in_memory": 100}}
        sampled, meta = limit_entities(self.frame, config, seed=42)
        self.assertTrue(meta["illustrative"])
        before = set(map(tuple, self.frame[list(ENTITY_KEYS)].drop_duplicates().to_numpy()))
        after = set(map(tuple, sampled[list(ENTITY_KEYS)].drop_duplicates().to_numpy()))
        self.assertTrue(after.issubset(before))
        counts = sampled.groupby(list(ENTITY_KEYS)).size()
        self.assertTrue((counts == self.frame[DATE].nunique()).all())

    def test_future_panel_without_promo_has_no_promo_flags(self) -> None:
        """Сценарий без промо не размечает будущие строки как промо."""
        self.assertEqual(promo_scenario(self.config), "none")
        cutoff = self.frame[DATE].max()
        panel = prepare_panel(
            self.frame,
            self.horizons,
            self.config,
            "units",
            cutoff,
        )
        future = extend_future_panel(
            panel, cutoff, 3, self.horizons, self.config
        )
        future_rows = future[future[DATE] > cutoff]
        self.assertEqual(len(future_rows), len(panel[list(ENTITY_KEYS)].drop_duplicates()) * 3)
        self.assertTrue((future_rows["is_promo"] == 0).all())
        self.assertFalse((future_rows["promo_type"] == "none").any())
        self.assertFalse((future_rows["promo_article"] == "none").any())

    def test_spike_features_use_only_past_rows(self) -> None:
        """key_max и key_nz_count не включают текущий факт."""
        config = {
            **self.config,
            "features": {
                **self.config["features"],
                "spike": {"enabled": True, "windows": [4]},
            },
        }
        panel = prepare_panel(
            self.frame,
            self.horizons,
            config,
            "units",
            self.frame[DATE].max(),
        )
        featured, registry = build_features(panel, self.horizons, config, "units")
        one = featured[
            (featured["Клиент"] == "C0")
            & (featured["Номенклатура"] == "SKU0")
        ].sort_values(DATE)
        past = one.iloc[6:10][TARGET]
        self.assertEqual(one.iloc[10]["key_max_4"], past.max())
        self.assertEqual(one.iloc[10]["key_nz_count_4"], (past > 0).sum())
        self.assertIn("key_max_4", {item["feature"] for item in registry})

    def test_entity_ids_are_registered_as_categorical(self) -> None:
        """Настроенные ID клиента и SKU попадают в категориальные признаки."""
        config = {
            **self.config,
            "features": {
                **self.config["features"],
                "entity_ids": ["Клиент", "Номенклатура"],
            },
        }
        panel = prepare_panel(
            self.frame,
            self.horizons,
            config,
            "units",
            self.frame[DATE].max(),
        )
        _, registry = build_features(panel, self.horizons, config, "units")
        entries = {item["feature"]: item for item in registry}
        self.assertEqual(entries["Клиент"]["scope"], "entity")
        self.assertEqual(entries["Клиент"]["available_at"], "known_in_advance")
        self.assertEqual(entries["Номенклатура"]["scope"], "entity")
        self.assertIn("Клиент", categorical_columns(registry))
        self.assertIn("Номенклатура", categorical_columns(registry))

    def test_entity_ids_reject_unknown_columns(self) -> None:
        """Опечатка в entity_ids не маскируется пустым списком признаков."""
        config = {
            **self.config,
            "features": {
                **self.config["features"],
                "entity_ids": ["Неизвестный ключ"],
            },
        }
        panel = prepare_panel(
            self.frame,
            self.horizons,
            config,
            "units",
            self.frame[DATE].max(),
        )
        with self.assertRaises(ValueError):
            build_features(panel, self.horizons, config, "units")

    def test_post_hoc_features_are_registered_as_high_risk(self) -> None:
        """Post-hoc признаки помечены в реестре и доступны для аудита."""
        panel = prepare_panel(
            self.frame,
            self.horizons,
            self.config,
            "units",
            self.frame[DATE].max(),
        )
        _, registry = build_features(panel, self.horizons, self.config, "units")
        posthoc = {
            item["feature"]: item
            for item in registry
            if item["feature"] in {"posthoc_return_amount", "posthoc_shortfall"}
        }
        self.assertEqual(posthoc["posthoc_return_amount"]["risk"], "high")
        self.assertEqual(posthoc["posthoc_shortfall"]["risk"], "high")


class SplitTests(unittest.TestCase):
    """Проверяет rolling-origin, embargo и внутренние фолды."""

    def setUp(self) -> None:
        """Готовит длинную панель и конфигурацию."""
        self.config = load_yaml_config("configs/model.yaml")
        self.frame = make_sales_frame(days=600, clients=2, skus=2)
        self.keys = list(ENTITY_KEYS)

    def test_rolling_origin_has_four_non_overlapping_folds(self) -> None:
        """Четыре фолда не пересекаются по (сущность, дата)."""
        folds = rolling_origin_folds(self.frame, self.config)
        self.assertEqual(len(folds), 4)
        for fold in folds:
            train, test = select_fold(self.frame, fold)
            assert_no_entity_date_overlap(train, test, self.keys)
            self.assertLess(pd.Timestamp(fold["train_end"]), pd.Timestamp(fold["test_start"]))

    def test_short_history_rejected(self) -> None:
        """Истории меньше 52 недель недостаточно."""
        short = make_sales_frame(days=120, clients=1, skus=1)
        with self.assertRaises(ValueError):
            rolling_origin_folds(short, self.config)

    def test_inner_folds_stay_inside_train_window(self) -> None:
        """Подбор параметров не выходит за пределы train-окна."""
        folds = rolling_origin_folds(self.frame, self.config)
        train, _ = select_fold(self.frame, folds[0])
        inner = inner_tuning_folds(train, self.config)
        self.assertTrue(inner)
        for fold in inner:
            self.assertLessEqual(pd.Timestamp(fold["test_end"]), train[DATE].max())
            self.assertLess(pd.Timestamp(fold["train_end"]), pd.Timestamp(fold["test_start"]))


if __name__ == "__main__":
    unittest.main()
