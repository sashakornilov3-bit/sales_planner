from __future__ import annotations

"""Проверки point-in-time контракта src.features."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml_fixtures import make_sales_frame
from src.features import run_features


class SrcFeatureTests(unittest.TestCase):
    """Проверяет отсутствие влияния будущих строк и схему признаков."""

    def test_future_rows_do_not_change_past_features(self) -> None:
        """Изменение строк после T не меняет ни один признак для дат <= T."""
        frame = make_sales_frame(days=180, clients=2, skus=2)
        as_of = frame["Дата"].max()
        target_day = as_of - pd.Timedelta(days=10)
        future = frame["Дата"] > target_day
        changed = frame.copy()
        changed.loc[future, "Отгружено шт"] = 999999
        changed.loc[future, "Отгружено кг"] = 999999
        changed.loc[future, "Сумма без НДС"] = 999999

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            altered = root / "altered.parquet"
            frame.to_parquet(source, index=False)
            changed.to_parquet(altered, index=False)
            with patch("storage.data_root", return_value=root):
                first = run_features(source, as_of)
                first_frame = pd.read_parquet(root / "data/features/features.parquet")
                run_features(altered, as_of)
                second_frame = pd.read_parquet(root / "data/features/features.parquet")
            schema = json.loads(
                (root / "data/features/features_schema.json").read_text(encoding="utf-8")
            )

        names = schema["names"]
        compare = ["Клиент", "Номенклатура", "Адрес доставки", "Дата", *names]
        left = first_frame.loc[first_frame["Дата"] <= target_day, compare].reset_index(drop=True)
        right = second_frame.loc[second_frame["Дата"] <= target_day, compare].reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right)
        self.assertEqual(first["metadata"]["warmup_days"], 56)
        self.assertGreater(len(names), 0)

    def test_schema_forbids_vat_and_global_aggregates(self) -> None:
        """Схема содержит dtypes и не содержит НДС или глобальных агрегатов."""
        frame = make_sales_frame(days=120, clients=1, skus=1)
        as_of = frame["Дата"].max()
        progress: list[tuple[int, str]] = []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            with patch("storage.data_root", return_value=root):
                payload = run_features(
                    source,
                    as_of,
                    progress=lambda percent, text: progress.append((percent, text)),
                )
            schema = json.loads(
                (root / "data/features/features_schema.json").read_text(encoding="utf-8")
            )
            features = pd.read_parquet(root / "data/features/features.parquet")
            parquet_exists = (root / "data/features/features.parquet").is_file()

        names = schema["names"]
        self.assertTrue(parquet_exists)
        self.assertEqual(schema["warmup_days"], 56)
        self.assertEqual(schema["hierarchy_levels"], ["Группа", "Категория", "Торговая марка"])
        self.assertNotIn("Сумма с НДС", names)
        self.assertFalse(any("global" in name or "итого" in name for name in names))
        self.assertTrue(all(name in features.columns for name in names))
        self.assertEqual(schema["dtypes"], {name: str(features[name].dtype) for name in names})
        self.assertEqual(payload["metadata"]["schema"], "data/features/features_schema.json")
        values = [percent for percent, _ in progress]
        self.assertTrue(progress)
        self.assertEqual(values[-1], 100)
        self.assertEqual(values, sorted(values))
        self.assertTrue(all(0 <= percent <= 100 for percent in values))

    def test_promo_artifact_has_categorical_columns(self) -> None:
        """promo_features.parquet содержит категориальные признаки и тайминг."""
        frame = make_sales_frame(
            days=120, clients=1, skus=1, nonpromo_marker=""
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            with patch("storage.data_root", return_value=root):
                payload = run_features(source, frame["Дата"].max())
            promo = pd.read_parquet(root / "data/features/promo_features.parquet")

        for name in (
            "promo_type",
            "promo_subgroup",
            "promo_status",
            "promo_action_hash",
            "promo_duration_days",
            "promo_days_since_start",
            "promo_days_to_end",
            "promo_plan_known",
            "promo_plan_label",
        ):
            self.assertIn(name, promo.columns)
        self.assertEqual(payload["metadata"]["promo_features"], "data/features/promo_features.parquet")

    def test_lag_uses_only_previous_day(self) -> None:
        """lag_7 для даты T равен target за T-7."""
        frame = make_sales_frame(days=120, clients=1, skus=1)
        as_of = frame["Дата"].max()
        target_day = as_of - pd.Timedelta(days=14)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            with patch("storage.data_root", return_value=root):
                run_features(source, as_of)
            features = pd.read_parquet(root / "data/features/features.parquet")

        key = {"Клиент": "C0", "Номенклатура": "SKU0", "Адрес доставки": "A00"}
        current = features.loc[
            features["Дата"].eq(target_day)
            & features["Клиент"].eq(key["Клиент"])
            & features["Номенклатура"].eq(key["Номенклатура"])
            & features["Адрес доставки"].eq(key["Адрес доставки"])
        ].iloc[0]
        previous = features.loc[
            features["Дата"].eq(target_day - pd.Timedelta(days=7))
            & features["Клиент"].eq(key["Клиент"])
            & features["Номенклатура"].eq(key["Номенклатура"])
            & features["Адрес доставки"].eq(key["Адрес доставки"])
        ].iloc[0]
        self.assertEqual(current["lag_7"], previous["y"])


if __name__ == "__main__":
    unittest.main()
