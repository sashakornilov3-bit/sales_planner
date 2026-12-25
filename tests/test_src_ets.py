from __future__ import annotations

"""Проверки ETS-бенчмарка на фолдах LightGBM."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml_fixtures import make_sales_frame
from ml.features import DATE
from ml.hierarchical import aggregate_weekly_frame
from src.ets import run_ets
from storage import load_config, load_yaml_config


class EtsBenchmarkTests(unittest.TestCase):
    """Проверяет фолды, короткую историю и контракт выходного JSON."""

    def _prepare_run(self, root: Path) -> tuple[str, dict]:
        frame = make_sales_frame(days=210, clients=2, skus=2)
        source = root / "input.parquet"
        frame.to_parquet(source, index=False)
        dates = sorted(frame["Дата"].unique())
        train_end = pd.Timestamp(dates[70])
        test_start = train_end + pd.Timedelta(days=8)
        test_end = test_start + pd.Timedelta(days=6)
        run_id = "lgbmtest"
        snapshot = (
            frame.groupby(
                ["Клиент", "Номенклатура", "Адрес доставки", "Дата"], as_index=False
            )["Отгружено шт"]
            .sum()
            .rename(columns={"Отгружено шт": "y"})
        )
        run_dir = root / f"data/models/{run_id}"
        run_dir.mkdir(parents=True)
        snapshot.to_parquet(run_dir / "features.parquet", index=False)
        metadata = {
            "run_id": run_id,
            "as_of": pd.Timestamp(dates[-1]).strftime("%Y-%m-%d"),
            "metric": "units",
            "target_column": "Отгружено шт",
            "data_input": str(source),
            "sampling": {"illustrative": False},
            "folds": [
                {
                    "fold": 1,
                    "train_start": pd.Timestamp(dates[0]).strftime("%Y-%m-%d"),
                    "train_end": train_end.strftime("%Y-%m-%d"),
                    "test_start": test_start.strftime("%Y-%m-%d"),
                    "test_end": test_end.strftime("%Y-%m-%d"),
                    "embargo_days": 7,
                }
            ],
        }
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
        )
        return run_id, metadata

    def test_short_history_disables_seasonality_and_writes_json(self) -> None:
        """История <104 недель даёт сезонный индекс 1.0 и warning."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_id, metadata = self._prepare_run(root)
            with patch("storage.data_root", return_value=root):
                result = run_ets(run_id)
            output = root / f"data/evaluations/{run_id}_ets.json"
            payload = json.loads(output.read_text(encoding="utf-8"))
            output_exists = output.is_file()

        self.assertEqual(result["output"], f"data/evaluations/{run_id}_ets.json")
        self.assertTrue(output_exists)
        self.assertEqual(payload["run_id"], run_id)
        self.assertEqual(payload["model"], "ets")
        self.assertEqual(payload["horizon_weeks"], 6)
        self.assertEqual(payload["folds"][0]["train_end"], metadata["folds"][0]["train_end"])
        self.assertEqual(payload["folds"][0]["test_start"], metadata["folds"][0]["test_start"])
        self.assertIn("wape", payload["folds"][0]["metrics"])
        self.assertIn("mase", payload["folds"][0]["metrics"])
        self.assertEqual(len(payload["forecast"]), 24)
        self.assertTrue(all(row["seasonality"] == "none" for row in payload["forecast"]))
        self.assertTrue(all(row["seasonal_index"] == 1.0 for row in payload["forecast"]))
        self.assertTrue(any("<104" in item for item in payload["warnings"]))
        self.assertEqual(len(payload["totals"]), 6)

    def test_hierarchical_run_builds_weekly_series_from_fact(self) -> None:
        """Иерархический run агрегирует факт до адреса «Все» и даёт прогноз."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_id, _ = self._prepare_hierarchical_run(root)
            with patch("storage.data_root", return_value=root):
                result = run_ets(run_id, config_path="configs/model_hierarchical.yaml")
            output = root / f"data/evaluations/{run_id}_ets.json"
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(result["output"], f"data/evaluations/{run_id}_ets.json")
        self.assertEqual(len(payload["folds"]), 1)
        self.assertIn("wape", payload["folds"][0]["metrics"])
        self.assertEqual(len(payload["forecast"]), 24)
        self.assertEqual(len(payload["totals"]), 6)
        self.assertTrue(
            all(row["Адрес доставки"] == "Все" for row in payload["forecast"])
        )
        self.assertTrue(all(row["forecast"] >= 0 for row in payload["forecast"]))

    def test_hierarchical_run_rejects_non_hierarchical_config(self) -> None:
        """Несовпадение режима run и конфига даёт подсказку до расчёта фолдов."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_id, _ = self._prepare_hierarchical_run(root)
            with patch("storage.data_root", return_value=root):
                with self.assertRaisesRegex(ValueError, "model_hierarchical"):
                    run_ets(run_id, config_path="configs/model.yaml")

    def _prepare_hierarchical_run(self, root: Path) -> tuple[str, dict]:
        frame = make_sales_frame(days=210, clients=2, skus=2, nonpromo_marker="")
        source = root / "input.parquet"
        frame.to_parquet(source, index=False)
        config = load_yaml_config(
            "configs/model_hierarchical.yaml",
            required=("data", "horizon", "paths", "target", "validation"),
        )
        horizons = load_config()
        as_of = frame[DATE].max().normalize()
        weekly = aggregate_weekly_frame(frame, horizons, config, "units", as_of)
        dates = sorted(weekly[DATE].unique())
        train_end = pd.Timestamp(dates[20])
        test_start = train_end + pd.Timedelta(days=7)
        run_id = "hierets"
        snapshot = (
            weekly[
                ["Клиент", "Номенклатура", "Адрес доставки", DATE, "Отгружено шт"]
            ]
            .rename(columns={"Отгружено шт": "y"})
            .copy()
        )
        run_dir = root / f"data/models/{run_id}"
        run_dir.mkdir(parents=True)
        snapshot.to_parquet(run_dir / "features.parquet", index=False)
        metadata = {
            "run_id": run_id,
            "as_of": pd.Timestamp(as_of).strftime("%Y-%m-%d"),
            "metric": "units",
            "target_column": "Отгружено шт",
            "data_input": str(source),
            "hierarchical": True,
            "sampling": {"illustrative": False},
            "folds": [
                {
                    "fold": 1,
                    "train_start": pd.Timestamp(dates[0]).strftime("%Y-%m-%d"),
                    "train_end": train_end.strftime("%Y-%m-%d"),
                    "test_start": test_start.strftime("%Y-%m-%d"),
                    "test_end": test_start.strftime("%Y-%m-%d"),
                    "embargo_days": 7,
                }
            ],
        }
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
        )
        return run_id, metadata

    def test_progress_callback_reports_ets_stages(self) -> None:
        """Callback получает начало, фолды и завершение ETS."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_id, _ = self._prepare_run(root)
            progress = Mock()
            with patch("storage.data_root", return_value=root):
                run_ets(run_id, progress=progress)
        values = [call.args[0] for call in progress.call_args_list]
        messages = [call.args[1] for call in progress.call_args_list]
        self.assertEqual(values[0], 0)
        self.assertEqual(values[-1], 100)
        self.assertTrue(any("фолд 1/1" in message for message in messages))
        self.assertTrue(any("запись отчёта" in message for message in messages))

    def test_repeat_run_is_deterministic(self) -> None:
        """Повторный расчёт на тех же данных даёт тот же JSON."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_id, _ = self._prepare_run(root)
            with patch("storage.data_root", return_value=root):
                run_ets(run_id)
                first = (root / f"data/evaluations/{run_id}_ets.json").read_text(
                    encoding="utf-8"
                )
                run_ets(run_id)
                second = (root / f"data/evaluations/{run_id}_ets.json").read_text(
                    encoding="utf-8"
                )
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
