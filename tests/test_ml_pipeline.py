from __future__ import annotations

"""Сквозной синтетический тест ML-контура."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from openpyxl import load_workbook


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml.evaluate import evaluate_run, write_metric_choice_from_runs
from ml.export import export_run
from ml.features import feature_dataset_run
from ml.leakage_audit import audit_run
from ml.predict import predict_run
from ml.train import train_run
from ml.bias import bias_report_run
from workflow import run_ml_bias_report
from ml_fixtures import make_sales_frame
from src.censored import build_lost_sales_frame
from storage import load_config, load_yaml_config


def assert_progress(test: unittest.TestCase, events: list[tuple[int, str]]) -> None:
    """Проверяет полноту и монотонность событий прогресса."""
    test.assertTrue(events)
    values = [percent for percent, _ in events]
    test.assertEqual(values[-1], 100)
    test.assertEqual(values, sorted(values))
    test.assertTrue(all(0 <= percent <= 100 for percent in values))
    test.assertTrue(all(message for _, message in events))


class MlPipelineTests(unittest.TestCase):
    """Проверяет признаки → train → audit → evaluate → predict."""

    def test_full_ml_cycle_on_synthetic_data(self) -> None:
        """Полный цикл создаёт модель, отчёты и прогноз с валидным контрактом."""
        frame = make_sales_frame(days=600, clients=2, skus=2, nonpromo_marker="")
        frame.loc[frame["Категория"] == "Кат0", "Категория"] = "Весовой товар"
        config = copy.deepcopy(load_yaml_config("configs/model.yaml"))
        config["model"]["tuning"]["enabled"] = False
        config["model"]["params"].update({"n_estimators": 20, "max_depth": 3, "num_leaves": 7})
        config["metrics"]["bootstrap_iterations"] = 50
        progress: dict[str, list[tuple[int, str]]] = {
            name: []
            for name in (
                "features",
                "train",
                "audit",
                "evaluate",
                "predict",
                "export",
            )
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            as_of = frame["Дата"].max().date().isoformat()
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("ml.evaluate.load_yaml_config", return_value=config),
                patch("ml.predict.load_yaml_config", return_value=config),
                patch("ml.leakage_audit.load_yaml_config", return_value=config),
                patch("ml.features.load_yaml_config", return_value=config),
                patch("ml.export.load_yaml_config", return_value=config),
            ):
                features = feature_dataset_run(
                    input_path=str(source),
                    progress=lambda percent, text: progress["features"].append(
                        (percent, text)
                    ),
                )
                self.assertTrue((root / "data/features/features.parquet").is_file())
                self.assertTrue((root / "data/features/promo_features.parquet").is_file())
                self.assertGreater(features["metadata"]["rows"], 0)
                trained = train_run(
                    "configs/model.yaml",
                    seed=11,
                    input_path=str(source),
                    as_of=as_of,
                    progress=lambda percent, text: progress["train"].append(
                        (percent, text)
                    ),
                )
                run_id = trained["run_id"]
                self.assertEqual(trained["metadata"]["as_of"], as_of)
                self.assertTrue((root / f"data/models/{run_id}/model.txt").is_file())
                report = audit_run(
                    run_id,
                    progress=lambda percent, text: progress["audit"].append(
                        (percent, text)
                    ),
                )
                self.assertNotEqual(report["status"], "critical")
                horizons = load_config()
                lost = build_lost_sales_frame(
                    frame,
                    qty_column=horizons["columns"]["qty"],
                    shortfall_column=horizons["columns"]["shortfall_qty"],
                    date_column=horizons["columns"]["date"],
                    horizons=horizons,
                )
                (root / "data").mkdir(parents=True, exist_ok=True)
                lost.to_parquet(root / "data/lost_sales.parquet", index=False)
                evaluation = evaluate_run(
                    run_id,
                    "client",
                    progress=lambda percent, text: progress["evaluate"].append(
                        (percent, text)
                    ),
                )
                self.assertTrue(evaluation["splits"])
                promo_eval_file = root / f"data/evaluations/{run_id}_promo_evaluation.json"
                self.assertTrue(promo_eval_file.is_file())
                self.assertIn("promo", evaluation["promo_windows"])
                self.assertIn("nonpromo", evaluation["promo_windows"])
                self.assertEqual(evaluation["target"], "non-promo")
                self.assertEqual(evaluation["promo_scenario"], "none")
                self.assertTrue(any("MASE" in item for item in evaluation["warnings"]))
                censored_file = root / "data/censored_report.json"
                self.assertTrue(censored_file.is_file())
                censored_payload = json.loads(censored_file.read_text(encoding="utf-8"))
                self.assertEqual(
                    censored_payload["target_policy"], "shipment_target_unchanged"
                )
                self.assertEqual(censored_payload["diagnostics"]["status"], "ok")
                self.assertIn(
                    "uncensored_subset", evaluation["censored_diagnostics"]
                )
                segment_file = root / "data/evaluations/segment_metrics.json"
                self.assertTrue(segment_file.is_file())
                segments = json.loads(segment_file.read_text(encoding="utf-8"))
                self.assertEqual(
                    segments["focus_segments"], ["ФорматТТ", "Канал продаж"]
                )
                self.assertEqual(
                    segments["focus_segments_display"], ["Формат ТТ", "Канал продаж"]
                )
                self.assertTrue(segments["by_segment"])
                self.assertEqual(segments["grain"], config["target"]["grain"])
                self.assertEqual(
                    segments["delivery_address_treatment"],
                    "categorical_key_no_numeric_encoding",
                )
                self.assertTrue(segments["weight_categories"])
                choice_file = root / "data/reports/metric_choice.md"
                self.assertTrue(choice_file.is_file())
                choice_text = choice_file.read_text(encoding="utf-8")
                self.assertIn("Выбор метрики", choice_text)
                self.assertIn("| шт |", choice_text)
                self.assertIn("| кг |", choice_text)
                self.assertIn("числовые суффиксы", choice_text)
                units_report = copy.deepcopy(evaluation)
                units_report["run_id"] = "units-run"
                units_report["segment_metrics"]["overall"]["wape"] = 0.5
                (root / "data/evaluations/units-run.json").write_text(
                    json.dumps(units_report, ensure_ascii=False), encoding="utf-8"
                )
                kg_report = copy.deepcopy(evaluation)
                kg_report["run_id"] = "kg-run"
                kg_report["segment_metrics"]["overall"]["wape"] = 0.01
                kg_report["segment_metrics"]["metric"] = "kg"
                (root / "data/evaluations/kg-run.json").write_text(
                    json.dumps(kg_report, ensure_ascii=False), encoding="utf-8"
                )
                choice = write_metric_choice_from_runs(
                    "units-run", "kg-run", "configs/model.yaml"
                )
                self.assertEqual(choice["choice"], "kg")
                choice_text = choice_file.read_text(encoding="utf-8")
                self.assertIn("отдельные запуски", choice_text)
                latest_evaluation = evaluate_run(None, "category")
                self.assertEqual(latest_evaluation["run_id"], run_id)
                self.assertFalse(
                    any(
                        row["метрика"] == "wape" and pd.isna(row["значение"])
                        for row in evaluation["rows"]
                        if row["разбиение"].startswith("fold ")
                    )
                )
                forecast = predict_run(
                    run_id,
                    "1w",
                    "client,sku",
                    input_path=str(source),
                    as_of=as_of,
                    progress=lambda percent, text: progress["predict"].append(
                        (percent, text)
                    ),
                )
                self.assertEqual(forecast["metadata"]["as_of"], as_of)
                self.assertEqual(forecast["metadata"]["promo_scenario"], "none")
                self.assertTrue(forecast["metadata"]["sum_control"]["enabled"])
                self.assertIn("reference", forecast["metadata"]["sum_control"])
                self.assertFalse(
                    any("отличается от даты обучения" in item for item in forecast["warnings"])
                )
                output = forecast["forecast"]
                self.assertEqual(len(output), 28)
                self.assertTrue((root / f"data/forecasts/{run_id}/forecast_1w.parquet").is_file())
                required = {
                    "Клиент",
                    "Номенклатура",
                    "Адрес доставки",
                    "Дата",
                    "Прогноз шт",
                    "Прогноз кг",
                    "Прогноз сумма без НДС",
                    "Нижняя граница 80%",
                    "Верхняя граница 80%",
                    "Версия",
                    "Статус",
                }
                self.assertTrue(required.issubset(output.columns))
                self.assertFalse(output["Прогноз шт"].isna().any())
                self.assertTrue((output["Прогноз шт"] >= 0).all())
                self.assertTrue((output["Прогноз кг"] >= 0).all())
                self.assertTrue((output["Прогноз сумма без НДС"] >= 0).all())
                promo_total = output.get(
                    "Прогноз промо шт", pd.Series(0.0, index=output.index)
                )
                self.assertTrue((pd.to_numeric(promo_total, errors="coerce").fillna(0) == 0).all())
                exported = export_run(
                    run_id,
                    output="data/exports/ml_all.xlsx",
                    horizon="1w",
                    progress=lambda percent, text: progress["export"].append(
                        (percent, text)
                    ),
                )
                path = root / "data/exports/ml_all.xlsx"
                self.assertTrue(path.is_file())
                book = load_workbook(path, read_only=True)
                self.assertEqual(book.sheetnames[0], "Сводка")
                for name in (
                    "Прогноз fact",
                    "Прогноз ML",
                    "Прогноз неделя",
                    "План 6w fact",
                    "План 3w fact",
                    "Ограничения",
                ):
                    self.assertIn(name, book.sheetnames)
                header = [
                    cell.value
                    for cell in next(book["Прогноз fact"].iter_rows(min_row=1, max_row=1))
                ]
                book.close()
                self.assertEqual(header, load_config()["export"]["fact_header"])
                fact = pd.read_excel(
                    path, sheet_name="Прогноз fact", dtype=str, keep_default_na=False
                )
                expected_qty = pd.to_numeric(fact["Отгружено, шт"]).round(6)
                actual_qty = pd.Series(output["Прогноз шт"]).round(6)
                self.assertTrue(expected_qty.eq(actual_qty).all())
                self.assertTrue((fact["Юр.лицо"] == "").all())
                self.assertTrue((fact["Сумма с НДС, RUR"] == "").all())
                self.assertEqual(exported["output"], "data/exports/ml_all.xlsx")
        for events in progress.values():
            assert_progress(self, events)

    def test_bias_report_compares_forecast_with_fact_after_as_of(self) -> None:
        """Отчёт смещения считает bias по факту после среза и пишет JSON."""
        frame = make_sales_frame(days=650, clients=2, skus=2, nonpromo_marker="")
        config = copy.deepcopy(load_yaml_config("configs/model.yaml"))
        config["model"]["tuning"]["enabled"] = False
        config["model"]["params"].update({"n_estimators": 20, "max_depth": 3, "num_leaves": 7})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input.parquet"
            frame.to_parquet(source, index=False)
            as_of = (frame["Дата"].max() - pd.Timedelta(days=30)).date().isoformat()
            with (
                patch("storage.data_root", return_value=root),
                patch("ml.train.load_yaml_config", return_value=config),
                patch("ml.predict.load_yaml_config", return_value=config),
                patch("ml.bias.load_yaml_config", return_value=config),
            ):
                trained = train_run("configs/model.yaml", seed=11, input_path=str(source), as_of=as_of)
                run_id = trained["run_id"]
                predict_run(
                    run_id,
                    horizon="3w",
                    level=["sku", "client"],
                    config_path="configs/model.yaml",
                    as_of=as_of,
                )
                report = bias_report_run(run_id, "configs/model.yaml", horizon="3w", segments=["Категория"])
                self.assertEqual(report["run_id"], run_id)
                self.assertEqual(report["horizon"], "3w")
                self.assertGreater(report["rows_compared"], 0)
                self.assertIn("bias", report)
                self.assertIn("wape", report)
                self.assertTrue((root / f"data/evaluations/{run_id}_bias_after_asof.json").is_file())
                workflow_result = run_ml_bias_report("configs/model.yaml", run_id=run_id, horizon="3w", segments="Категория")
                self.assertEqual(workflow_result["title"], "Смещение после среза")
                self.assertTrue(workflow_result["rows"])

    def test_audit_detects_short_history_before_training(self) -> None:
        """Короткая история не даёт обучить модель и не создаёт артефакты."""
        frame = make_sales_frame(days=120, clients=1, skus=1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "short.parquet"
            frame.to_parquet(source, index=False)
            with patch("storage.data_root", return_value=root):
                with self.assertRaises(ValueError):
                    train_run("configs/model.yaml", seed=3, input_path=str(source))


if __name__ == "__main__":
    unittest.main()
