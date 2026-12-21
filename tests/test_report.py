from __future__ import annotations

"""Проверки Markdown/HTML-отчёта по артефактам запуска."""

import json
import sqlite3
import sys
import tempfile
from contextlib import closing
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import dashboard_data, registry, report


RUN_ID = "abcdef123456"
PLOTLY_STUB = "window.Plotly = window.Plotly || {};"


def _write_json(path: Path, payload: dict) -> None:
    """Пишет JSON-фикстуру."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _prepare_run(
    root: Path,
    *,
    sampled: bool = False,
    wape: float = 0.20,
    audit_status: str = "PASS",
    forecast: bool = True,
    manifest: bool = True,
) -> None:
    """Создаёт минимальный набор артефактов под временным data_root."""
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    pd.DataFrame({"Дата": dates, "Отгружено шт": [10, 12, 11, 13, 14]}).to_parquet(
        data / "cleaned_fact.parquet", index=False
    )
    pd.DataFrame(
        {
            "Примечание": ["дубль", "отрицательная отгрузка (возврат)"],
            "_exclude": [True, True],
        }
    ).to_parquet(data / "excluded_rows.parquet", index=False)
    _write_json(
        data / "ingest_log.json",
        {
            "as_of": "2024-01-05",
            "source": "input.parquet",
            "source_sha256": "a" * 64,
            "cleaned_sha256": "b" * 64,
            "excluded_sha256": "c" * 64,
            "rows_read": 100,
            "rows_excluded": 2,
            "history": {
                "available_days": 600,
                "required_days": 399,
                "deficit": 0,
                "min_train_weeks": 52,
                "n_folds": 4,
                "basis": "calendar_span_after_censoring",
            },
            "exclusions": {
                "дубль": 1,
                "отрицательная отгрузка (возврат)": 1,
                "promo_kept_for_ml": 0,
            },
        },
    )
    model_dir = data / f"models/{RUN_ID}"
    _write_json(
        model_dir / "metadata.json",
        {
            "run_id": RUN_ID,
            "as_of": "2024-01-05",
            "candidate": "lightgbm",
            "metric": "units",
            "created_at": "2026-01-01T00:00:00Z",
            "data_input": "input.parquet",
            "sampling": {"illustrative": sampled, "fraction": 0.5},
            "folds": [
                {
                    "fold": index,
                    "train_start": "2023-01-01",
                    "test_end": f"2024-01-0{index}",
                }
                for index in range(1, 5)
            ],
            "warnings": [],
        },
    )
    _write_json(model_dir / "params.json", {"sampling": {"illustrative": sampled}})
    (model_dir / "feature_importance.csv").write_text(
        "feature,importance\npromo_type,60\nroll_std_56,40\n",
        encoding="utf-8",
    )
    _write_json(
        data / f"evaluations/{RUN_ID}.json",
        {
            "splits": [
                {
                    "fold": index,
                    "metrics": {"wape": wape, "mase": 0.5, "mae": 1.0, "rmse": 2.0},
                    "baseline": {"wape": 0.9, "mase": 1.0, "mae": 2.0, "rmse": 3.0},
                    "coverage": 0.8,
                }
                for index in range(1, 5)
            ],
            "rows": [
                {
                    "разбиение": f"fold {index} / Область=Тест",
                    "метрика": "wape",
                    "значение": wape,
                    "Δ к baseline": -0.2,
                    "покрытие 80%": 0.8,
                }
                for index in range(1, 5)
            ],
        },
    )
    _write_json(
        data / f"audits/{RUN_ID}_leakage.json",
        {
            "status": audit_status,
            "blocking_checks": ["post-hoc"] if audit_status == "FAIL" else [],
            "checks": {
                "group-overlap": {"status": "PASS"},
                "point-in-time": {
                    "status": "PASS",
                    "unconfirmed_post_hoc": ["Остаточный срок годности"],
                },
                "post-hoc": {
                    "status": "PASS",
                    "features": [],
                    "confirmed": ["promo_type"],
                    "unconfirmed_post_hoc": [],
                    "excluded_features": ["Остаточный срок годности"],
                    "errors": [],
                },
            },
        },
    )
    forecast_dir = data / f"forecasts/{RUN_ID}"
    forecast_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        forecast_dir / "reconciliation_check.json",
        {
            "status": "PASS",
            "method": "top_down_proportional",
            "tolerance": 0.005,
            "max_relative_deviation": {"Прогноз шт": 0.0, "Прогноз сумма": 0.001},
            "violations": [],
        },
    )
    if forecast:
        future = pd.date_range("2024-01-06", periods=3, freq="D")
        pd.DataFrame(
            {
                "Дата": future,
                "Прогноз шт": [15.0, 16.0, 17.0],
                "Нижняя граница 80%": [14.0, 15.0, 16.0],
                "Верхняя граница 80%": [16.0, 17.0, 18.0],
            }
        ).to_parquet(forecast_dir / "forecast_6w.parquet", index=False)
        _write_json(
            forecast_dir / "forecast_6w_metadata.json",
            {
                "run_id": RUN_ID,
                "status": "draft",
                "file": f"data/forecasts/{RUN_ID}/forecast_6w.parquet",
                "history_window_days": 120,
                "warnings": ["Прогноз не является планом продаж"],
            },
        )
    if manifest:
        _write_json(
            data / f"manifests/{RUN_ID}.json",
            {
                "run_id": RUN_ID,
                "flow_run_id": "flow12345678",
                "started_at": "2026-01-01T00:00:00Z",
                "acceptance_status": "PASS",
                "python": "3.14.6",
                "platform": "test",
                "pip_freeze": ["pandas==2.2"],
                "hashes": {
                    "src_sha256": "a" * 64,
                    "cleaned_sha256": "b" * 64,
                    "config_sha256": "d" * 64,
                    "env_lock_sha256": "e" * 64,
                    "code_git_hash": "f" * 40,
                },
            },
        )


def _prepare_registry(root: Path) -> Path:
    """Создаёт реестр с одним запуском и артефактом для dashboard."""
    path = root / "data" / "registry.sqlite"
    with closing(sqlite3.connect(path)) as connection:
        for statement in registry.SCHEMA:
            connection.execute(statement)
        connection.execute(
            """
            INSERT INTO runs (
                run_id, started_at, finished_at, status, days_available,
                rows_used, sampled_flag, acceptance_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (RUN_ID, "2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "completed", 600, 100, 0, "PASS"),
        )
        connection.execute(
            "INSERT INTO artifacts (run_id, kind, path, sha256, bytes) VALUES (?, ?, ?, ?, ?)",
            (RUN_ID, "forecast", f"data/forecasts/{RUN_ID}/forecast_6w.parquet", "a" * 64, 10),
        )
        connection.execute(
            "INSERT INTO decisions (run_id, decision, decided_by, decided_at, basis) VALUES (?, ?, ?, ?, ?)",
            (RUN_ID, "approve", "analyst", "2026-01-02T00:00:00Z", "manual review"),
        )
        connection.execute(
            "INSERT INTO metrics (run_id, metric, value, segment, fold) VALUES (?, ?, ?, ?, ?)",
            (RUN_ID, "wape", 0.2, "overall", None),
        )
        connection.commit()
    return path


class ReportTests(unittest.TestCase):
    """Проверяет self-contained отчёт, статусы и честные пометки."""

    def test_actual_forecast_comparison_uses_nonpromo_fact_after_as_of(self) -> None:
        """Сравнение берёт non-promo факт после среза и не ждёт конца прогноза."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            data = root / "data"
            dates = pd.date_range("2024-01-01", "2024-01-08", freq="D")
            fact = pd.DataFrame(
                {
                    "Дата": [*dates, pd.Timestamp("2024-01-07")],
                    "Отгружено шт": [10, 10, 10, 10, 10, 20, 10, 5, 100],
                    "Вид операции (промо)": [""] * 8 + ["Акция"],
                }
            )
            fact.to_parquet(data / "cleaned_fact.parquet", index=False)
            paths = {"cleaned_fact": "data/cleaned_fact.parquet"}
            metadata = {"metric": "units", "as_of": "2024-01-05"}
            forecast_meta = {
                "file": f"data/forecasts/{RUN_ID}/forecast_6w.parquet",
                "as_of": "2024-01-05",
                "promo_scenario": "none",
                "history_window_days": 120,
            }
            with patch("storage.data_root", return_value=root):
                prepared = report._actual_forecast_data(paths, metadata, forecast_meta)
                comparison = report._actual_forecast_comparison(prepared)

        self.assertIsNotNone(prepared)
        self.assertEqual(prepared["history"].index.max(), pd.Timestamp("2024-01-05"))
        self.assertEqual(prepared["actual_future"].index.max(), pd.Timestamp("2024-01-08"))
        self.assertTrue(prepared["promo_filtered"])
        self.assertTrue(comparison["available"])
        self.assertEqual(comparison["actual_label"], "Факт non-promo")
        self.assertEqual(comparison["actual"], "35")
        self.assertEqual(comparison["forecast"], "48")
        self.assertEqual(comparison["wape"], "65.7%")
        self.assertEqual(comparison["bias"], "37.1%")

    def test_dashboard_shows_nonpromo_comparison_kpis(self) -> None:
        """HTML-дашборд показывает KPI сравнения с non-promo фактом."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            _prepare_registry(root)
            data = root / "data"
            dates = pd.date_range("2024-01-01", "2024-01-08", freq="D")
            pd.DataFrame(
                {
                    "Дата": [*dates, pd.Timestamp("2024-01-07")],
                    "Отгружено шт": [10, 10, 10, 10, 10, 20, 10, 5, 100],
                    "Вид операции (промо)": [""] * 8 + ["Акция"],
                }
            ).to_parquet(data / "cleaned_fact.parquet", index=False)
            _write_json(
                data / f"forecasts/{RUN_ID}/forecast_6w_metadata.json",
                {
                    "run_id": RUN_ID,
                    "status": "draft",
                    "as_of": "2024-01-05",
                    "promo_scenario": "none",
                    "file": f"data/forecasts/{RUN_ID}/forecast_6w.parquet",
                    "history_window_days": 120,
                },
            )
            with (
                patch("storage.data_root", return_value=root),
                patch("src.report._plotly_js", return_value=PLOTLY_STUB),
            ):
                result = report.generate_static_dashboard(
                    "configs/model.yaml", run_id=RUN_ID
                )
            html = (root / result["html"]).read_text(encoding="utf-8")
        self.assertIn("Сравнение с фактом после среза", html)
        self.assertIn("Факт non-promo", html)
        self.assertIn("65.7%", html)
        self.assertIn("37.1%", html)

    def test_report_is_self_contained_and_passes_clean_run(self) -> None:
        """Чистый запуск даёт PASS, inline Plotly и оба файла отчёта."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            with (
                patch("storage.data_root", return_value=root),
                patch("src.report._plotly_js", return_value=PLOTLY_STUB),
            ):
                result = report.generate_report(RUN_ID, "configs/model.yaml")
            markdown = (root / result["markdown"]).read_text(encoding="utf-8")
            html = (root / result["html"]).read_text(encoding="utf-8")
        self.assertEqual(result["acceptance_status"], "PASS")
        self.assertTrue(result["charts"]["actual_vs_forecast"])
        self.assertTrue(result["charts"]["segments"])
        self.assertTrue(result["charts"]["coverage"])
        self.assertFalse(result["charts"]["weekly_comparison"])
        self.assertIn("Приёмка", markdown)
        self.assertIn("**PASS**", markdown)
        self.assertIn("Пройдено (PASS)", markdown)
        self.assertIn("шт (units)", markdown)
        self.assertIn("Данные на момент прогноза", markdown)
        self.assertIn("Сверху вниз, пропорционально", markdown)
        self.assertIn(report.UNVERIFIED, markdown)
        self.assertNotIn("**FAIL**", markdown)
        self.assertIn("chart-actual-forecast", html)
        self.assertIn("chart-segments", html)
        self.assertIn("chart-coverage", html)
        self.assertIn(PLOTLY_STUB, html)
        self.assertNotIn("<script src", html)
        self.assertNotIn("http://", html)

    def test_failed_audit_and_sampling_make_report_fail(self) -> None:
        """Аудит FAIL и иллюстративная выборка дают FAIL с причинами."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root, sampled=True, wape=0.50, audit_status="FAIL")
            with (
                patch("storage.data_root", return_value=root),
                patch("src.report._plotly_js", return_value=PLOTLY_STUB),
            ):
                result = report.generate_report(RUN_ID, "configs/model.yaml")
            markdown = (root / result["markdown"]).read_text(encoding="utf-8")
        self.assertEqual(result["acceptance_status"], "FAIL")
        self.assertTrue(any("WAPE" in reason for reason in result["acceptance_reasons"]))
        self.assertTrue(any("выборка" in reason for reason in result["acceptance_reasons"]))
        self.assertTrue(any("аудит" in reason for reason in result["acceptance_reasons"]))
        self.assertIn(report.ILLUSTRATIVE, markdown)

    def test_missing_forecast_is_pending(self) -> None:
        """Без прогноза отчёт получает PENDING, а не ложный PASS."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root, forecast=False)
            with (
                patch("storage.data_root", return_value=root),
                patch("src.report._plotly_js", return_value=PLOTLY_STUB),
            ):
                result = report.generate_report(RUN_ID, "configs/model.yaml")
            markdown = (root / result["markdown"]).read_text(encoding="utf-8")
        self.assertEqual(result["acceptance_status"], "PENDING")
        self.assertIn("**PENDING**", markdown)
        self.assertTrue(any("прогноз" in reason for reason in result["acceptance_reasons"]))

    def test_static_dashboard_is_self_contained(self) -> None:
        """Статический dashboard собирает шесть разделов и inline-графики."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            _prepare_registry(root)
            data = root / "data"
            _write_json(
                data / f"evaluations/{RUN_ID}_ets.json",
                {
                    "metric": "units",
                    "as_of": "2024-01-05",
                    "totals": [
                        {
                            "неделя": 1,
                            "week_start": "2024-01-06",
                            "week_end": "2024-01-08",
                            "forecast": 40.0,
                            "series": 1,
                        }
                    ],
                },
            )
            with (
                patch("storage.data_root", return_value=root),
                patch("src.report._plotly_js", return_value=PLOTLY_STUB),
            ):
                result = report.generate_static_dashboard(
                    "configs/model.yaml", run_id=RUN_ID
                )
            html = (root / result["html"]).read_text(encoding="utf-8")
        self.assertEqual(result["runs"], 1)
        self.assertTrue(all(result["charts"].values()))
        for section in (
            "1. Реестр",
            "2. Метрики",
            "3. Прогноз",
            "4. Аудит",
            "5. Данные",
            "6. Манифест",
        ):
            self.assertIn(section, html)
        self.assertIn(RUN_ID, html)
        self.assertIn("a" * 64, html)
        self.assertIn("promo_type", html)
        self.assertIn("Остаточный срок годности", html)
        self.assertIn("1.000e-03", html)
        self.assertIn("Строк оставлено", html)
        for section in (
            "Покрытие интервалов",
            "Метрики реестра",
            "Ограничения",
            "Открытые вопросы",
            "Путь к манифесту",
            "Содержимое манифеста",
        ):
            self.assertIn(section, html)
        self.assertIn("flow12345678", html)
        for chart in (
            "chart-actual-forecast",
            "chart-weekly-comparison",
            "chart-folds",
            "chart-segments",
            "chart-importance",
            "chart-coverage",
        ):
            self.assertIn(chart, html)
        self.assertIn("ETS, недельные итоги", html)
        self.assertIn(PLOTLY_STUB, html)
        self.assertNotIn("<script src", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)

    def test_dashboard_context_is_public_and_reusable(self) -> None:
        """Публичный контекст дашборда отдаёт все разделы для HTML и GUI."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            _prepare_registry(root)
            with patch("storage.data_root", return_value=root):
                context = report.build_dashboard_context(
                    "configs/model.yaml", run_id=RUN_ID
                )
        self.assertEqual(context["selected"], RUN_ID)
        self.assertEqual(context["run"]["run_id"], RUN_ID)
        for key in (
            "runs",
            "folds",
            "overall",
            "segments",
            "forecast",
            "audit",
            "post_hoc",
            "feature_importance",
            "coverage",
            "reconciliation",
            "data_quality",
            "exclusions",
            "history",
            "hashes",
            "environment",
            "manifest",
            "manifest_path",
            "limitations",
            "questions",
            "wape_causes",
            "artifacts",
            "decisions",
            "metrics",
        ):
            self.assertIn(key, context)
        self.assertEqual(context["acceptance"]["status"], "PASS")
        self.assertEqual(context["metrics"][0]["metric"], "wape")
        self.assertEqual(context["coverage"]["overall"], "80.0%")

    def test_dashboard_context_includes_charts_on_request(self) -> None:
        """Контекст HTML-дашборда отдаёт все шесть inline-графиков."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            _prepare_registry(root)
            data = root / "data"
            _write_json(
                data / f"evaluations/{RUN_ID}_ets.json",
                {
                    "metric": "units",
                    "as_of": "2024-01-05",
                    "totals": [
                        {
                            "неделя": 1,
                            "week_start": "2024-01-06",
                            "week_end": "2024-01-08",
                            "forecast": 40.0,
                            "series": 1,
                        }
                    ],
                },
            )
            with (
                patch("storage.data_root", return_value=root),
                patch("src.report._plotly_js", return_value=PLOTLY_STUB),
            ):
                context = report.build_dashboard_context(
                    "configs/model.yaml",
                    run_id=RUN_ID,
                    include_charts=True,
                )
        charts = context["charts"]
        self.assertTrue(charts["has_charts"])
        for key in (
            "actual_vs_forecast",
            "weekly_comparison",
            "folds",
            "segments",
            "importance",
            "coverage",
        ):
            self.assertIn(key, charts)
            self.assertTrue(charts[key])

    def test_dashboard_context_does_not_require_jinja2(self) -> None:
        """Контекст GUI-дашборда собирается без установленного jinja2."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            _prepare_registry(root)
            with (
                patch("storage.data_root", return_value=root),
                patch.dict(sys.modules, {"jinja2": None}),
            ):
                context = report.build_dashboard_context(
                    "configs/model.yaml", run_id=RUN_ID
                )
        self.assertEqual(context["selected"], RUN_ID)
        self.assertEqual(context["acceptance"]["status"], "PASS")

    def test_forecast_context_contains_ets_weekly_rows(self) -> None:
        """Контекст прогноза включает ETS-суммы по тем же неделям."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            _prepare_registry(root)
            data = root / "data"
            _write_json(
                data / f"evaluations/{RUN_ID}_ets.json",
                {
                    "metric": "units",
                    "as_of": "2024-01-05",
                    "totals": [
                        {
                            "неделя": 1,
                            "week_start": "2024-01-06",
                            "week_end": "2024-01-08",
                            "forecast": 40.0,
                            "series": 1,
                        }
                    ],
                },
            )
            with patch("storage.data_root", return_value=root):
                context = report.build_dashboard_context(
                    "configs/model.yaml", run_id=RUN_ID
                )
        forecast = context["forecast"]
        self.assertEqual(forecast["ets_total"], "40")
        self.assertEqual(len(forecast["ets_weekly"]), 1)
        row = forecast["ets_weekly"][0]
        self.assertEqual(row["lgbm"], "48")
        self.assertEqual(row["ets"], "40")

    def test_forecast_context_uses_ensemble_weekly_totals(self) -> None:
        """Контекст прогноза показывает итог ансамбля и LightGBM до бленда."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            _prepare_registry(root)
            data = root / "data"
            _write_json(
                data / f"evaluations/{RUN_ID}_ets.json",
                {
                    "metric": "units",
                    "as_of": "2024-01-05",
                    "totals": [
                        {
                            "неделя": 1,
                            "week_start": "2024-01-06",
                            "week_end": "2024-01-08",
                            "forecast": 40.0,
                            "series": 1,
                        }
                    ],
                },
            )
            _write_json(
                data / f"forecasts/{RUN_ID}/forecast_6w_metadata.json",
                {
                    "run_id": RUN_ID,
                    "status": "draft",
                    "file": f"data/forecasts/{RUN_ID}/forecast_6w.parquet",
                    "history_window_days": 120,
                    "warnings": [],
                    "ensemble": {
                        "enabled": True,
                        "weight": 0.362,
                        "weight_mode": "validation",
                        "weekly": [
                            {
                                "week_end": "2024-01-08",
                                "lgbm": 52.0,
                                "ets": 40.0,
                                "ensemble": 50.0,
                            }
                        ],
                    },
                },
            )
            with patch("storage.data_root", return_value=root):
                context = report.build_dashboard_context(
                    "configs/model.yaml", run_id=RUN_ID
                )
        forecast = context["forecast"]
        self.assertTrue(forecast["ensemble_enabled"])
        self.assertEqual(forecast["ensemble_weight"], "0.362")
        row = forecast["ets_weekly"][0]
        self.assertEqual(row["lgbm"], "52")
        self.assertEqual(row["ets"], "40")
        self.assertEqual(row["ensemble"], "50")

    def test_forecast_context_skips_mismatched_ets_metric(self) -> None:
        """ETS с другой метрикой не попадает в сравнение прогноза."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            _prepare_registry(root)
            data = root / "data"
            _write_json(
                data / f"evaluations/{RUN_ID}_ets.json",
                {"metric": "kg", "as_of": "2024-01-05", "totals": []},
            )
            with patch("storage.data_root", return_value=root):
                context = report.build_dashboard_context(
                    "configs/model.yaml", run_id=RUN_ID
                )
        self.assertEqual(context["forecast"]["ets_weekly"], [])
        self.assertIn("метрики", context["forecast"]["ets_reason"])

    def test_render_without_jinja2_reports_install_hint(self) -> None:
        """Рендер без jinja2 даёт понятную подсказку вместо ImportError."""
        with patch.dict(sys.modules, {"jinja2": None}):
            with self.assertRaisesRegex(ValueError, "pip install jinja2"):
                report._render({})

    def test_dashboard_context_rejects_unknown_run_id(self) -> None:
        """Явный run_id вне реестра не подменяется старым запуском."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            _prepare_registry(root)
            with patch("storage.data_root", return_value=root):
                with self.assertRaises(ValueError) as raised:
                    report.build_dashboard_context(
                        "configs/model.yaml", run_id="missing123456"
                    )
        self.assertIn("отсутствует в реестре", str(raised.exception))

    def test_resolve_run_keeps_latest_fallback_only_without_explicit_id(self) -> None:
        """Пустой run_id выбирает latest реестра, явный отсутствующий — ошибка."""
        runs = [{"run_id": "aaaa"}, {"run_id": "bbbb"}]
        self.assertEqual(dashboard_data.resolve_run(runs), "aaaa")
        self.assertEqual(dashboard_data.resolve_run(runs, "bbbb"), "bbbb")
        with self.assertRaises(ValueError):
            dashboard_data.resolve_run(runs, "cccc")

    def test_registry_read_does_not_create_database(self) -> None:
        """Чтение отсутствующего реестра не создаёт SQLite-файл."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("storage.data_root", return_value=root):
                self.assertEqual(dashboard_data.read_runs({}), [])
            self.assertFalse((root / "data" / "registry.sqlite").exists())

    def test_missing_manifest_fails_acceptance(self) -> None:
        """Отсутствие манифеста реестра явно помечается и даёт FAIL."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root, manifest=False)
            with (
                patch("storage.data_root", return_value=root),
                patch("src.report._plotly_js", return_value=PLOTLY_STUB),
            ):
                result = report.generate_report(RUN_ID, "configs/model.yaml")
            markdown = (root / result["markdown"]).read_text(encoding="utf-8")
        self.assertEqual(result["acceptance_status"], "FAIL")
        self.assertTrue(any("манифест" in reason for reason in result["acceptance_reasons"]))
        self.assertIn("Манифест реестра", markdown)
        self.assertIn(report.UNVERIFIED, markdown)


if __name__ == "__main__":
    unittest.main()
