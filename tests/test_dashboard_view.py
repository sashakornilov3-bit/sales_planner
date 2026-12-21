from __future__ import annotations

"""Тесты общих представлений дашборда."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import dashboard_view


class DashboardViewTests(unittest.TestCase):
    """Проверяет статусы, KPI и вспомогательные функции таблиц."""

    def test_status_label_keeps_raw_token(self) -> None:
        """Пользовательская подпись сохраняет технический статус."""
        self.assertEqual(dashboard_view.status_label("PASS"), "Пройдено (PASS)")
        self.assertEqual(dashboard_view.status_label("fail"), "Не пройдено (FAIL)")
        self.assertEqual(
            dashboard_view.status_label("[НЕ ПРОВЕРЕНО]"),
            "Не проверено",
        )
        self.assertEqual(dashboard_view.status_label("custom"), "custom")

    def test_status_tone_covers_registry_values(self) -> None:
        """Тон статуса различает успех, ошибку и ожидание."""
        self.assertEqual(dashboard_view.status_tone("completed"), "pass")
        self.assertEqual(dashboard_view.status_tone("blocked"), "fail")
        self.assertEqual(dashboard_view.status_tone("trained"), "pending")
        self.assertEqual(dashboard_view.status_tone(""), "unknown")

    def test_metric_label_and_unit(self) -> None:
        """Метрики получают русские подписи и единицы."""
        self.assertEqual(dashboard_view.metric_label("units"), "шт")
        self.assertEqual(dashboard_view.metric_label("custom"), "custom")
        self.assertEqual(dashboard_view.metric_unit("amount"), "сумма без НДС")

    def test_parameter_labels_round_trip(self) -> None:
        """Параметры получают русские подписи и возвращаются к токенам."""
        self.assertEqual(
            dashboard_view.parameter_label("horizon", "6w"), "6 недель"
        )
        self.assertEqual(
            dashboard_view.parameter_display("ml_check", "point-in-time"),
            "Данные на момент прогноза (point-in-time)",
        )
        self.assertEqual(
            dashboard_view.parameter_csv("level", "sku,client"),
            "Номенклатура, Клиент",
        )
        for value in ("6w", "6 недель", "6 недель (6w)"):
            self.assertEqual(
                dashboard_view.canonical_parameter("horizon", value), "6w"
            )
        self.assertEqual(
            dashboard_view.canonical_csv(
                "ml_level", "Номенклатура, Клиент, Адрес доставки"
            ),
            "sku,client,delivery_point",
        )
        self.assertEqual(
            dashboard_view.canonical_parameter("check", "Неизвестно"),
            "Неизвестно",
        )

    def test_run_option_label_includes_date_and_acceptance(self) -> None:
        """Подпись запуска показывает идентификатор, дату и приёмку."""
        label = dashboard_view.run_option_label(
            {
                "run_id": "abc123",
                "started": "2026-01-05T10:00:00",
                "acceptance": "PASS",
            }
        )
        self.assertEqual(label, "abc123 · 2026-01-05 · Пройдено (PASS)")

    def test_summary_kpis_marks_coverage_below_target(self) -> None:
        """Покрытие ниже цели получает тревожный тон."""
        kpis = dashboard_view.summary_kpis(
            {
                "run": {"as_of": "2026-01-02", "sampled": True},
                "acceptance": {"status": "FAIL"},
                "overall": {"lightgbm": {"wape_display": "12.5%"}},
                "coverage": {
                    "overall": "70.0%",
                    "overall_raw": 0.70,
                    "target": "80.0%",
                    "target_raw": 0.80,
                },
            }
        )
        by_label = {item["label"]: item for item in kpis}
        self.assertEqual(by_label["Приёмка"]["tone"], "fail")
        self.assertEqual(by_label["Покрытие 80%"]["tone"], "fail")
        self.assertEqual(by_label["Выборка"]["value"], "Иллюстративная")

    def test_bar_width_clamps_and_handles_bad_values(self) -> None:
        """Ширина полосы не выходит за 0–100%."""
        self.assertEqual(dashboard_view.bar_width(0.5), 50.0)
        self.assertEqual(dashboard_view.bar_width(2.0), 100.0)
        self.assertEqual(dashboard_view.bar_width(-1.0), 0.0)
        self.assertEqual(dashboard_view.bar_width("bad"), 0.0)

    def test_sort_rows_orders_numbers_and_text(self) -> None:
        """Числовые значения сортируются как числа, текст — как текст."""
        rows = [
            {"name": "b", "value": "10"},
            {"name": "a", "value": "2"},
            {"name": "c", "value": "н/д"},
        ]
        ordered = dashboard_view.sort_rows(rows, "value")
        self.assertEqual([row["value"] for row in ordered], ["2", "10", "н/д"])
        reversed_rows = dashboard_view.sort_rows(rows, "value", reverse=True)
        self.assertEqual(reversed_rows[0]["value"], "н/д")

    def test_number_value_parses_display_formats(self) -> None:
        """Числа распознаются с пробелами, запятой и процентом."""
        self.assertEqual(dashboard_view.number_value("1 234,5%"), 1234.5)
        self.assertEqual(dashboard_view.number_value(0.8), 0.8)
        self.assertIsNone(dashboard_view.number_value("н/д"))
        self.assertIsNone(dashboard_view.number_value(None))

    def test_forecast_ets_chart_builds_weekly_rows(self) -> None:
        """Диаграмма ETS строится по недельным итогам."""
        chart = dashboard_view.forecast_ets_chart(
            {
                "ets_weekly": [
                    {"week": 1, "week_end": "2024-01-08", "ets": "40"},
                    {"week": 2, "week_end": "2024-01-15", "ets": "50"},
                ]
            }
        )
        self.assertEqual(chart["title"], "ETS, недельные итоги")
        self.assertEqual(chart["rows"][1]["label"], "2024-01-15")
        self.assertEqual(chart["rows"][1]["width"], 100.0)

    def test_forecast_ets_chart_shows_ensemble_and_ets(self) -> None:
        """При ансамбле диаграмма показывает итог и ETS одновременно."""
        chart = dashboard_view.forecast_ets_chart(
            {
                "ensemble_weight": "0.362",
                "ets_weekly": [
                    {
                        "week": 1,
                        "week_end": "2024-01-08",
                        "ets": "40",
                        "ensemble": "48",
                    }
                ],
            }
        )
        self.assertEqual(chart["title"], "Прогноз по неделям: ансамбль и ETS")
        self.assertIn("Вес ETS: 0.362", chart["caption"])
        row = chart["rows"][0]
        self.assertEqual(row["width"], 100.0)
        self.assertEqual(row["secondary_width"], 83.3)
        self.assertEqual(row["tone"], "neutral")
        self.assertEqual(row["secondary_tone"], "ets")

    def test_filter_rows_matches_any_value(self) -> None:
        """Фильтр ищет подстроку в любом поле и пустой запрос не меняет строки."""
        rows = [
            {"name": "Альфа", "status": "PASS"},
            {"name": "Бета", "status": "FAIL"},
        ]
        self.assertEqual(len(dashboard_view.filter_rows(rows, "")), 2)
        filtered = dashboard_view.filter_rows(rows, "fail")
        self.assertEqual([row["name"] for row in filtered], ["Бета"])

    def test_coverage_chart_marks_below_target(self) -> None:
        """Покрытие ниже цели получает тревожный тон и ширину полосы."""
        chart = dashboard_view.coverage_chart(
            {
                "target": "80.0%",
                "by_fold": [
                    {"fold": 1, "value": "70.0%", "raw": 0.7},
                    {"fold": 2, "value": "90.0%", "raw": 0.9},
                ],
                "overall": "80.0%",
            }
        )
        self.assertEqual(chart["target"], 80.0)
        self.assertEqual(chart["rows"][0]["tone"], "fail")
        self.assertEqual(chart["rows"][0]["width"], 70.0)
        self.assertEqual(chart["rows"][1]["tone"], "pass")

    def test_importance_chart_scales_to_maximum(self) -> None:
        """Самая важная возможность получает полную ширину полосы."""
        chart = dashboard_view.importance_chart(
            {
                "rows": [
                    {"feature": "promo", "importance": "60", "raw": 60.0},
                    {"feature": "lag", "importance": "30", "raw": 30.0},
                ]
            }
        )
        self.assertEqual(chart["rows"][0]["width"], 100.0)
        self.assertEqual(chart["rows"][1]["width"], 50.0)

    def test_registry_metric_and_limitation_rows(self) -> None:
        """Реестровые метрики и ограничения приводятся к таблицам."""
        metrics = dashboard_view.registry_metric_rows(
            [{"metric": "wape", "value": 0.2, "segment": "overall", "fold": None}]
        )
        self.assertEqual(metrics[0]["Метрика"], "wape")
        self.assertEqual(metrics[0]["Сегмент"], "overall")
        self.assertEqual(metrics[0]["Фолд"], "—")
        self.assertEqual(
            dashboard_view.limitation_rows(["мало данных"]),
            [{"Ограничение": "мало данных"}],
        )
        self.assertEqual(
            dashboard_view.question_rows(["нужен ETS"]),
            [{"Вопрос": "нужен ETS"}],
        )

    def test_column_width_and_wrap_length_are_bounded(self) -> None:
        """Ширина колонки и перенос остаются в разумных границах."""
        rows = [{"column": "x" * 100}]
        width = dashboard_view.column_width("column", rows)
        self.assertGreaterEqual(width, 90)
        self.assertLessEqual(width, 260)
        self.assertEqual(dashboard_view.wrap_length(100), 280)
        self.assertEqual(dashboard_view.wrap_length(900), 820)

    def test_wape_cause_rows_explain_high_wape(self) -> None:
        """Разбор WAPE использует нули, смещение, фолды и сегменты."""
        context = {
            "dust": {
                "zero_actual_rows": 972,
                "rows": 1587,
                "wape_total": 0.55,
                "wape_nonzero_actual": 0.494,
                "dust_share_of_forecast": 0.074,
                "bias_total": -0.237,
                "bias_nonzero_actual": -0.294,
            },
            "bias_after": {"bias": -0.68, "wape": 0.78},
            "folds": [
                {"fold": 1, "lgbm_wape_value": 0.529},
                {"fold": 4, "lgbm_wape_value": 0.629},
            ],
            "segments": {
                "rows": [
                    {
                        "label": "Область=Ростовская область",
                        "lgbm_value": 10.42,
                    }
                ]
            },
            "overall": {
                "lightgbm": {"wape": 0.544, "mase": 0.834},
                "naive": {"wape": 0.662},
            },
            "history": {"available_num": 1045, "required_num": 399},
            "run": {"warnings": ["Непрерывность 2022→2024 не подтверждена"]},
        }
        rows = dashboard_view.wape_cause_rows(context)
        self.assertEqual(len(rows), 6)
        self.assertIn("972 из 1587", rows[0]["Что видно в данных"])
        self.assertIn("61.2%", rows[0]["Что видно в данных"])
        self.assertIn("-23.7%", rows[1]["Что видно в данных"])
        self.assertIn("fold 4", rows[2]["Что видно в данных"])
        self.assertIn("Ростовская область", rows[3]["Что видно в данных"])
        self.assertIn("0.834", rows[4]["Что видно в данных"])
        self.assertIn("Непрерывность", rows[5]["Что видно в данных"])
        for row in rows:
            self.assertEqual(
                set(row),
                {"Причина", "Что видно в данных", "Почему растёт WAPE", "Что проверить"},
            )

    def test_wape_cause_rows_fallback_without_diagnostics(self) -> None:
        """Без диагностики блок объяснения остаётся информативным."""
        rows = dashboard_view.wape_cause_rows({})
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Причина"], "Автоматических причин не найдено")


if __name__ == "__main__":
    unittest.main()
