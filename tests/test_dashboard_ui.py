from __future__ import annotations

"""Дымовые проверки страниц Streamlit-панели без записи данных."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_report import _prepare_registry, _prepare_run

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "src" / "dashboard.py"


class DashboardUiTests(unittest.TestCase):
    """Проверяет, что новые страницы и детали аудита открываются без ошибок."""

    def test_pages_render_new_data_views(self) -> None:
        """Метрики, аудит и качество данных доступны в панели."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare_run(root)
            _prepare_registry(root)
            with patch("storage.data_root", return_value=root):
                app = AppTest.from_file(
                    str(DASHBOARD), default_timeout=30
                ).run()
                self.assertEqual([item.value for item in app.exception], [])
                pages = {
                    "Метрики и фолды": (
                        "2. Метрики",
                        (
                            "Важность признаков",
                            "promo_type",
                            "Покрытие интервалов",
                            "Метрики реестра",
                        ),
                    ),
                    "Аудит и история": (
                        "4. Аудит",
                        ("Post-hoc признаки", "Согласование иерархии"),
                    ),
                    "Данные и качество": (
                        "5. Данные",
                        (
                            "Паспорт источника",
                            "Исключённые строки",
                            "Ограничения",
                            "Открытые вопросы",
                        ),
                    ),
                    "Манифест и хеши": (
                        "6. Манифест",
                        ("Путь к манифесту", "Содержимое манифеста"),
                    ),
                }
                for page, (header, expected) in pages.items():
                    app.radio[0].set_value(page).run()
                    self.assertEqual([item.value for item in app.exception], [])
                    self.assertTrue(
                        any(header in item.value for item in app.header),
                        header,
                    )
                    rendered = " ".join(
                        item.value.to_string() for item in app.dataframe
                    )
                    subheaders = {item.value for item in app.subheader}
                    for value in expected:
                        self.assertTrue(
                            value in rendered or value in subheaders,
                            f"{page}: {value}",
                        )


if __name__ == "__main__":
    unittest.main()
