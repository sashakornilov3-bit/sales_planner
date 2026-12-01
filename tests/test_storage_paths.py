from __future__ import annotations

"""Тесты путей исходной и собранной Windows-версии."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage import data_root, is_frozen, resolve_input, resolve_writable, resource_root


class StoragePathsTests(unittest.TestCase):
    """Проверяет разделение bundle-ресурсов и каталога данных."""

    def test_resource_root_prefers_bundle_when_frozen(self) -> None:
        """В собранном приложении ресурсы читаются из _MEIPASS."""
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(sys, "_MEIPASS", folder, create=True), patch(
                "storage.is_frozen", return_value=True
            ):
                self.assertEqual(resource_root(), Path(folder).resolve())

    def test_data_root_uses_localappdata_when_frozen(self) -> None:
        """В собранном приложении данные пишутся в LOCALAPPDATA."""
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {"LOCALAPPDATA": folder}), patch(
                "storage.is_frozen", return_value=True
            ):
                self.assertEqual(data_root(), Path(folder) / "SalesPlanner")

    def test_resolve_writable_blocks_escape(self) -> None:
        """Относительный путь не может выйти за каталог данных."""
        with self.assertRaises(ValueError):
            resolve_writable("../outside.txt")

    def test_resolve_input_accepts_absolute_path(self) -> None:
        """Абсолютный путь пользователя разрешён только для чтения."""
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "sales.csv"
            source.write_text("header\nvalue\n", encoding="utf-8")
            self.assertEqual(resolve_input(str(source)), source.resolve())

    def test_is_frozen_false_for_source_run(self) -> None:
        """При запуске из исходников приложение не считается собранным."""
        self.assertFalse(is_frozen())
