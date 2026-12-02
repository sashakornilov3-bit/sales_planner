from __future__ import annotations

"""Проверки отсутствия генераторов данных и наличия SHA-256 в журнале ingest."""

import ast
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
FORBIDDEN = re.compile(
    r"\bnp\.random\b|\bnumpy\.random\b|\brandom\b|\bmake_\w+"
    r"|\bсинтети\w*|\bsynthetic\w*",
    re.IGNORECASE,
)
HASH_KEYS = {
    "source_sha256",
    "cleaned_sha256",
    "excluded_sha256",
    "sha256",
    "inputs",
    "outputs",
}


def _call_name(node: ast.Call) -> str:
    """Возвращает имя вызываемой функции без аргументов."""
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _assigned_name(node: ast.stmt) -> str | None:
    """Возвращает имя единственной цели простого присваивания."""
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return None
    target = node.targets[0]
    return target.id if isinstance(target, ast.Name) else None


class TestNoSynthetic(unittest.TestCase):
    """Проверяет исходники src/ и контракт хеширования ingest."""

    def test_src_has_no_data_generators(self) -> None:
        files = sorted(SRC.glob("**/*.py"))
        self.assertTrue(files, "каталог src/ не содержит Python-модулей")
        for path in files:
            text = path.read_text(encoding="utf-8")
            match = FORBIDDEN.search(text)
            self.assertIsNone(
                match,
                f"{path.relative_to(ROOT)} содержит запрещённый генератор: {match.group(0) if match else ''}",
            )

    def test_src_has_no_np_random_make_or_synthetic(self) -> None:
        """Точечно проверяет grep-контракт: np.random, make_, synthetic."""
        markers = ("np.random", "make_", "synthetic")
        for path in sorted(SRC.glob("**/*.py")):
            text = path.read_text(encoding="utf-8").lower()
            for marker in markers:
                self.assertNotIn(
                    marker,
                    text,
                    f"{path.relative_to(ROOT)} содержит запрещённый маркер: {marker}",
                )

    def test_run_ingest_logs_sha256_for_each_input(self) -> None:
        source = (SRC / "ingest.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        run = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "run_ingest"
        )
        hash_calls = [
            node
            for node in ast.walk(run)
            if isinstance(node, ast.Call) and _call_name(node) == "_hash_file"
        ]
        self.assertGreaterEqual(
            len(hash_calls),
            3,
            "run_ingest должен хешировать источник и оба Parquet-выхода",
        )
        strings = {
            node.value
            for node in ast.walk(run)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        self.assertTrue(HASH_KEYS <= strings, f"отсутствуют ключи: {sorted(HASH_KEYS - strings)}")

        names = [_assigned_name(node) for node in run.body]
        source_hash_index = names.index("source_sha256")
        source_read_index = names.index("frame")
        self.assertLess(
            source_hash_index,
            source_read_index,
            "SHA-256 источника должен считаться до чтения выгрузки",
        )

    def test_ingest_log_entries_have_sha256(self) -> None:
        log_path = ROOT / "data" / "ingest_log.json"
        if not log_path.exists():
            self.skipTest("журнал ingest создаётся только после прогона на реальном XLSX/Parquet")
        payload = json.loads(log_path.read_text(encoding="utf-8"))
        entries = payload.get("inputs", []) + payload.get("outputs", [])
        self.assertTrue(entries, "журнал ingest не содержит входов и выходов")
        for entry in entries:
            self.assertRegex(
                str(entry.get("sha256", "")),
                r"^[0-9a-f]{64}$",
                f"отсутствует корректный SHA-256 для {entry.get('path')}",
            )


if __name__ == "__main__":
    unittest.main()
