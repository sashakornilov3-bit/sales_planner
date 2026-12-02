from __future__ import annotations

"""Полный E2E-прогон flow на реальном файле и фиксация ACCEPTANCE.md."""

import hashlib
import json
import os
import re
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.flow import ml_demo


E2E_ENABLED = os.environ.get("ML_E2E") == "1"
E2E_ROOT = "data/e2e"
CONFIG_NAME = "model_e2e.yaml"
SOURCE = Path(os.environ.get("ML_E2E_SRC", str(ROOT / "data" / "cleaned_fact.parquet")))
ACCEPTANCE = ROOT / "ACCEPTANCE.md"
FORBIDDEN = ("np.random", "make_", "synthetic")
HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256(path: Path) -> str:
    """Считает SHA-256 файла потоком."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    """Пишет JSON-фикстуру для проверки."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _prepare_config() -> str:
    """Создаёт E2E-конфигурацию без post-hoc признаков.

    Пути оставлены рабочими: ``run_ingest`` читает ``configs/model.yaml`` и не
    принимает отдельный путь конфигурации, поэтому изоляция каталогов на уровне
    E2E-конфига невозможна без изменения контракта ingest.
    """
    source = ROOT / "configs" / "model.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["features"]["post_hoc"]["enabled"] = False
    config["features"]["post_hoc"]["unit_price"] = False
    target = ROOT / "configs" / CONFIG_NAME
    target.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return f"configs/{CONFIG_NAME}"


def _read_json(path: Path) -> dict[str, Any]:
    """Читает JSON-словарь."""
    return json.loads(path.read_text(encoding="utf-8"))


def _src_is_clean() -> bool:
    """Проверяет отсутствие генераторов данных в src/."""
    for path in (ROOT / "src").glob("**/*.py"):
        text = path.read_text(encoding="utf-8").lower()
        if any(token in text for token in FORBIDDEN):
            return False
    return True


def _check(
    name: str,
    passed: bool,
    actual: Any,
    target: Any,
    reason: str,
) -> dict[str, Any]:
    """Формирует строку приёмки и причину блокировки."""
    return {
        "name": name,
        "passed": bool(passed),
        "actual": str(actual),
        "target": str(target),
        "reason": "" if passed else reason,
    }


def _collect_checks(
    result: dict[str, Any],
    config_path: str,
    paths: dict[str, Any],
) -> list[dict[str, Any]]:
    """Проверяет все пороги E2E по фактическим артефактам."""
    run_id = str(result["run_id"])
    manifest_path = ROOT / paths["manifests"] / f"{run_id}.json"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
    hashes = manifest.get("hashes", {})
    artifacts = {
        str(item.get("kind")): str(item.get("sha256"))
        for item in manifest.get("artifacts", [])
        if isinstance(item, dict)
    }
    source_hash = _sha256(SOURCE)
    cleaned_path = ROOT / paths["cleaned_fact"]
    excluded_path = ROOT / paths["excluded_rows"]
    config_hash = _sha256(ROOT / config_path)
    hash_ok = (
        hashes.get("src_sha256") == source_hash
        and hashes.get("cleaned_sha256") == _sha256(cleaned_path)
        and hashes.get("config_sha256") == config_hash
        and artifacts.get("excluded_rows") == _sha256(excluded_path)
        and bool(HASH_RE.match(str(hashes.get("env_lock_sha256", ""))))
        and bool(HASH_RE.match(str(hashes.get("code_sha256", ""))))
    )
    evaluation = _read_json(ROOT / paths["evaluations"] / f"{run_id}.json")
    ets = _read_json(ROOT / paths["evaluations"] / f"{run_id}_ets.json")
    lgbm_metrics = [
        item.get("metrics", {})
        for item in evaluation.get("splits", [])
        if isinstance(item.get("metrics"), dict) and item["metrics"]
    ]
    ets_metrics = [
        item.get("metrics", {})
        for item in ets.get("folds", [])
        if isinstance(item.get("metrics"), dict) and item["metrics"]
    ]
    reports = ROOT / paths["reports"]
    forecast = pd.read_parquet(ROOT / paths["forecasts"] / run_id / "forecast_6w.parquet")
    forecast_meta = _read_json(
        ROOT / paths["forecasts"] / run_id / "forecast_6w_metadata.json"
    )
    reconciliation = _read_json(
        ROOT / paths["forecasts"] / run_id / "reconciliation_check.json"
    )
    deviations = reconciliation.get("max_relative_deviation", {})
    if not isinstance(deviations, dict):
        deviations = {"value": deviations}
    max_deviation = max(
        (abs(float(value)) for value in deviations.values() if value is not None),
        default=float("inf"),
    )
    audit = _read_json(ROOT / paths["audits"] / f"{run_id}_leakage.json")
    audit_status = audit.get("status")
    if audit_status != "PASS":
        error_reason = " ".join(str(item) for item in audit.get("blocking", []))
        return [
            _check("Манифест создан", manifest_path.is_file(), manifest_path, "существует", "манифест отсутствует"),
            _check("Хеши совпадают", hash_ok, "сверено", "src/cleaned/config/excluded/env/code", "хеши не совпали"),
            _check("Аудит утечек", False, audit_status, "PASS", error_reason or "аудит не PASS"),
            _check("Фолды", False, "не проверено", ">= 4", "аудит не PASS; проверка заблокирована"),
            _check("Метрики LightGBM", False, "не проверено", "> 0", "аудит не PASS; проверка заблокирована"),
            _check("Метрики ETS", False, "не проверено", "> 0", "аудит не PASS; проверка заблокирована"),
            _check("Отчёт Markdown", False, "не проверено", "существует", "аудит не PASS; отчёт не создан"),
            _check("Отчёт HTML", False, "не проверено", "существует", "аудит не PASS; отчёт не создан"),
            _check("Прогноз непустой", False, "не создан", "> 0 строк", "аудит не PASS; прогноз заблокирован"),
            _check("Иерархия", False, "не проверено", "<= 0.005", "аудит не PASS; прогноз заблокирован"),
            _check("Статус прогноза", False, "не создан", "draft", "аудит не PASS; прогноз заблокирован"),
            _check("src без генераторов", _src_is_clean(), "чисто" if _src_is_clean() else "найдены", "np.random/make_/synthetic отсутствуют", "в src найден генератор данных"),
        ]
    return [
        _check("Манифест создан", manifest_path.is_file(), manifest_path, "существует", "манифест отсутствует"),
        _check("Хеши совпадают", hash_ok, "сверено", "src/cleaned/config/excluded/env/code", "хеши не совпали"),
        _check("Аудит утечек", True, audit_status, "PASS", ""),
        _check("Фолды", len(evaluation.get("splits", [])) >= 4, len(evaluation.get("splits", [])), ">= 4", "фолдов меньше 4"),
        _check("Метрики LightGBM", bool(lgbm_metrics), len(lgbm_metrics), "> 0", "метрики LightGBM отсутствуют"),
        _check("Метрики ETS", bool(ets_metrics), len(ets_metrics), "> 0", "метрики ETS отсутствуют"),
        _check("Отчёт Markdown", (reports / f"{run_id}.md").is_file(), f"{run_id}.md", "существует", "Markdown-отчёт отсутствует"),
        _check("Отчёт HTML", (reports / f"{run_id}.html").is_file(), f"{run_id}.html", "существует", "HTML-отчёт отсутствует"),
        _check("Прогноз непустой", not forecast.empty, len(forecast), "> 0 строк", "прогноз пуст"),
        _check("Иерархия", max_deviation <= 0.005, f"{max_deviation:.6g}", "<= 0.005", "сумм-контроль превышает 0.005"),
        _check("Статус прогноза", forecast_meta.get("status") == "draft", forecast_meta.get("status"), "draft", "статус прогноза не draft"),
        _check("src без генераторов", _src_is_clean(), "чисто" if _src_is_clean() else "найдены", "np.random/make_/synthetic отсутствуют", "в src найден генератор данных"),
    ]


def _write_acceptance(
    checks: list[dict[str, Any]],
    result: dict[str, Any] | None,
    source: str,
    config_path: str,
    error: str = "",
) -> bool:
    """Пишет ACCEPTANCE.md и возвращает общий вердикт."""
    passed = all(item["passed"] for item in checks)
    lines = [
        "# ACCEPTANCE",
        "",
        f"- Сформировано: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"- Источник: `{source}`",
        f"- Конфигурация: `{config_path}`",
    ]
    if result:
        lines.extend(
            [
                f"- run_id модели: `{result.get('run_id')}`",
                f"- flow_run_id: `{result.get('flow_run_id')}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Пороговые проверки",
            "",
            "| Проверка | Факт | Порог | Вердикт |",
            "|---|---|---|---|",
        ]
    )
    lines.extend(
        f"| {item['name']} | {item['actual']} | {item['target']} | "
        f"{'PASS' if item['passed'] else 'FAIL'} |"
        for item in checks
    )
    blockers = [item for item in checks if not item["passed"]]
    lines.extend(["", "## Блокирующие причины", ""])
    if error:
        lines.append(f"- E2E flow: {error}")
    if blockers:
        lines.extend(f"- {item['name']}: {item['reason']}" for item in blockers)
    elif not error:
        lines.append("- Нет")
    lines.extend(["", f"## Итог: {'PASS' if passed and not error else 'FAIL'}", ""])
    ACCEPTANCE.write_text("\n".join(lines), encoding="utf-8")
    return passed and not error


class E2ETests(unittest.TestCase):
    """Полный прогон flow; включается только через ``ML_E2E=1``."""

    @unittest.skipUnless(E2E_ENABLED, "полный E2E запускается с ML_E2E=1")
    def test_real_flow_acceptance(self) -> None:
        """Прогоняет flow на реальном файле и фиксирует ACCEPTANCE.md."""
        if not SOURCE.is_file():
            self.skipTest(f"реальный источник не найден: {SOURCE}")
        config_path = _prepare_config()
        config = yaml.safe_load((ROOT / config_path).read_text(encoding="utf-8"))
        paths = config["paths"]
        result: dict[str, Any] | None = None
        error = ""
        checks: list[dict[str, Any]] = []
        try:
            result = ml_demo(
                src=str(SOURCE),
                as_of="auto",
                config_path=config_path,
                seed=42,
            )
            checks = _collect_checks(result, config_path, paths)
        except Exception as exc:  # noqa: BLE001 - причина попадает в ACCEPTANCE.md
            error = f"{type(exc).__name__}: {exc}"
            checks = [
                _check("E2E flow", False, type(exc).__name__, "успех", str(exc))
            ]
        finally:
            passed = _write_acceptance(checks, result, str(SOURCE), config_path, error)
        self.assertTrue(passed, f"E2E не прошёл; см. {ACCEPTANCE}")


if __name__ == "__main__":
    unittest.main()
