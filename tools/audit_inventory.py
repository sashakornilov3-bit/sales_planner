from __future__ import annotations

"""Build a factual inventory of report/model artifacts for selected run IDs.

The script reads files without modifying sources and writes an inventory JSON
atomically. It is intended for schema discovery before downstream analysis.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUN_IDS_DEFAULT = ("523fd779c764", "45810d1cbf19")
JSON_SHAPE_MAX_DEPTH = 4
JSON_SHAPE_MAX_ITEMS = 20


def _utc_now() -> str:
    """Return current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_shape(value: Any, depth: int = 0) -> Any:
    """Summarize JSON structure without inventing field values."""
    if depth >= JSON_SHAPE_MAX_DEPTH:
        return type(value).__name__
    if isinstance(value, dict):
        keys = list(value.keys())
        shaped: dict[str, Any] = {
            "type": "object",
            "key_count": len(keys),
            "keys": keys[:JSON_SHAPE_MAX_ITEMS],
        }
        if len(keys) > JSON_SHAPE_MAX_ITEMS:
            shaped["keys_truncated"] = len(keys) - JSON_SHAPE_MAX_ITEMS
        shaped["children"] = {
            key: _json_shape(value[key], depth + 1)
            for key in keys[:JSON_SHAPE_MAX_ITEMS]
        }
        return shaped
    if isinstance(value, list):
        shaped = {"type": "array", "length": len(value)}
        if value:
            shaped["first_item_shape"] = _json_shape(value[0], depth + 1)
            item_types = sorted({type(item).__name__ for item in value[:JSON_SHAPE_MAX_ITEMS]})
            shaped["item_types_sample"] = item_types
        return shaped
    if value is None:
        return "null"
    return type(value).__name__


def _read_json_schema(path: Path) -> dict[str, Any]:
    """Read JSON file and return top-level schema summary."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    top_level_type = type(payload).__name__
    result: dict[str, Any] = {"top_level_type": top_level_type}
    if isinstance(payload, dict):
        result["top_level_keys"] = list(payload.keys())
        result["top_level_key_count"] = len(payload.keys())
    elif isinstance(payload, list):
        result["top_level_length"] = len(payload)
    result["shape"] = _json_shape(payload)
    return result


def _missing_share(frame: Any) -> dict[str, float]:
    """Compute missing share per column without exposing row values."""
    total = len(frame)
    if total == 0:
        return {str(col): 0.0 for col in frame.columns}
    return {
        str(col): float(frame[col].isna().sum()) / float(total)
        for col in frame.columns
    }


def _read_tabular_schema(path: Path) -> dict[str, Any]:
    """Read CSV/Parquet/XLSX metadata: rows, columns, dtypes, missing share."""
    try:
        import pandas as pd  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pandas is required to inventory tabular files; install dependencies from requirements.txt"
        ) from exc

    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix == ".parquet":
        frame = pd.read_parquet(path)
    elif suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported tabular format: {path}")

    return {
        "rows": int(len(frame)),
        "columns": [str(col) for col in frame.columns],
        "column_count": int(len(frame.columns)),
        "dtypes": {str(col): str(dtype) for col, dtype in frame.dtypes.items()},
        "missing_share": _missing_share(frame),
    }


def _inventory_file(path: Path, root: Path) -> dict[str, Any]:
    """Build inventory record for one file."""
    stat = path.stat()
    record: dict[str, Any] = {
        "path": str(path),
        "relative_to_root": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
        "name": path.name,
        "suffix": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "exists": True,
        "readable": os.access(path, os.R_OK),
        "role": "artifact",
    }
    if not record["readable"]:
        record["error"] = "not_readable"
        return record

    suffix = path.suffix.lower()
    try:
        if suffix == ".json":
            record["kind"] = "json"
            record.update(_read_json_schema(path))
        elif suffix in {".csv", ".parquet", ".xlsx", ".xls"}:
            record["kind"] = "tabular"
            record.update(_read_tabular_schema(path))
        elif suffix == ".md":
            record["kind"] = "markdown"
            record["note"] = "читать вручную"
        else:
            record["kind"] = "other"
            record["note"] = "unsupported_for_schema_inventory"
    except Exception as exc:  # pragma: no cover - diagnostic path
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def _collect_files(directory: Path) -> list[Path]:
    """Return sorted files under directory recursively."""
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(path for path in directory.rglob("*") if path.is_file())


def _inventory_directory(directory: Path, root: Path) -> dict[str, Any]:
    """Inventory a directory, recording absence explicitly."""
    result: dict[str, Any] = {
        "path": str(directory),
        "exists": directory.exists(),
        "is_dir": directory.is_dir(),
        "files": [],
    }
    if not directory.exists():
        result["note"] = "missing_directory"
        return result
    if not directory.is_dir():
        result["note"] = "not_a_directory"
        return result
    result["files"] = [_inventory_file(path, root) for path in _collect_files(directory)]
    result["file_count"] = len(result["files"])
    return result


def _inventory_optional_file(path: Path, root: Path, role: str) -> dict[str, Any]:
    """Inventory an optional file path with explicit missing status."""
    if not path.exists():
        return {
            "path": str(path),
            "exists": False,
            "readable": False,
            "role": role,
            "note": "missing_file",
        }
    record = _inventory_file(path, root)
    record["role"] = role
    return record


def build_inventory(root: Path, run_ids: list[str]) -> dict[str, Any]:
    """Build inventory for selected report runs and model fold predictions."""
    runs: dict[str, Any] = {}
    for run_id in run_ids:
        report_dir = root / "reports" / run_id
        model_dir = root / "data" / "models" / run_id
        runs[run_id] = {
            "report_dir": _inventory_directory(report_dir, root),
            "fold_predictions": _inventory_optional_file(
                model_dir / "fold_predictions.parquet",
                root,
                role="fold_predictions",
            ),
            "model_metadata": _inventory_optional_file(
                model_dir / "metadata.json",
                root,
                role="model_metadata",
            ),
        }
    return {
        "generated_at_utc": _utc_now(),
        "root": str(root),
        "run_ids": run_ids,
        "runs": runs,
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically to avoid partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp_path, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Inventory report artifacts for run IDs.")
    parser.add_argument(
        "--root",
        default=".",
        help="Repository root (default: current directory).",
    )
    parser.add_argument(
        "--run-id",
        action="append",
        dest="run_ids",
        help="Run ID to inventory; can be passed multiple times.",
    )
    parser.add_argument(
        "--output",
        default="reports/inventory.json",
        help="Output JSON path relative to root unless absolute.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    root = Path(args.root).resolve()
    run_ids = list(args.run_ids) if args.run_ids else list(RUN_IDS_DEFAULT)
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output

    inventory = build_inventory(root, run_ids)
    write_json_atomic(output, inventory)

    missing_dirs = [
        run_id
        for run_id, payload in inventory["runs"].items()
        if not payload["report_dir"]["exists"]
    ]
    print(f"inventory_written={output}")
    print(f"run_ids={','.join(run_ids)}")
    for run_id in run_ids:
        run = inventory["runs"][run_id]
        report = run["report_dir"]
        fold = run["fold_predictions"]
        print(
            f"run={run_id} report_exists={report['exists']} "
            f"report_files={report.get('file_count', 0)} "
            f"fold_predictions_exists={fold['exists']}"
        )
    if missing_dirs:
        print("missing_report_dirs=" + ",".join(missing_dirs))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
