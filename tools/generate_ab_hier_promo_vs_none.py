from __future__ import annotations

"""Generate corrected ab_hier_promo_vs_none report with explicit provenance.

Delta is computed as WAPE_new - WAPE_base on one explicit panel.
ALL_1_6 is pooled over rows (not mean of horizon deltas).
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

KEYS = ["Клиент", "Номенклатура", "Адрес доставки", "Дата", "fold"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _wape_bias(actual: pd.Series, pred: pd.Series) -> dict[str, float | int | None]:
    y = pd.to_numeric(actual, errors="coerce").fillna(0.0)
    yhat = pd.to_numeric(pred, errors="coerce").fillna(0.0)
    denom = float(y.abs().sum())
    err = float((y - yhat).abs().sum())
    bias_num = float((yhat - y).sum())
    return {
        "rows": int(len(y)),
        "sum_y": float(y.sum()),
        "sum_abs_y": denom,
        "sum_yhat": float(yhat.sum()),
        "sum_abs_error": err,
        "wape_pct": (err / denom * 100.0) if denom != 0 else None,
        "bias_pct": (bias_num / denom * 100.0) if denom != 0 else None,
    }


def _add_horizon_week(pred: pd.DataFrame, folds_path: Path) -> pd.DataFrame:
    folds = _load_json(folds_path)["folds"]
    fmap = {int(f["fold"]): pd.Timestamp(f["test_start"]) for f in folds}
    out = pred.copy()
    out["Дата"] = pd.to_datetime(out["Дата"])
    out["test_start"] = out["fold"].map(fmap)
    out["horizon_week"] = ((out["Дата"] - out["test_start"]).dt.days // 7) + 1
    return out


def _select_panel(base: pd.DataFrame, new: pd.DataFrame, panel_mode: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if panel_mode == "base_keys_all_rows":
        base_keys = base[KEYS].drop_duplicates()
        new_sel = new.merge(base_keys.assign(_k=1), on=KEYS, how="inner").drop(columns=["_k"])
        base_sel = base.copy()
        info = {
            "panel_mode": panel_mode,
            "description": "Base rows (all) and new rows restricted to base keys (all rows on those keys).",
            "base_rows": int(len(base_sel)),
            "new_rows": int(len(new_sel)),
        }
        return base_sel, new_sel, info
    if panel_mode == "intersection_nonpromo_rows":
        base_keys = base[KEYS].drop_duplicates()
        new_sel = new.merge(base_keys.assign(_k=1), on=KEYS, how="inner")
        new_sel = new_sel[new_sel["is_promo"] == 0].drop(columns=["_k"])
        # keep base rows for same keys that remain nonpromo in new? no: use same key set
        keep_keys = new_sel[KEYS].drop_duplicates()
        base_sel = base.merge(keep_keys.assign(_k=1), on=KEYS, how="inner").drop(columns=["_k"])
        info = {
            "panel_mode": panel_mode,
            "description": "Intersection of base keys with rows that are nonpromo in new run; base restricted to same keys.",
            "base_rows": int(len(base_sel)),
            "new_rows": int(len(new_sel)),
        }
        return base_sel, new_sel, info
    raise ValueError(f"Unknown panel_mode: {panel_mode}")


def build_report(
    root: Path,
    base_run: str,
    new_run: str,
    panel_mode: str,
    actual_col: str,
    pred_col_base: str,
    pred_col_new: str,
) -> dict[str, Any]:
    base_path = root / f"data/models/{base_run}/fold_predictions.parquet"
    new_path = root / f"data/models/{new_run}/fold_predictions.parquet"
    folds_base = root / f"data/models/{base_run}/folds.json"
    folds_new = root / f"data/models/{new_run}/folds.json"
    base = _add_horizon_week(pd.read_parquet(base_path), folds_base)
    new = _add_horizon_week(pd.read_parquet(new_path), folds_new)
    base_sel, new_sel, panel_info = _select_panel(base, new, panel_mode)

    rows: list[dict[str, Any]] = []
    for h in sorted(base_sel["horizon_week"].dropna().unique()):
        b = base_sel[base_sel["horizon_week"] == h]
        n = new_sel[new_sel["horizon_week"] == h]
        mb = _wape_bias(b[actual_col], b[pred_col_base])
        mn = _wape_bias(n[actual_col], n[pred_col_new])
        rows.append({
            "horizon_week": str(int(h)),
            "n_base": mb["rows"],
            "n_new": mn["rows"],
            "wape_base_pct": mb["wape_pct"],
            "wape_new_nonpromo_pct": mn["wape_pct"],
            "delta_wape_pp_new_minus_base": None if mb["wape_pct"] is None or mn["wape_pct"] is None else float(mn["wape_pct"]) - float(mb["wape_pct"]),
            "bias_base_pct": mb["bias_pct"],
            "bias_new_pct": mn["bias_pct"],
            "sum_y_base": mb["sum_y"],
            "sum_y_new": mn["sum_y"],
            "denominator_sum_abs_y_base": mb["sum_abs_y"],
            "denominator_sum_abs_y_new": mn["sum_abs_y"],
        })

    mb_all = _wape_bias(base_sel[actual_col], base_sel[pred_col_base])
    mn_all = _wape_bias(new_sel[actual_col], new_sel[pred_col_new])
    rows.append({
        "horizon_week": "ALL_1_6",
        "n_base": mb_all["rows"],
        "n_new": mn_all["rows"],
        "wape_base_pct": mb_all["wape_pct"],
        "wape_new_nonpromo_pct": mn_all["wape_pct"],
        "delta_wape_pp_new_minus_base": None if mb_all["wape_pct"] is None or mn_all["wape_pct"] is None else float(mn_all["wape_pct"]) - float(mb_all["wape_pct"]),
        "bias_base_pct": mb_all["bias_pct"],
        "bias_new_pct": mn_all["bias_pct"],
        "sum_y_base": mb_all["sum_y"],
        "sum_y_new": mn_all["sum_y"],
        "denominator_sum_abs_y_base": mb_all["sum_abs_y"],
        "denominator_sum_abs_y_new": mn_all["sum_abs_y"],
    })

    return {
        "base": base_run,
        "new": new_run,
        "generated_at_utc": _utc_now(),
        "formula": {
            "wape_pct": "sum(|y-yhat|)/sum(|y|)*100",
            "bias_pct": "sum(yhat-y)/sum(|y|)*100",
            "delta_wape_pp_new_minus_base": "wape_new_nonpromo_pct - wape_base_pct (same panel, same horizon slice)",
            "all_1_6_aggregation": "pooled_over_rows (NOT mean of horizon deltas/WAPEs)",
            "denominator": "sum(|y|) per slice on selected panel",
            "actual_col": actual_col,
            "pred_col_base": pred_col_base,
            "pred_col_new": pred_col_new,
        },
        "panel": panel_info,
        "provenance": {
            "run_ids": {"base": base_run, "new": new_run},
            "base_fold_predictions": str(base_path),
            "new_fold_predictions": str(new_path),
            "base_folds": str(folds_base),
            "new_folds": str(folds_new),
            "key_columns": KEYS,
            "panel_mode": panel_mode,
            "denominator": "sum_abs_y",
            "aggregation": "pooled_over_rows",
            "seed": None,
            "bootstrap": None,
            "code_version": "git_not_resolved_in_script",
        },
        "rows": rows,
        "note": "Apples-to-apples on NONPROMO target fields when actual_col/pred_col are y_true_nonpromo/y_pred_nonpromo_raw. Panel is explicit; promo-row composition may still differ unless panel_mode excludes them."
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--base-run", default="523fd779c764")
    parser.add_argument("--new-run", default="45810d1cbf19")
    parser.add_argument("--panel-mode", default="base_keys_all_rows", choices=["base_keys_all_rows", "intersection_nonpromo_rows"])
    parser.add_argument("--actual-col", default="y_true_nonpromo")
    parser.add_argument("--pred-col-base", default="y_pred_nonpromo_raw")
    parser.add_argument("--pred-col-new", default="y_pred_nonpromo_raw")
    parser.add_argument("--output", default="reports/523fd779c764/ab_hier_promo_vs_none.generated.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    report = build_report(root, args.base_run, args.new_run, args.panel_mode, args.actual_col, args.pred_col_base, args.pred_col_new)
    out = root / args.output
    _write_json_atomic(out, report)
    print(f"json={out}")
    for row in report["rows"]:
        print(row["horizon_week"], row["delta_wape_pp_new_minus_base"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
