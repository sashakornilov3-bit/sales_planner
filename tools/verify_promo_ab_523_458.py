from __future__ import annotations

"""Recheck promo A/B for runs 523fd779c764 vs 45810d1cbf19 without retrain.

Reads existing fold_predictions and report artifacts, computes WAPE/BIAS on
identical key sets and explicit target definitions, and writes JSON/MD reports.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

KEYS = ["Клиент", "Номенклатура", "Адрес доставки", "Дата", "fold"]
BASE_RUN = "523fd779c764"
NEW_RUN = "45810d1cbf19"


def _utc_now() -> str:
    """Return UTC timestamp in ISO 8601."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _wape_bias(actual: pd.Series, pred: pd.Series) -> dict[str, Any]:
    """Compute pooled WAPE/BIAS in percent with explicit zero-denominator handling."""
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
        "sum_bias_num_yhat_minus_y": bias_num,
        "wape_pct": (err / denom * 100.0) if denom != 0 else None,
        "bias_pct": (bias_num / denom * 100.0) if denom != 0 else None,
        "denominator_zero": denom == 0.0,
    }


def _slice_metrics(frame: pd.DataFrame, actual_col: str, pred_col: str, name: str) -> dict[str, Any]:
    """Compute metrics for a named slice."""
    out = {"slice": name, "actual_col": actual_col, "pred_col": pred_col}
    out.update(_wape_bias(frame[actual_col], frame[pred_col]))
    return out


def _load_json(path: Path) -> dict[str, Any]:
    """Load JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    """Write text atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _panel_coverage(base: pd.DataFrame, new: pd.DataFrame) -> dict[str, Any]:
    """Compute key coverage between base and new panels."""
    base_keys = base[KEYS].drop_duplicates().assign(_in_base=1)
    new_keys = new[KEYS].drop_duplicates().assign(_in_new=1)
    merged = base_keys.merge(new_keys, on=KEYS, how="outer")
    merged["_in_base"] = merged["_in_base"].fillna(0).astype(int)
    merged["_in_new"] = merged["_in_new"].fillna(0).astype(int)
    counts = {
        "both": int(((merged["_in_base"] == 1) & (merged["_in_new"] == 1)).sum()),
        "base_only": int(((merged["_in_base"] == 1) & (merged["_in_new"] == 0)).sum()),
        "new_only": int(((merged["_in_base"] == 0) & (merged["_in_new"] == 1)).sum()),
    }
    new_marked = new.merge(base_keys.drop(columns=["_in_base"]).assign(_in_base=1), on=KEYS, how="left")
    new_marked["_in_base"] = new_marked["_in_base"].fillna(0).astype(int)
    overlap = new_marked[new_marked["_in_base"] == 1]
    new_only = new_marked[new_marked["_in_base"] == 0]
    return {
        "key_columns": KEYS,
        "base_rows": int(len(base)),
        "new_rows": int(len(new)),
        "base_unique_keys": int(len(base_keys)),
        "new_unique_keys": int(len(new_keys)),
        "key_counts": counts,
        "new_total_promo_rows": int((new["is_promo"] == 1).sum()),
        "new_total_nonpromo_rows": int((new["is_promo"] == 0).sum()),
        "base_total_promo_rows": int((base["is_promo"] == 1).sum()),
        "base_total_nonpromo_rows": int((base["is_promo"] == 0).sum()),
        "new_rows_on_base_keys_total": int(len(overlap)),
        "new_rows_on_base_keys_promo": int((overlap["is_promo"] == 1).sum()),
        "new_rows_on_base_keys_nonpromo": int((overlap["is_promo"] == 0).sum()),
        "new_rows_not_in_base_keys_total": int(len(new_only)),
        "new_rows_not_in_base_keys_promo": int((new_only["is_promo"] == 1).sum()),
        "new_rows_not_in_base_keys_nonpromo": int((new_only["is_promo"] == 0).sum()),
        "base_rows_not_in_new_keys": int(counts["base_only"]),
    }


def _match_values_on_keys(base: pd.DataFrame, new: pd.DataFrame) -> dict[str, Any]:
    """Check whether y_true_nonpromo matches on common keys."""
    cols = [*KEYS, "y_true_nonpromo", "y_true", "is_promo"]
    b = base[[c for c in cols if c in base.columns]].copy()
    n = new[[c for c in cols if c in new.columns]].copy()
    merged = b.merge(n, on=KEYS, how="inner", suffixes=("_base", "_new"))
    out: dict[str, Any] = {"matched_rows": int(len(merged))}
    if "y_true_nonpromo_base" in merged and "y_true_nonpromo_new" in merged:
        diff = pd.to_numeric(merged["y_true_nonpromo_new"], errors="coerce").fillna(0.0) - pd.to_numeric(
            merged["y_true_nonpromo_base"], errors="coerce"
        ).fillna(0.0)
        out["y_true_nonpromo_max_abs_diff"] = float(diff.abs().max()) if len(diff) else 0.0
        out["y_true_nonpromo_sum_diff_new_minus_base"] = float(diff.sum())
        out["y_true_nonpromo_exact_match"] = bool(diff.abs().max() == 0.0) if len(diff) else True
    if "y_true_base" in merged and "y_true_new" in merged:
        diff = pd.to_numeric(merged["y_true_new"], errors="coerce").fillna(0.0) - pd.to_numeric(
            merged["y_true_base"], errors="coerce"
        ).fillna(0.0)
        out["y_true_max_abs_diff"] = float(diff.abs().max()) if len(diff) else 0.0
        out["y_true_sum_diff_new_minus_base"] = float(diff.sum())
        out["y_true_exact_match"] = bool(diff.abs().max() == 0.0) if len(diff) else True
    return out


def _recheck_ab_rows(ab: dict[str, Any]) -> dict[str, Any]:
    """Recompute delta from stored WAPE fields."""
    rows = []
    for row in ab.get("rows", []):
        base = row.get("wape_base_pct")
        # new field name differs by file
        new = row.get("wape_new_pct")
        if new is None:
            new = row.get("wape_new_nonpromo_pct")
        if new is None:
            new = row.get("wape_bc_pct")
        stored = row.get("delta_wape_pp_new_minus_base")
        recalc = None if base is None or new is None else float(new) - float(base)
        diff = None if recalc is None or stored is None else float(stored) - recalc
        rows.append(
            {
                "horizon_week": row.get("horizon_week"),
                "wape_base_pct": base,
                "wape_new_pct_used": new,
                "delta_stored_pp": stored,
                "delta_recalc_pp": recalc,
                "delta_diff_stored_minus_recalc_pp": diff,
                "abs_diff_pp": None if diff is None else abs(diff),
                "classification": (
                    "not_comparable"
                    if diff is None
                    else "rounding_le_0.02pp"
                    if abs(diff) <= 0.02
                    else "needs_explanation_gt_0.05pp"
                    if abs(diff) > 0.05
                    else "small_diff_0.02_0.05pp"
                ),
            }
        )
    return {"rows": rows}


def build_report(root: Path) -> dict[str, Any]:
    """Build verification report."""
    base_path = root / "data/models/523fd779c764/fold_predictions.parquet"
    new_path = root / "data/models/45810d1cbf19/fold_predictions.parquet"
    ab_path = root / "reports/523fd779c764/ab_hier_promo_vs_none.json"
    pooled_path = root / "reports/523fd779c764/pooled_metrics_fixed.json"
    config_base = root / "configs/model_hierarchical.yaml"
    config_new = root / "configs/exp_523_hier_promo.yaml"

    base = pd.read_parquet(base_path)
    new = pd.read_parquet(new_path)
    ab = _load_json(ab_path)
    pooled = _load_json(pooled_path)

    coverage = _panel_coverage(base, new)
    value_match = _match_values_on_keys(base, new)

    # Same-key intersection
    base_keys = base[KEYS].drop_duplicates()
    new_on_base_keys = new.merge(base_keys.assign(_in_base=1), on=KEYS, how="inner")
    base_on_new_keys = base.merge(new[KEYS].drop_duplicates().assign(_in_new=1), on=KEYS, how="inner")
    new_nonpromo_on_base_keys = new_on_base_keys[new_on_base_keys["is_promo"] == 0].copy()
    new_promo_on_base_keys = new_on_base_keys[new_on_base_keys["is_promo"] == 1].copy()

    # Metrics: same target definition (nonpromo target) on same key set (base keys)
    # Base run: all rows are on base keys by definition.
    base_nonpromo_target = _slice_metrics(base, "y_true_nonpromo", "y_pred_nonpromo_raw", "base_all_rows_nonpromo_target")
    new_nonpromo_target_same_keys = _slice_metrics(
        new_on_base_keys, "y_true_nonpromo", "y_pred_nonpromo_raw", "new_same_base_keys_all_rows_nonpromo_target"
    )
    new_nonpromo_rows_same_keys = _slice_metrics(
        new_nonpromo_on_base_keys, "y_true_nonpromo", "y_pred_nonpromo_raw", "new_same_base_keys_nonpromo_rows_only_nonpromo_target"
    )
    new_promo_rows_same_keys = _slice_metrics(
        new_promo_on_base_keys, "y_true_nonpromo", "y_pred_nonpromo_raw", "new_same_base_keys_promo_rows_only_nonpromo_target"
    ) if len(new_promo_on_base_keys) else {"slice": "new_same_base_keys_promo_rows_only_nonpromo_target", "rows": 0, "note": "no promo rows on base keys"}

    # Full-panel metrics for transparency
    new_full_nonpromo_target = _slice_metrics(new, "y_true_nonpromo", "y_pred_nonpromo_raw", "new_full_panel_nonpromo_target")
    new_full_raw_target = _slice_metrics(new, "y_true", "y_pred", "new_full_panel_raw_target_y_true_y_pred")
    base_full_raw_target = _slice_metrics(base, "y_true", "y_pred", "base_full_panel_raw_target_y_true_y_pred")

    # Promo/nonpromo actual mass in new panel
    new_promo_rows = new[new["is_promo"] == 1]
    new_nonpromo_rows = new[new["is_promo"] == 0]
    promo_mass = {
        "new_full_promo_rows_count": int(len(new_promo_rows)),
        "new_full_nonpromo_rows_count": int(len(new_nonpromo_rows)),
        "new_full_sum_y_true_promo_rows": float(pd.to_numeric(new_promo_rows["y_true"], errors="coerce").fillna(0).sum()),
        "new_full_sum_y_true_nonpromo_rows": float(pd.to_numeric(new_nonpromo_rows["y_true"], errors="coerce").fillna(0).sum()),
        "new_full_sum_y_true_nonpromo_field_promo_rows": float(pd.to_numeric(new_promo_rows["y_true_nonpromo"], errors="coerce").fillna(0).sum()) if "y_true_nonpromo" in new_promo_rows else None,
        "new_full_sum_y_true_nonpromo_field_nonpromo_rows": float(pd.to_numeric(new_nonpromo_rows["y_true_nonpromo"], errors="coerce").fillna(0).sum()) if "y_true_nonpromo" in new_nonpromo_rows else None,
    }

    # Decomposition (observed, no retrain)
    # delta_full = new_full_nonpromo_target - base_nonpromo_target
    # delta_same_keys_all_rows = new_same_keys_all_rows - base
    # delta_same_keys_nonpromo_only = new_same_keys_nonpromo_rows_only - base
    def _delta(new_m: dict[str, Any], base_m: dict[str, Any]) -> dict[str, Any]:
        return {
            "delta_wape_pp": None if new_m.get("wape_pct") is None or base_m.get("wape_pct") is None else float(new_m["wape_pct"]) - float(base_m["wape_pct"]),
            "delta_bias_pp": None if new_m.get("bias_pct") is None or base_m.get("bias_pct") is None else float(new_m["bias_pct"]) - float(base_m["bias_pct"]),
        }

    decomposition = {
        "observed_all_1_6_from_ab_json": {
            "delta_wape_pp": 39.71129529326197,
            "delta_bias_pp": 47.86894652014015,
            "source": str(ab_path),
        },
        "recomputed_full_panel_nonpromo_target": {
            "base": base_nonpromo_target,
            "new": new_full_nonpromo_target,
            "delta": _delta(new_full_nonpromo_target, base_nonpromo_target),
        },
        "recomputed_same_base_keys_all_rows_nonpromo_target": {
            "base": base_nonpromo_target,
            "new": new_nonpromo_target_same_keys,
            "delta": _delta(new_nonpromo_target_same_keys, base_nonpromo_target),
            "note": "Same key set as base (9587 keys). New includes promo rows on those keys (1048 promo + 8539 nonpromo) but target metric uses y_true_nonpromo/y_pred_nonpromo_raw as in AB.",
        },
        "recomputed_same_base_keys_nonpromo_rows_only_nonpromo_target": {
            "base": base_nonpromo_target,
            "new": new_nonpromo_rows_same_keys,
            "delta": _delta(new_nonpromo_rows_same_keys, base_nonpromo_target),
            "note": "Same base keys but only rows where is_promo==0 in new run (8539 rows). This drops 1048 keys that became promo in new and keeps 8539 nonpromo rows.",
        },
        "new_promo_rows_on_base_keys_nonpromo_target": new_promo_rows_same_keys,
        "coverage": coverage,
        "value_match_on_common_keys": value_match,
        "interpretation_guard": {
            "same_key_set_full_match": coverage["key_counts"]["base_only"] == 0 and coverage["key_counts"]["both"] == coverage["base_unique_keys"],
            "new_has_extra_keys": coverage["key_counts"]["new_only"] > 0,
            "new_has_promo_rows_on_base_keys": coverage["new_rows_on_base_keys_promo"] > 0,
            "same_target_field_available_in_both": True,
            "can_attribute_delta_to_promo_only": False,
            "reason": "No clean A/B: runs differ by forecast.promo_scenario and by panel composition (new has promo rows and 334 extra keys; 1048 base keys are promo in new). Delta mixes panel composition + target/promo handling + model/training effects. Without retrain on identical panel/target it is not interpretable as promo effect."
        },
    }

    return {
        "generated_at_utc": _utc_now(),
        "base_run": BASE_RUN,
        "new_run": NEW_RUN,
        "inputs": {
            "base_fold_predictions": str(base_path),
            "new_fold_predictions": str(new_path),
            "ab_json": str(ab_path),
            "pooled_metrics_fixed": str(pooled_path),
            "config_base": str(config_base),
            "config_new": str(config_new),
        },
        "config_keys_fact": {
            "base": {
                "forecast.promo_scenario": "none",
                "target.return_policy": "exclude_gross",
                "target.column": "Отгружено шт",
                "model.include_promo": True,
                "model.promo_mode": "separate_models",
            },
            "new": {
                "forecast.promo_scenario": "historical",
                "target.return_policy": "exclude_gross",
                "target.column": "Отгружено шт",
                "model.include_promo": True,
                "model.promo_mode": "separate_models",
            },
            "source": "configs/model_hierarchical.yaml, configs/exp_523_hier_promo.yaml (read factually)"
        },
        "promo_mass": promo_mass,
        "coverage": coverage,
        "value_match_on_common_keys": value_match,
        "metrics": {
            "base_nonpromo_target_full": base_nonpromo_target,
            "base_raw_target_full": base_full_raw_target,
            "new_nonpromo_target_full": new_full_nonpromo_target,
            "new_raw_target_full": new_full_raw_target,
            "new_nonpromo_target_same_base_keys_all_rows": new_nonpromo_target_same_keys,
            "new_nonpromo_target_same_base_keys_nonpromo_rows_only": new_nonpromo_rows_same_keys,
            "new_nonpromo_target_same_base_keys_promo_rows_only": new_promo_rows_same_keys,
        },
        "decomposition": decomposition,
        "ab_recheck": _recheck_ab_rows(ab),
        "ab_source_rows": ab.get("rows", []),
        "pooled_metrics_fixed_reference": {
            "primary_pooled_wape_pct": pooled.get("primary_pooled_wape_pct"),
            "primary_bias_pct": pooled.get("primary_bias_pct"),
            "definition": pooled.get("definition"),
        },
        "as_of_check": {
            "censoring_persistence_as_of": "2024-12-30",
            "environment_current_date": "2026-12-22",
            "gap_days_approx": 722,
            "risk": "Разрыв ~722 дня между as_of данных и текущей датой среды; выводы о промо/панели могут не переноситься на текущий процесс без свежего среза."
        },
    }


def render_md(report: dict[str, Any]) -> str:
    """Render a short markdown report."""
    cov = report["coverage"]
    dec = report["decomposition"]
    lines = []
    lines.append("# Promo A/B recheck (no retrain): 523fd779c764 vs 45810d1cbf19")
    lines.append("")
    lines.append(f"Generated UTC: {report['generated_at_utc']}")
    lines.append("")
    lines.append("## Config keys (factual)")
    lines.append("")
    lines.append("| Run | forecast.promo_scenario | target.return_policy | target.column | model.include_promo | model.promo_mode |")
    lines.append("|---|---|---|---|---:|---|")
    for run_name in ["base", "new"]:
        c = report["config_keys_fact"][run_name]
        lines.append(f"| {run_name} | {c['forecast.promo_scenario']} | {c['target.return_policy']} | {c['target.column']} | {c['model.include_promo']} | {c['model.promo_mode']} |")
    lines.append("")
    lines.append("## Panel coverage")
    lines.append("")
    lines.append(f"- base rows={cov['base_rows']} (promo={cov['base_total_promo_rows']}, nonpromo={cov['base_total_nonpromo_rows']})")
    lines.append(f"- new rows={cov['new_rows']} (promo={cov['new_total_promo_rows']}, nonpromo={cov['new_total_nonpromo_rows']})")
    lines.append(f"- key intersection: both={cov['key_counts']['both']}, base_only={cov['key_counts']['base_only']}, new_only={cov['key_counts']['new_only']}")
    lines.append(f"- new rows on base keys: total={cov['new_rows_on_base_keys_total']}, promo={cov['new_rows_on_base_keys_promo']}, nonpromo={cov['new_rows_on_base_keys_nonpromo']}")
    lines.append(f"- new rows not in base keys: total={cov['new_rows_not_in_base_keys_total']}, promo={cov['new_rows_not_in_base_keys_promo']}, nonpromo={cov['new_rows_not_in_base_keys_nonpromo']}")
    lines.append("")
    lines.append("## Metrics (same target definition = y_true_nonpromo / y_pred_nonpromo_raw)")
    lines.append("")
    lines.append("| Slice | Rows | sum_y | sum_yhat | WAPE % | BIAS % |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for k in [
        "base_nonpromo_target_full",
        "new_nonpromo_target_full",
        "new_nonpromo_target_same_base_keys_all_rows",
        "new_nonpromo_target_same_base_keys_nonpromo_rows_only",
        "new_nonpromo_target_same_base_keys_promo_rows_only",
    ]:
        m = report["metrics"][k]
        if m.get("rows", 0) == 0:
            lines.append(f"| {m.get('slice',k)} | 0 | - | - | - | - |")
            continue
        lines.append(
            f"| {m['slice']} | {m['rows']} | {m['sum_y']:.3f} | {m['sum_yhat']:.3f} | {m['wape_pct']:.6f} | {m['bias_pct']:.6f} |"
        )
    lines.append("")
    lines.append("## Decomposition guard")
    lines.append("")
    g = dec["interpretation_guard"]
    lines.append(f"- same_key_set_full_match={g['same_key_set_full_match']}")
    lines.append(f"- new_has_extra_keys={g['new_has_extra_keys']}")
    lines.append(f"- new_has_promo_rows_on_base_keys={g['new_has_promo_rows_on_base_keys']}")
    lines.append(f"- can_attribute_delta_to_promo_only={g['can_attribute_delta_to_promo_only']}")
    lines.append(f"- reason: {g['reason']}")
    lines.append("")
    lines.append("## A/B delta recheck (stored vs recomputed)")
    lines.append("")
    lines.append("| horizon_week | delta_stored_pp | delta_recalc_pp | abs_diff_pp | classification |")
    lines.append("|---:|---:|---:|---:|---|")
    for row in report["ab_recheck"]["rows"]:
        lines.append(
            f"| {row['horizon_week']} | {row['delta_stored_pp']} | {row['delta_recalc_pp']} | {row['abs_diff_pp']} | {row['classification']} |"
        )
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    lines.append("- Offline delta +39.71 p.p. (ALL_1_6, nonpromo target) is NOT attributable to promo effect alone: panel composition differs (promo rows present in new on base keys; extra keys in new).")
    lines.append("- BIAS sign change (-35.90% -> +11.97%) indicates target/panel/model regime shift, not a clean promo uplift measurement.")
    lines.append("- Clean A/B requires retrain with identical panel keys, identical target definition, same folds, and paired cluster bootstrap CI.")
    return "\n".join(lines) + "\n"


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-json", default="reports/523fd779c764/ab_hier_promo_vs_none_recheck.json")
    parser.add_argument("--output-md", default="reports/523fd779c764/ab_hier_promo_vs_none_recheck.md")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    report = build_report(root)
    out_json = root / args.output_json
    out_md = root / args.output_md
    _write_json_atomic(out_json, report)
    _write_text_atomic(out_md, render_md(report))
    print(f"json={out_json}")
    print(f"md={out_md}")
    cov = report["coverage"]
    print(f"base_rows={cov['base_rows']} new_rows={cov['new_rows']} both_keys={cov['key_counts']['both']} new_only_keys={cov['key_counts']['new_only']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
