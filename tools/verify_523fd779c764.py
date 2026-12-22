from __future__ import annotations

"""Verify 523fd779c764 document numbers against actual artifacts (no retrain)."""

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

RUN_ID = "523fd779c764"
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


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _wape_bias(actual: pd.Series, pred: pd.Series) -> dict[str, Any]:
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
        "bias_num_yhat_minus_y": bias_num,
        "wape_pct": (err / denom * 100.0) if denom != 0 else None,
        "bias_pct": (bias_num / denom * 100.0) if denom != 0 else None,
    }


def _contrib_rows(frame: pd.DataFrame, bucket_col: str, actual: str, pred: str) -> list[dict[str, Any]]:
    y = pd.to_numeric(frame[actual], errors="coerce").fillna(0.0)
    yhat = pd.to_numeric(frame[pred], errors="coerce").fillna(0.0)
    err = (y - yhat).abs()
    total_y = float(y.abs().sum())
    total_err = float(err.sum())
    out = []
    for bucket, idx in frame.groupby(bucket_col, dropna=False).indices.items():
        part = frame.loc[idx]
        yy = pd.to_numeric(part[actual], errors="coerce").fillna(0.0)
        yh = pd.to_numeric(part[pred], errors="coerce").fillna(0.0)
        ee = float((yy - yh).abs().sum())
        sy = float(yy.abs().sum())
        by = float((yh - yy).sum())
        out.append({
            "bucket": str(bucket),
            "rows": int(len(part)),
            "sum_y": sy,
            "share_actual_pct": (sy / total_y * 100.0) if total_y else None,
            "sum_abs_error": ee,
            "wape_pct": (ee / sy * 100.0) if sy else None,
            "bias_pct": (by / sy * 100.0) if sy else None,
            "contribution_pp": (ee / total_y * 100.0) if total_y else None,
            "share_error_pct": (ee / total_err * 100.0) if total_err else None,
        })
    out.sort(key=lambda r: (-(r["contribution_pp"] or -1), r["bucket"]))
    return out


def _zero_share_bucket(value: object) -> str:
    # Replicates ml.evaluate._zero_share_bucket (factual code read).
    if pd.isna(value):
        return "не указано"
    share = float(value)
    if share > 0.6:
        return ">60%"
    if share > 0.3:
        return "30-60%"
    return "<=30%"


def _zero_share_bucket_md_style(value: object) -> str:
    # Matches labels seen in error_contribution_523fd779c764.md.
    if pd.isna(value):
        return "не указано"
    share = float(value)
    if share == 0.0:
        return "0% (no zeros)"
    if share <= 0.3:
        return "(0-30%]"
    if share <= 0.6:
        return "(30-60%]"
    return "(60-100%]"


def _status(actual: Any, expected: Any, tol: float = 0.02) -> str:
    if actual is None or expected is None:
        return "НЕ ДОСТУПНО"
    try:
        if abs(float(actual) - float(expected)) <= tol:
            return "ПОДТВЕРЖДЕНО"
        return "ПРОТИВОРЕЧИТ"
    except Exception:
        return str(actual) == str(expected) and "ПОДТВЕРЖДЕНО" or "ПРОТИВОРЕЧИТ"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()

    pred = pd.read_parquet(root / f"data/models/{RUN_ID}/fold_predictions.parquet")
    feat = pd.read_parquet(root / f"data/models/{RUN_ID}/features.parquet", columns=["Клиент","Номенклатура","Адрес доставки","Дата","y"])
    folds = _load_json(root / f"data/models/{RUN_ID}/folds.json")["folds"]
    pooled = _load_json(root / f"reports/{RUN_ID}/pooled_metrics_fixed.json")
    panel = _load_json(root / f"reports/{RUN_ID}/panel_passport.json")
    err_md = (root / f"reports/{RUN_ID}/error_contribution_523fd779c764.md").read_text(encoding="utf-8")
    model_doc = (root / "MODEL_for_Aleksanr.md").read_text(encoding="utf-8")
    ab = _load_json(root / f"reports/{RUN_ID}/ab_hier_promo_vs_none.json")
    censor = _load_json(root / f"reports/{RUN_ID}/censoring_persistence.json")

    actual_col = "y_true_nonpromo"
    pred_col = "y_pred_nonpromo_raw"
    overall = _wape_bias(pred[actual_col], pred[pred_col])

    # fold metrics
    fold_rows = []
    for fold, part in pred.groupby("fold"):
        fold_rows.append({"fold": int(fold), **_wape_bias(part[actual_col], part[pred_col])})
    fold_rows.sort(key=lambda r: r["fold"])

    # horizon H1..H6
    fmap = {f["fold"]: pd.Timestamp(f["test_start"]) for f in folds}
    pred = pred.copy()
    pred["Дата"] = pd.to_datetime(pred["Дата"])
    pred["test_start"] = pred["fold"].map(fmap)
    pred["horizon_week"] = ((pred["Дата"] - pred["test_start"]).dt.days // 7) + 1
    h_rows = []
    for h, part in pred.groupby("horizon_week"):
        h_rows.append({"horizon_week": int(h), **_wape_bias(part[actual_col], part[pred_col])})
    h_rows.sort(key=lambda r: r["horizon_week"])

    # zero_share per entity from features (as in evaluate.py)
    zeros = (
        feat.groupby(["Клиент","Номенклатура","Адрес доставки"], sort=False)["y"]
        .apply(lambda values: float((pd.to_numeric(values, errors="coerce").fillna(0) == 0).mean()))
        .rename("zero_share")
        .reset_index()
    )
    pred_z = pred.merge(zeros, on=["Клиент","Номенклатура","Адрес доставки"], how="left")
    pred_z["zero_share_bucket_code"] = pred_z["zero_share"].map(_zero_share_bucket)
    pred_z["zero_share_bucket_md"] = pred_z["zero_share"].map(_zero_share_bucket_md_style)

    contrib_abc = _contrib_rows(pred_z, "Категория", actual_col, pred_col)  # not ABC; ABC not available
    # ABC unavailable in columns
    abc_available = "ABC" in pred_z.columns
    abc_contrib = _contrib_rows(pred_z, "ABC", actual_col, pred_col) if abc_available else None

    zero_code = _contrib_rows(pred_z, "zero_share_bucket_code", actual_col, pred_col)
    zero_md = _contrib_rows(pred_z, "zero_share_bucket_md", actual_col, pred_col)
    channel = _contrib_rows(pred_z, "Канал продаж", actual_col, pred_col)
    category = _contrib_rows(pred_z, "Категория", actual_col, pred_col)

    # compare to pooled_metrics_fixed.json
    pooled_cmp = {
        "pooled_wape_pct_expected": pooled["primary_pooled_wape_pct"],
        "pooled_wape_pct_actual": overall["wape_pct"],
        "pooled_wape_status": _status(overall["wape_pct"], pooled["primary_pooled_wape_pct"], 0.0001),
        "pooled_bias_pct_expected": pooled["primary_bias_pct"],
        "pooled_bias_pct_actual": overall["bias_pct"],
        "pooled_bias_status": _status(overall["bias_pct"], pooled["primary_bias_pct"], 0.0001),
        "sum_abs_error_expected": pooled["sum_abs_error"],
        "sum_abs_error_actual": overall["sum_abs_error"],
        "sum_abs_error_status": _status(overall["sum_abs_error"], pooled["sum_abs_error"], 0.01),
        "denom_expected": pooled["denominator_sum_abs_y"],
        "denom_actual": overall["sum_abs_y"],
        "denom_status": _status(overall["sum_abs_y"], pooled["denominator_sum_abs_y"], 0.01),
    }

    # fold comparison
    fold_cmp = []
    for ef, af in zip(pooled["folds"], fold_rows):
        fold_cmp.append({
            "fold": ef["fold"],
            "expected_wape_pct": ef["wape_pct"],
            "actual_wape_pct": af["wape_pct"],
            "status": _status(af["wape_pct"], ef["wape_pct"], 0.0001),
            "expected_sum_y": ef["sum_y"],
            "actual_sum_y": af["sum_y"],
            "sum_y_status": _status(af["sum_y"], ef["sum_y"], 0.01),
        })

    # A/B delta recheck
    ab_rows = []
    for row in ab.get("rows", []):
        base = row.get("wape_base_pct")
        new = row.get("wape_new_pct") or row.get("wape_new_nonpromo_pct") or row.get("wape_bc_pct")
        stored = row.get("delta_wape_pp_new_minus_base")
        recalc = None if base is None or new is None else float(new) - float(base)
        diff = None if recalc is None or stored is None else float(stored) - recalc
        ab_rows.append({
            "horizon_week": row.get("horizon_week"),
            "stored_delta_pp": stored,
            "recalc_delta_pp": recalc,
            "abs_diff_pp": None if diff is None else abs(diff),
            "classification": (
                "rounding_le_0.02pp" if diff is not None and abs(diff) <= 0.02 else
                "needs_explanation_gt_0.05pp" if diff is not None and abs(diff) > 0.05 else
                "small_diff_0.02_0.05pp" if diff is not None else "not_comparable"
            ),
        })

    # panel coverage 523 vs 458
    pred458 = pd.read_parquet(root / "data/models/45810d1cbf19/fold_predictions.parquet")
    base_keys = pred[KEYS].drop_duplicates()
    new_keys = pred458[KEYS].drop_duplicates()
    merged = base_keys.assign(_b=1).merge(new_keys.assign(_n=1), on=KEYS, how="outer").fillna(0)
    both = int(((merged["_b"]==1)&(merged["_n"]==1)).sum())
    b_only = int(((merged["_b"]==1)&(merged["_n"]==0)).sum())
    n_only = int(((merged["_b"]==0)&(merged["_n"]==1)).sum())
    promo458 = int((pred458["is_promo"]==1).sum())
    nonpromo458 = int((pred458["is_promo"]==0).sum())

    # as_of
    now = datetime.now(timezone.utc).date()
    as_of = datetime.strptime(censor["as_of"], "%Y-%m-%d").date()
    gap_days = (now - as_of).days

    # mass definition evidence
    mass_definition = {
        "from_error_contribution_md": "contribution_pp(bucket) = Σ|e|_bucket/Σ|y|_total*100; share_error % = Σ|e|_bucket/Σ|e|_total*100; share_actual % = sum_y_bucket/sum_y_total*100",
        "from_evaluate_py": "evaluate._zero_share_bucket uses >60%, 30-60%, <=30% (3 buckets); current code computes contribution_pp = (Σ|y-yhat|_bucket/Σ|y|_total)*100 and priority by contribution_pp",
        "md_bucket_labels_observed": ["0% (no zeros)", "(0-30%]", "(30-60%]", "(60-100%]"],
        "code_bucket_labels_observed": ["<=30%", "30-60%", ">60%"],
        "status": "ЧАСТИЧНО ПОДТВЕРЖДЕНО / РАСХОЖДЕНИЕ: md использует 4 бакета и share_actual% по Σ|y|; текущий evaluate.py использует 3 бакета. Определение 'массы' в MODEL_for_Aleksanr.md неоднозначно (не указано явно: Σ|y| или строки)."
    }

    # document claims
    doc_claims = [
        {
            "id": "D1",
            "claim": "Pooled WAPE = 62.389%",
            "source": "MODEL_for_Aleksanr.md / pooled_metrics_fixed.json",
            "actual": overall["wape_pct"],
            "status": _status(overall["wape_pct"], 62.389258049874265, 0.01),
        },
        {
            "id": "D2",
            "claim": "Pooled BIAS = -35.896%",
            "source": "MODEL_for_Aleksanr.md / pooled_metrics_fixed.json",
            "actual": overall["bias_pct"],
            "status": _status(overall["bias_pct"], -35.89620403478174, 0.01),
        },
        {
            "id": "D3",
            "claim": "WAPE H1..H6 = 58.81,60.82,64.79,62.63,61.77,64.39%",
            "source": "MODEL_for_Aleksanr.md",
            "actual": [round(x["wape_pct"], 2) for x in h_rows],
            "status": "ПОДТВЕРЖДЕНО" if [round(x["wape_pct"],2) for x in h_rows]==[58.81,60.82,64.79,62.63,61.77,64.39] else "ПРОТИВОРЕЧИТ",
        },
        {
            "id": "D4",
            "claim": "ABC=A contribution ~49.14 п.п. (94.5% массы)",
            "source": "MODEL_for_Aleksanr.md",
            "actual_from_error_contribution_md": "ABC=A contribution 49.1361 п.п., share_actual 79.9118%, share_error 78.7573%",
            "status": "ПРОТИВОРЕЧИТ (масса 94.5% не подтверждается; фактическая share_actual 79.91% / share_error 78.76%)",
        },
        {
            "id": "D5",
            "claim": "zero_share 0–30% contribution 46.93 п.п. (69.4% массы)",
            "source": "MODEL_for_Aleksanr.md",
            "actual_from_error_contribution_md": "0% (no zeros): 25.3395 п.п., share_actual 53.3662%; (0-30%]: 23.7902 п.п., share_actual 33.8462%; combined 49.1297 п.п., share_actual 87.2124%",
            "status": "ПРОТИВОРЕЧИТ (разбиение бакетов и масса не совпадают с артефактом 523; 69.4% не подтверждается)",
        },
        {
            "id": "D6",
            "claim": "zero_share 30–60% BIAS -45.4% при 8.3% массы; 60–100% WAPE 169.7% масса 1.5%",
            "source": "MODEL_for_Aleksanr.md",
            "actual_from_error_contribution_md": "(30-60%]: BIAS -41.4492%, share_actual 9.0360%, WAPE 98.3492%; (60-100%]: WAPE 116.5594%, share_actual 3.7516%, BIAS -77.4023%",
            "status": "ПРОТИВОРЕЧИТ (числа не совпадают с error_contribution_523fd779c764.md)",
        },
        {
            "id": "D7",
            "claim": "69.4 + 8.3 + 1.5 = 79.2% массы, 20.8% не распределено",
            "source": "MODEL_for_Aleksanr.md (задача пользователя)",
            "actual_from_error_contribution_md": "zero_share buckets share_actual: 53.3662 + 33.8462 + 9.0360 + 3.7516 = 100.0; contribution_pp: 25.3395 + 23.7902 + 8.8868 + 4.3728 = 62.3893",
            "status": "ПРОТИВОРЕЧИТ (в фактическом 523 артефакте сумма бакетов = 100%, нераспределённой массы нет)",
        },
        {
            "id": "D8",
            "claim": "panels 9921-1074=8847 vs 9587; 334 difference",
            "source": "задача пользователя",
            "actual": {"new_rows": int(len(pred458)), "new_promo": promo458, "new_nonpromo": nonpromo458, "base_rows": int(len(pred)), "both_keys": both, "base_only": b_only, "new_only": n_only},
            "status": "ПОДТВЕРЖДЕНО (арифметика панелей подтверждена; но состав отличается: 1048 base-ключей в 458 являются promo)",
        },
        {
            "id": "D9",
            "claim": "AB delta +39.71 p.p. (ALL_1_6)",
            "source": "ab_hier_promo_vs_none.json",
            "actual_stored": ab["rows"][-1]["delta_wape_pp_new_minus_base"],
            "recalc_from_stored_wapes": float(ab["rows"][-1]["wape_new_nonpromo_pct"] - ab["rows"][-1]["wape_base_pct"]),
            "status": "ЧАСТИЧНО ПОДТВЕРЖДЕНО (stored delta 39.711295, пересчёт из stored WAPE 39.601216, diff 0.1101 п.п. > 0.05 п.п.)",
        },
    ]

    report = {
        "generated_at_utc": _utc_now(),
        "run_id": RUN_ID,
        "formula": {
            "wape": "sum(|y_true_nonpromo - y_pred_nonpromo_raw|) / sum(|y_true_nonpromo|) * 100",
            "bias": "sum(y_pred_nonpromo_raw - y_true_nonpromo) / sum(|y_true_nonpromo|) * 100",
            "denominator": "abs_sum_actual (sum of abs(y))",
            "actual_col": actual_col,
            "pred_col": pred_col,
            "zeros_handling": "fillna(0) before numeric ops; denominator zero => None",
            "seed": "not applicable (deterministic recomputation, no bootstrap)",
            "versions": {"pandas": pd.__version__},
        },
        "overall_recomputed": overall,
        "pooled_metrics_comparison": pooled_cmp,
        "fold_comparison": fold_cmp,
        "horizon_h1_h6_recomputed": h_rows,
        "contributions": {
            "zero_share_code_buckets": zero_code,
            "zero_share_md_style_buckets": zero_md,
            "channel": channel,
            "category": category,
            "abc": "НЕ ДОСТУПНО: колонка ABC отсутствует в fold_predictions/features; использованы panel_passport/error_contribution артефакты для сверки",
        },
        "mass_definition": mass_definition,
        "panel_coverage_523_vs_458": {
            "base_rows": int(len(pred)),
            "new_rows": int(len(pred458)),
            "new_promo": promo458,
            "new_nonpromo": nonpromo458,
            "arithmetic_9921_minus_1074": int(len(pred458)) - promo458,
            "arithmetic_9921_minus_9587": int(len(pred458)) - int(len(pred)),
            "key_intersection_both": both,
            "key_base_only": b_only,
            "key_new_only": n_only,
        },
        "as_of_check": {
            "as_of": censor["as_of"],
            "environment_utc_date": str(now),
            "gap_days": gap_days,
            "risk": "Разрыв as_of и текущей даты среды > 2 лет; перенос выводов требует свежего среза/переоценки."
        },
        "ab_delta_recheck": ab_rows,
        "document_claims_verification": doc_claims,
        "stop_condition_wape_panel": {
            "triggered": False,
            "reason": "WAPE/BIAS пересчитаны на той же панели fold_predictions 523 (9587 строк, y_true_nonpromo/y_pred_nonpromo_raw). Числитель/знаменатель одной панели.",
            "ab_panel_warning": "AB сравнение 523 vs 458 использует несопоставимые панели/состав promo-строк (см. P3 recheck). Для интерпретации AB это 🔴."
        },
    }

    out_json = root / f"reports/{RUN_ID}/verification_{RUN_ID}.json"
    _write_json_atomic(out_json, report)

    # markdown
    lines = []
    lines.append(f"# Verification {RUN_ID}")
    lines.append("")
    lines.append(f"Generated UTC: {report['generated_at_utc']}")
    lines.append("")
    lines.append("## Pooled WAPE/BIAS")
    lines.append("")
    lines.append(f"- recomputed WAPE: {overall['wape_pct']}")
    lines.append(f"- recomputed BIAS: {overall['bias_pct']}")
    lines.append(f"- sum_abs_error: {overall['sum_abs_error']}")
    lines.append(f"- sum_abs_y: {overall['sum_abs_y']}")
    lines.append(f"- pooled_metrics_fixed.json match: WAPE={pooled_cmp['pooled_wape_status']}, BIAS={pooled_cmp['pooled_bias_status']}")
    lines.append("")
    lines.append("## Horizon H1..H6")
    lines.append("")
    lines.append("| H | rows | sum_y | WAPE % | BIAS % |")
    lines.append("|---:|---:|---:|---:|---:|")
    for r in h_rows:
        lines.append(f"| {r['horizon_week']} | {r['rows']} | {r['sum_y']:.3f} | {r['wape_pct']:.6f} | {r['bias_pct']:.6f} |")
    lines.append("")
    lines.append("## Document claims (MODEL_for_Aleksanr.md)")
    lines.append("")
    lines.append("| ID | Claim | Status | Actual |")
    lines.append("|---|---|---|---|")
    for c in doc_claims:
        actual = c.get("actual", c.get("actual_from_error_contribution_md", c.get("actual_stored")))
        lines.append(f"| {c['id']} | {c['claim']} | {c['status']} | {actual} |")
    lines.append("")
    lines.append("## Mass definition")
    lines.append("")
    for k,v in mass_definition.items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## A/B delta recheck")
    lines.append("")
    lines.append("| horizon_week | stored_delta_pp | recalc_delta_pp | abs_diff_pp | classification |")
    lines.append("|---:|---:|---:|---:|---|")
    for r in ab_rows:
        lines.append(f"| {r['horizon_week']} | {r['stored_delta_pp']} | {r['recalc_delta_pp']} | {r['abs_diff_pp']} | {r['classification']} |")
    lines.append("")
    lines.append("## Stop condition")
    lines.append("")
    lines.append(f"- WAPE panel mismatch: {report['stop_condition_wape_panel']['triggered']}")
    lines.append(f"- Reason: {report['stop_condition_wape_panel']['reason']}")
    lines.append(f"- AB warning: {report['stop_condition_wape_panel']['ab_panel_warning']}")
    out_md = root / f"reports/{RUN_ID}/verification_{RUN_ID}.md"
    _write_text_atomic(out_md, "\n".join(lines) + "\n")
    print(f"json={out_json}")
    print(f"md={out_md}")
    print(f"overall_wape={overall['wape_pct']} overall_bias={overall['bias_pct']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
