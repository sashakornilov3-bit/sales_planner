"""H1 smoke: aggregate cleaned_fact to SKU×week panel and verify control sums.

Usage:
  python tools/h1_aggregate_sku_weekly.py --config configs/exp_h1_sku_weekly.yaml --as-of 2024-12-30 --out reports/h1_sku_weekly/aggregation_check.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from ml.features import load_config as load_horizons, resolve_metric_column
from ml.hierarchical import aggregate_weekly_frame, _columns, _promo_mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    horizons = load_horizons()
    metric = str(cfg.get("data", {}).get("metric", "units"))
    as_of = args.as_of
    source = str(cfg.get("data", {}).get("input", cfg.get("paths", {}).get("input")))
    frame = pd.read_parquet(source)
    weekly = aggregate_weekly_frame(frame, horizons, cfg, metric, as_of)

    cols = _columns(horizons)
    date_col = cols["date"]
    promo_col = cols["promo"]
    target = resolve_metric_column(metric, cfg)
    raw = frame.copy()
    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
    raw = raw[(raw[date_col].notna()) & (raw[date_col] <= pd.Timestamp(as_of).normalize())]
    raw = raw[~_promo_mask(raw[promo_col])]
    raw[target] = pd.to_numeric(raw[target], errors="coerce").fillna(0.0)

    report = {
        "config": args.config,
        "as_of": as_of,
        "source": source,
        "rows_weekly": int(len(weekly)),
        "unique_sku": int(weekly["Номенклатура"].nunique()) if "Номенклатура" in weekly else None,
        "unique_client": int(weekly["Клиент"].nunique()) if "Клиент" in weekly else None,
        "unique_address": int(weekly["Адрес доставки"].nunique()) if "Адрес доставки" in weekly else None,
        "sum_y_weekly": float(weekly[target].sum()),
        "sum_y_raw_nonpromo": float(raw[target].sum()),
        "control_sum_match": bool(abs(float(raw[target].sum()) - float(weekly[target].sum())) <= 1e-9),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    print(json.dumps(report, ensure_ascii=False))
    if not report["control_sum_match"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
