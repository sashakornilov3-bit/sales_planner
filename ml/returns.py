from __future__ import annotations

"""Выбор модели возвратов по валидации (MASE/MAE), без тюнинга ML."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.evaluate import mae, mase
from storage import (
    datetime_series,
    load_config,
    numeric_series,
    read_parquet,
    resolve_writable,
    write_parquet_atomic,
    write_text_atomic,
)

RETURN_REASON = "отрицательная отгрузка (возврат)"


def _iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def _week_start(dates: pd.Series) -> pd.Series:
    dt = datetime_series(dates)
    return (dt - pd.to_timedelta(dt.dt.day_of_week % 7, unit="D")).dt.normalize()


def load_return_events(
    cleaned_fact_path: str = "data/cleaned_fact.parquet",
    excluded_rows_path: str = "data/excluded_rows.parquet",
    horizons_path: str = "configs/horizons.yaml",
) -> pd.DataFrame:
    """Собирает события возвратов из cleaned/excluded."""
    horizons = load_config(horizons_path)
    cols = horizons["columns"]
    date_col = cols["date"]
    qty_col = cols["qty"]
    client_col = cols["client"]
    cat_col = cols["category"]
    sku_col = cols["sku"]
    addr_col = cols["delivery_address"]

    frames: list[pd.DataFrame] = []
    for path, source_name in ((cleaned_fact_path, "cleaned"), (excluded_rows_path, "excluded")):
        p = Path(path)
        if not p.is_file():
            continue
        frame = read_parquet(str(p))
        if frame.empty:
            continue
        work = frame.copy()
        work[date_col] = datetime_series(work[date_col])
        work[qty_col] = numeric_series(work[qty_col]).fillna(0.0)
        reason = work["_exclude"].astype("string") if "_exclude" in work.columns else pd.Series("", index=work.index, dtype="string")
        is_return = work[qty_col] < 0
        if source_name == "excluded":
            is_return = is_return | reason.fillna("").eq(RETURN_REASON)
        work = work[is_return].copy()
        if work.empty:
            continue
        work["return_qty"] = work[qty_col].abs()
        for col in (client_col, cat_col, sku_col, addr_col):
            if col not in work.columns:
                work[col] = "не указано"
            work[col] = work[col].astype("string").fillna("не указано")
        work["_source"] = source_name
        frames.append(work[[client_col, cat_col, sku_col, addr_col, date_col, "return_qty", "_source"]])
    if not frames:
        return pd.DataFrame(columns=[client_col, cat_col, sku_col, addr_col, date_col, "return_qty", "_source"])
    out = pd.concat(frames, ignore_index=True)
    out = out[out[date_col].notna()].copy()
    return out


def build_weekly_return_series(
    returns: pd.DataFrame,
    gross: pd.DataFrame | None = None,
    horizons_path: str = "configs/horizons.yaml",
) -> pd.DataFrame:
    """Строит недельный ряд возвратов и gross по Клиент×Категория."""
    horizons = load_config(horizons_path)
    cols = horizons["columns"]
    date_col = cols["date"]
    client_col = cols["client"]
    cat_col = cols["category"]
    qty_col = cols["qty"]
    if returns.empty:
        base = pd.DataFrame(columns=[client_col, cat_col, "week_start", "return_qty", "gross_qty"])
        return base
    work = returns.copy()
    work["week_start"] = _week_start(work[date_col])
    ret = (
        work.groupby([client_col, cat_col, "week_start"], dropna=False, sort=False)["return_qty"]
        .sum()
        .reset_index()
    )
    if gross is None or gross.empty:
        ret["gross_qty"] = 0.0
        return ret
    g = gross.copy()
    g[date_col] = datetime_series(g[date_col])
    g = g[g[date_col].notna()].copy()
    g[qty_col] = numeric_series(g[qty_col]).fillna(0.0)
    g = g[g[qty_col] > 0].copy()
    for col in (client_col, cat_col):
        if col not in g.columns:
            g[col] = "не указано"
        g[col] = g[col].astype("string").fillna("не указано")
    g["week_start"] = _week_start(g[date_col])
    gross_week = (
        g.groupby([client_col, cat_col, "week_start"], dropna=False, sort=False)[qty_col]
        .sum()
        .reset_index()
        .rename(columns={qty_col: "gross_qty"})
    )
    out = gross_week.merge(ret, on=[client_col, cat_col, "week_start"], how="outer")
    out["gross_qty"] = numeric_series(out["gross_qty"]).fillna(0.0)
    out["return_qty"] = numeric_series(out["return_qty"]).fillna(0.0)
    return out


def _seasonal_naive(series: np.ndarray, horizon: int, season: int = 52) -> np.ndarray:
    if len(series) == 0:
        return np.zeros(horizon, dtype=float)
    out = []
    for step in range(1, horizon + 1):
        idx = len(series) - season + ((step - 1) % season)
        if idx < 0 or idx >= len(series):
            idx = len(series) - 1
        out.append(float(max(series[idx], 0.0)))
    return np.asarray(out, dtype=float)


def _ets_or_naive(series: np.ndarray, horizon: int) -> tuple[np.ndarray, str]:
    clean = np.nan_to_num(np.asarray(series, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    clean = np.clip(clean, 0.0, None)
    if len(clean) == 0:
        return np.zeros(horizon, dtype=float), "zero"
    if len(clean) < 8 or float(clean.sum()) == 0.0:
        return np.full(horizon, float(np.mean(clean[-4:]) if len(clean) else 0.0), dtype=float), "mean_fallback"
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        model = ExponentialSmoothing(clean, trend=None, seasonal=None, initialization_method="estimated")
        fit = model.fit(optimized=True)
        pred = np.asarray(fit.forecast(horizon), dtype=float)
        pred = np.clip(np.nan_to_num(pred, nan=0.0), 0.0, None)
        return pred, "ets_simple"
    except Exception:
        return _seasonal_naive(clean, horizon, season=min(52, max(4, len(clean)))), "seasonal_naive_fallback"


def _calendar_rule(dates: pd.DatetimeIndex) -> np.ndarray:
    # Повышенный риск сторно в конце месяца и 30-31 декабря.
    flags = []
    for dt in dates:
        day = int(dt.day)
        month = int(dt.month)
        end_month = day >= 28
        end_year = month == 12 and day in (30, 31)
        flags.append(1.0 + (0.5 if end_month else 0.0) + (1.0 if end_year else 0.0))
    return np.asarray(flags, dtype=float)


def _rolling_origin_splits(dates: pd.DatetimeIndex, min_train: int = 26, test_weeks: int = 4, n_folds: int = 3) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    uniq = pd.DatetimeIndex(sorted(pd.Timestamp(x).normalize() for x in pd.Series(dates).dropna().unique()))
    folds = []
    for i in range(n_folds):
        test_end_pos = len(uniq) - i * test_weeks
        test_start_pos = test_end_pos - test_weeks
        train_end_pos = test_start_pos
        if train_end_pos < min_train or test_start_pos < min_train or test_end_pos > len(uniq):
            continue
        train = uniq[:train_end_pos]
        test = uniq[test_start_pos:test_end_pos]
        if len(train) >= min_train and len(test) == test_weeks:
            folds.append((train, test))
    folds = list(reversed(folds))
    return folds


def evaluate_return_models(weekly: pd.DataFrame, horizons_path: str = "configs/horizons.yaml") -> dict[str, Any]:
    """Сравнивает кандидатов по rolling-origin MASE/MAE."""
    horizons = load_config(horizons_path)
    cols = horizons["columns"]
    client_col = cols["client"]
    cat_col = cols["category"]
    if weekly.empty:
        return {
            "status": "no_data",
            "selected_model": "none",
            "reason": "Нет событий возвратов",
            "candidates": [],
            "folds": [],
        }
    work = weekly.copy()
    work["week_start"] = pd.to_datetime(work["week_start"], errors="coerce")
    work = work.dropna(subset=["week_start"])
    work["gross_qty"] = numeric_series(work.get("gross_qty", 0.0)).fillna(0.0)
    work["return_qty"] = numeric_series(work.get("return_qty", 0.0)).fillna(0.0)
    # полный календарь по каждой группе
    rows = []
    for (client, cat), part in work.groupby([client_col, cat_col], dropna=False):
        p = part.sort_values("week_start")
        idx = pd.date_range(p["week_start"].min(), p["week_start"].max(), freq="W-MON")
        base = pd.DataFrame({client_col: client, cat_col: cat, "week_start": idx})
        merged = base.merge(p[[client_col, cat_col, "week_start", "gross_qty", "return_qty"]], on=[client_col, cat_col, "week_start"], how="left")
        merged["gross_qty"] = merged["gross_qty"].fillna(0.0)
        merged["return_qty"] = merged["return_qty"].fillna(0.0)
        rows.append(merged)
    panel = pd.concat(rows, ignore_index=True) if rows else work
    dates = pd.DatetimeIndex(sorted(panel["week_start"].unique()))
    folds = _rolling_origin_splits(dates, min_train=26, test_weeks=4, n_folds=3)
    if not folds:
        # fallback: one split
        if len(dates) >= 12:
            folds = [(dates[:-4], dates[-4:])]
    candidates = ["rate_client_category_52w", "seasonal_naive_52w", "ets_simple", "calendar_period_end"]
    fold_rows = []
    agg = {name: {"actual": [], "pred": [], "baseline": []} for name in candidates}

    for fold_id, (train_dates, test_dates) in enumerate(folds, start=1):
        train = panel[panel["week_start"].isin(train_dates)].copy()
        test = panel[panel["week_start"].isin(test_dates)].copy()
        # model (a): median return rate by client×category over 52 weeks
        rate = (
            train.sort_values("week_start")
            .groupby([client_col, cat_col], dropna=False)
            .apply(lambda g: _safe_rate(g.tail(52)), include_groups=False)
            .rename("rate")
            .reset_index()
        )
        test_a = test.merge(rate, on=[client_col, cat_col], how="left")
        test_a["rate"] = numeric_series(test_a["rate"]).fillna(float(train["return_qty"].sum() / max(train["gross_qty"].sum(), 1.0)))
        pred_a = (test_a["rate"] * test_a["gross_qty"]).clip(lower=0.0).to_numpy(dtype=float)

        # (b) seasonal naive / ETS per group
        pred_b_sn = np.zeros(len(test), dtype=float)
        pred_b_ets = np.zeros(len(test), dtype=float)
        baseline_b = np.zeros(len(test), dtype=float)
        # baseline for MASE: seasonal naive lag 1 week
        test_parts = []
        for idx, ((client, cat), gtest) in enumerate(test.groupby([client_col, cat_col], dropna=False, sort=False)):
            gtrain = train[(train[client_col] == client) & (train[cat_col] == cat)].sort_values("week_start")
            series = gtrain["return_qty"].to_numpy(dtype=float)
            h = len(gtest)
            sn = _seasonal_naive(series, h, season=52 if len(series) >= 52 else max(4, min(12, len(series) or 4)))
            ets_pred, _ = _ets_or_naive(series, h)
            base = _seasonal_naive(series, h, season=1)
            part = gtest.copy()
            part["_pred_sn"] = sn
            part["_pred_ets"] = ets_pred
            part["_pred_base"] = base
            test_parts.append(part)
        test_b = pd.concat(test_parts, ignore_index=True) if test_parts else test.copy()
        pred_b_sn = numeric_series(test_b.get("_pred_sn", 0.0)).fillna(0.0).to_numpy(dtype=float)
        pred_b_ets = numeric_series(test_b.get("_pred_ets", 0.0)).fillna(0.0).to_numpy(dtype=float)
        baseline_b = numeric_series(test_b.get("_pred_base", 0.0)).fillna(0.0).to_numpy(dtype=float)

        # (c) calendar rule: baseline mean * calendar multiplier
        global_mean = float(train["return_qty"].mean()) if not train.empty else 0.0
        mult = _calendar_rule(pd.DatetimeIndex(test["week_start"]))
        pred_c = np.clip(global_mean * mult, 0.0, None)
        # align test_a and test_b to test order
        actual = test["return_qty"].to_numpy(dtype=float)
        actual_b = test_b["return_qty"].to_numpy(dtype=float) if not test_b.empty else actual
        # use common order for all: compute per-candidate with same actual where possible
        # (a) aligned to test
        agg["rate_client_category_52w"]["actual"].append(actual)
        agg["rate_client_category_52w"]["pred"].append(pred_a)
        agg["rate_client_category_52w"]["baseline"].append(_seasonal_naive(train["return_qty"].to_numpy(dtype=float), len(actual), season=1) if len(actual) else np.array([]))
        # better baseline per-row = previous week same group
        # recompute row baseline
        base_parts = []
        for (client, cat), gtest in test.groupby([client_col, cat_col], dropna=False, sort=False):
            gtrain = train[(train[client_col] == client) & (train[cat_col] == cat)].sort_values("week_start")
            series = gtrain["return_qty"].to_numpy(dtype=float)
            base_parts.append(pd.Series(_seasonal_naive(series, len(gtest), season=1), index=gtest.index))
        base_a = pd.concat(base_parts).reindex(test.index).fillna(0.0).to_numpy(dtype=float) if base_parts else np.zeros(len(test))
        agg["rate_client_category_52w"]["baseline"][-1] = base_a

        agg["seasonal_naive_52w"]["actual"].append(actual_b)
        agg["seasonal_naive_52w"]["pred"].append(pred_b_sn)
        agg["seasonal_naive_52w"]["baseline"].append(baseline_b)

        agg["ets_simple"]["actual"].append(actual_b)
        agg["ets_simple"]["pred"].append(pred_b_ets)
        agg["ets_simple"]["baseline"].append(baseline_b)

        agg["calendar_period_end"]["actual"].append(actual)
        agg["calendar_period_end"]["pred"].append(pred_c)
        agg["calendar_period_end"]["baseline"].append(base_a)

        for name in candidates:
            a = agg[name]["actual"][-1]
            p = agg[name]["pred"][-1]
            b = agg[name]["baseline"][-1]
            fold_rows.append({
                "fold": fold_id,
                "model": name,
                "mae": _safe_float(mae(a, p)),
                "mase": _safe_float(mase(a, p, b)),
                "actual_sum": _safe_float(float(np.sum(a))),
                "pred_sum": _safe_float(float(np.sum(p))),
                "rows": int(len(a)),
            })

    summary = []
    for name in candidates:
        actual = np.concatenate(agg[name]["actual"]) if agg[name]["actual"] else np.array([])
        pred = np.concatenate(agg[name]["pred"]) if agg[name]["pred"] else np.array([])
        base = np.concatenate(agg[name]["baseline"]) if agg[name]["baseline"] else np.array([])
        summary.append({
            "model": name,
            "mae": _safe_float(mae(actual, pred)),
            "mase": _safe_float(mase(actual, pred, base)),
            "actual_sum": _safe_float(float(np.sum(actual))),
            "pred_sum": _safe_float(float(np.sum(pred))),
            "folds": len(folds),
        })
    # selection: MASE primary when finite, else MAE; no WAPE
    def score(item: dict[str, Any]) -> tuple[float, float]:
        m = item["mase"]
        a = item["mae"]
        m = m if np.isfinite(m) else float("inf")
        a = a if np.isfinite(a) else float("inf")
        return (m, a)
    ranked = sorted(summary, key=score)
    selected = ranked[0]["model"] if ranked else "none"
    return {
        "status": "ok",
        "selected_model": selected,
        "selection_metric_primary": "mase",
        "selection_metric_secondary": "mae",
        "wape_used_for_selection": False,
        "reason": "Выбор по минимальному MASE, затем MAE; WAPE не используется как критерий.",
        "candidates": ranked,
        "folds": fold_rows,
        "n_folds": len(folds),
    }


def _safe_rate(group: pd.DataFrame) -> float:
    gross = float(numeric_series(group["gross_qty"]).fillna(0.0).sum())
    ret = float(numeric_series(group["return_qty"]).fillna(0.0).sum())
    if gross <= 0:
        return 0.0
    return float(np.clip(ret / gross, 0.0, 1.0))


def build_routing_table(
    weekly: pd.DataFrame,
    evaluation: dict[str, Any],
    horizons_path: str = "configs/horizons.yaml",
) -> pd.DataFrame:
    """Строит таблицу маршрутизации возвратов по выбранному классу."""
    horizons = load_config(horizons_path)
    cols = horizons["columns"]
    client_col = cols["client"]
    cat_col = cols["category"]
    selected = str(evaluation.get("selected_model") or "none")
    if weekly.empty:
        return pd.DataFrame(columns=[client_col, cat_col, "model", "return_rate_52w", "return_mean_4w", "calendar_multiplier", "selected"])
    work = weekly.copy()
    work["week_start"] = pd.to_datetime(work["week_start"], errors="coerce")
    rows = []
    now = pd.Timestamp.utcnow().normalize()
    for (client, cat), part in work.groupby([client_col, cat_col], dropna=False):
        p = part.sort_values("week_start")
        rate = _safe_rate(p.tail(52))
        mean_4w = float(numeric_series(p.tail(4)["return_qty"]).fillna(0.0).mean()) if not p.empty else 0.0
        last_date = p["week_start"].max() if not p.empty else now
        mult = float(_calendar_rule(pd.DatetimeIndex([last_date]))[0]) if pd.notna(last_date) else 1.0
        rows.append({
            client_col: client,
            cat_col: cat,
            "model": selected,
            "return_rate_52w": rate,
            "return_mean_4w": mean_4w,
            "calendar_multiplier": mult,
            "selected": True,
            "history_weeks": int(len(p)),
            "gross_sum_52w": float(numeric_series(p.tail(52)["gross_qty"]).fillna(0.0).sum()),
            "return_sum_52w": float(numeric_series(p.tail(52)["return_qty"]).fillna(0.0).sum()),
        })
    return pd.DataFrame(rows)


def run_returns_model_selection(
    *,
    cleaned_fact_path: str = "data/cleaned_fact.parquet",
    excluded_rows_path: str = "data/excluded_rows.parquet",
    output_choice_md: str = "data/returns_model_choice.md",
    output_routing: str = "data/routing_returns.parquet",
    posthoc_report_path: str | None = None,
) -> dict[str, Any]:
    """Выбирает класс модели возвратов и сохраняет артефакты."""
    horizons_path = "configs/horizons.yaml"
    returns = load_return_events(cleaned_fact_path, excluded_rows_path, horizons_path)
    gross = None
    if Path(cleaned_fact_path).is_file():
        gross = read_parquet(cleaned_fact_path)
    weekly = build_weekly_return_series(returns, gross, horizons_path)
    evaluation = evaluate_return_models(weekly, horizons_path)

    posthoc_note = None
    if posthoc_report_path and Path(posthoc_report_path).is_file():
        try:
            import json
            posthoc = json.loads(Path(posthoc_report_path).read_text(encoding="utf-8"))
            posthoc_note = posthoc.get("status")
        except Exception:
            posthoc_note = "unreadable"

    routing = build_routing_table(weekly, evaluation, horizons_path)
    routing_path = write_parquet_atomic(output_routing, routing)

    lines = [
        "# Выбор модели возвратов",
        "",
        f"- Дата: {_iso_now()}",
        f"- Выбранный класс: **{evaluation.get('selected_model')}**",
        f"- Критерий выбора: {evaluation.get('selection_metric_primary')} -> {evaluation.get('selection_metric_secondary')} (WAPE не используется как единственный/основной критерий)",
        f"- Причина: {evaluation.get('reason')}",
        f"- Фолдов: {evaluation.get('n_folds', 0)}",
        f"- Post-hoc аудит: {posthoc_note or 'не передан'}",
        "",
        "## Кандидаты",
        "",
        "| model | MASE | MAE | actual_sum | pred_sum |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in evaluation.get("candidates", []):
        lines.append(
            f"| {item['model']} | {item.get('mase')} | {item.get('mae')} | {item.get('actual_sum')} | {item.get('pred_sum')} |"
        )
    lines += [
        "",
        "## Примечания",
        "",
        "- (a) Доля возвратов от gross по Клиент×Категория: медиана/доля за последние 52 недели.",
        "- (b) Seasonal naive / ETS на ряду возвратов (простая ETS, fallback seasonal naive).",
        "- (c) Календарное правило конца периода: повышенный множитель для конца месяца и 30–31 декабря.",
        "- При недопроходе WAPE_return после исключения post-hoc модель не тюнингуется; выбирается класс решения по MASE/MAE.",
        f"- Артефакт маршрутизации: `{routing_path}`",
    ]
    choice_path = write_text_atomic(output_choice_md, "\n".join(lines) + "\n")
    return {
        "status": evaluation.get("status"),
        "selected_model": evaluation.get("selected_model"),
        "artifacts": {
            "returns_model_choice_md": str(choice_path),
            "routing_returns_parquet": str(routing_path),
        },
        "evaluation": evaluation,
        "rows_returns": int(len(returns)),
        "rows_weekly": int(len(weekly)),
        "rows_routing": int(len(routing)),
    }
