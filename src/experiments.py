from __future__ import annotations

"""Утилиты экспериментов: bootstrap CI, AUC и ablation post-hoc признаков."""

import math
from typing import Any, Callable

import numpy as np
import pandas as pd


def _clean_pair(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.DataFrame({"actual": actual, "predicted": predicted}).apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    return frame["actual"].to_numpy(dtype=float), frame["predicted"].to_numpy(dtype=float)


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    y_true, y_pred = _clean_pair(actual, predicted)
    denom = float(np.abs(y_true).sum())
    if denom == 0:
        return math.nan
    return float(np.abs(y_true - y_pred).sum() / denom)


def paired_bootstrap_delta_wape(
    actual: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    *,
    iterations: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Delta = WAPE(after) - WAPE(before). Отрицательное значение = after лучше."""
    frame = pd.DataFrame({"actual": actual, "before": before, "after": after}).apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        return {"delta": math.nan, "ci_low": math.nan, "ci_high": math.nan}
    y = frame["actual"].to_numpy(dtype=float)
    b = frame["before"].to_numpy(dtype=float)
    a = frame["after"].to_numpy(dtype=float)
    state = int(seed) & 0xFFFFFFFF
    deltas: list[float] = []
    n = len(y)
    for _ in range(max(1, iterations)):
        idx = []
        for _ in range(n):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            idx.append(state % n)
        wb = wape(y[idx], b[idx])
        wa = wape(y[idx], a[idx])
        if not (math.isnan(wb) or math.isnan(wa)):
            deltas.append(float(wa - wb))
    if not deltas:
        delta = wape(y, a) - wape(y, b)
        return {"delta": float(delta), "ci_low": math.nan, "ci_high": math.nan}
    delta = float(wape(y, a) - wape(y, b))
    low, high = np.nanquantile(np.asarray(deltas, dtype=float), [0.025, 0.975])
    return {"delta": delta, "ci_low": float(low), "ci_high": float(high)}


def auc_rank(y_true: np.ndarray, score: np.ndarray) -> float:
    """AUC без sklearn (rank-based). score больше => выше вероятность positive."""
    y = pd.Series(y_true).fillna(0).astype(int).to_numpy()
    s = pd.Series(score).fillna(0).astype(float).to_numpy()
    mask = np.isfinite(s)
    y = y[mask]
    s = s[mask]
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = pd.Series(s).rank(method="average").to_numpy(dtype=float)
    sum_pos = float(ranks[pos].sum())
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def is_post_hoc_feature(name: str, registry: list[dict[str, Any]] | None = None) -> bool:
    registry = registry or []
    by_name = {str(item.get("feature")): item for item in registry}
    entry = by_name.get(name)
    if entry:
        if entry.get("scope") == "post_hoc" or entry.get("available_at") == "observed_after_shipment":
            return True
        src = str(entry.get("source", ""))
    else:
        src = ""
    lowered = name.lower()
    posthoc_tokens = ("posthoc", "shelf_life", "return_amount", "shortfall", "unit_price")
    return any(token in lowered for token in posthoc_tokens) or any(token in src.lower() for token in ("остаточный срок", "причина возврата", "недогруз"))


def is_na_indicator(name: str, posthoc_names: set[str]) -> bool:
    lowered = name.lower()
    if not (lowered.endswith("_is_na") or lowered.endswith("_isna") or lowered.startswith("is_na_") or "_missing" in lowered):
        return False
    base = lowered
    for suf in ("_is_na", "_isna", "_missing"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    for pre in ("is_na_", "missing_"):
        if base.startswith(pre):
            base = base[len(pre):]
    return any(base in p.lower() or p.lower() in base for p in posthoc_names) or "shelf" in base or "return" in base or "shortfall" in base
