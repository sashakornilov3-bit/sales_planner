"""Point-in-time baseline rules for L1 baseline suite (no model changes)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def naive_last(train_y: pd.Series) -> float:
    if train_y.empty:
        return 0.0
    return float(pd.to_numeric(train_y, errors="coerce").fillna(0.0).iloc[-1])


def seasonal_naive(train_dates: pd.Series, train_y: pd.Series, target_date: pd.Timestamp, m: int = 52) -> tuple[float, bool]:
    """Return (prediction, used_fallback)."""
    if train_y.empty:
        return 0.0, True
    y = pd.to_numeric(train_y, errors="coerce").fillna(0.0)
    dates = pd.to_datetime(train_dates)
    lookup = pd.Series(y.to_numpy(), index=dates.to_numpy())
    # last available same seasonal position
    k = 1
    while m * k <= 10_000:
        cand = target_date - pd.Timedelta(weeks=m * k)
        if cand < dates.min():
            break
        if cand in lookup.index:
            val = lookup.loc[cand]
            if isinstance(val, pd.Series):
                val = val.iloc[-1]
            return float(val), False
        k += 1
    return naive_last(y), True


def moving_average(train_y: pd.Series, w: int) -> float:
    y = pd.to_numeric(train_y, errors="coerce").fillna(0.0)
    if y.empty:
        return 0.0
    return float(y.tail(w).mean())


def moving_median(train_y: pd.Series, w: int) -> float:
    y = pd.to_numeric(train_y, errors="coerce").fillna(0.0)
    if y.empty:
        return 0.0
    return float(y.tail(w).median())


def croston(train_y: pd.Series, alpha: float = 0.1, debias: bool = False) -> float:
    vals = pd.to_numeric(train_y, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(vals) == 0:
        return 0.0
    nonzero = vals[vals > 0]
    z = float(nonzero[0]) if len(nonzero) else 0.0
    p = 1.0
    q = 1
    for v in vals:
        if v > 0:
            z = z + alpha * (v - z)
            p = p + alpha * (q - p)
            q = 1
        else:
            q += 1
    f = z / p if p > 0 else 0.0
    if debias:
        f = f * (1 - alpha / 2)
    return float(max(0.0, f))


def tsb(train_y: pd.Series, alpha: float = 0.1, beta: float = 0.1) -> float:
    vals = pd.to_numeric(train_y, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(vals) == 0:
        return 0.0
    nonzero = vals[vals > 0]
    z = float(nonzero[0]) if len(nonzero) else 0.0
    p = 0.1 if len(nonzero) else 0.0
    for v in vals:
        if v > 0:
            z = z + alpha * (v - z)
            p = p + beta * (1 - p)
        else:
            p = p + beta * (0 - p)
    return float(max(0.0, p * z))


def in_sample_naive_lag1_mae(train_y: pd.Series) -> float:
    y = pd.to_numeric(train_y, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(y) < 2:
        return float("nan")
    return float(np.mean(np.abs(y[1:] - y[:-1])))
