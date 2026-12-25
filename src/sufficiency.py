from __future__ import annotations

"""Проверка достаточности истории для ML/ETS режимов."""

import json
from typing import Any

import pandas as pd

from ml.features import panel_frequency
from storage import (
    datetime_series,
    load_config,
    load_yaml_config,
    numeric_series,
    read_fact,
    resolve_writable,
    write_json_atomic,
)

DAILY_LAGS = (7, 14, 21, 28, 35, 42)
WEEKLY_LAGS = (1, 2, 3, 4, 6, 8, 12)
YEARLY_LAG_DAYS = 364
YEARLY_LAG_WEEKS = 52

REGIMES = {
    "full": {
        "mode": "full",
        "min_days": 730,
        "allow_yearly_lag": True,
        "allow_weekly_seasonal_indices": True,
        "allow_ets_yearly_seasonality": True,
        "ml_allowed": True,
    },
    "weekly_only": {
        "mode": "weekly_only",
        "min_days": 392,
        "allow_yearly_lag": False,
        "allow_weekly_seasonal_indices": True,
        "allow_ets_yearly_seasonality": False,
        "ml_allowed": True,
    },
    "ets_only": {
        "mode": "ets_only",
        "min_days": 0,
        "allow_yearly_lag": False,
        "allow_weekly_seasonal_indices": False,
        "allow_ets_yearly_seasonality": False,
        "ml_allowed": False,
    },
}


def _iso(value: pd.Timestamp | None) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).normalize().strftime("%Y-%m-%d")


def _week_start(series: pd.Series) -> pd.Series:
    dates = datetime_series(series)
    return (dates - pd.to_timedelta(dates.dt.day_of_week % 7, unit="D")).dt.normalize()


def build_history_coverage(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Строит недельное покрытие истории и разрывы."""
    date_col = config["columns"]["date"]
    qty_col = config["columns"].get("qty", "Отгружено шт")
    if date_col not in frame.columns:
        raise ValueError(f"В данных отсутствует колонка даты: {date_col}")
    dates = datetime_series(frame[date_col]).dropna()
    if dates.empty:
        return {
            "status": "empty",
            "date_min": None,
            "date_max": None,
            "calendar_days": 0,
            "unique_days": 0,
            "week_coverage": [],
            "missing_weeks": [],
            "gaps": [],
            "coverage_ratio": 0.0,
        }
    work = frame.copy()
    work[date_col] = datetime_series(work[date_col])
    work = work[work[date_col].notna()].copy()
    qty = numeric_series(work[qty_col]).fillna(0.0) if qty_col in work.columns else pd.Series(0.0, index=work.index)
    work["_week"] = _week_start(work[date_col])
    start = work["_week"].min()
    end = work["_week"].max()
    full_weeks = pd.date_range(start, end, freq="W-MON")
    grouped = work.groupby("_week", dropna=False)
    rows = []
    present = set()
    for week, part in grouped:
        if pd.isna(week):
            continue
        week_ts = pd.Timestamp(week).normalize()
        present.add(week_ts)
        part_qty = numeric_series(part[qty_col]).fillna(0.0) if qty_col in part.columns else pd.Series(0.0, index=part.index)
        rows.append(
            {
                "week_start": _iso(week_ts),
                "week_end": _iso(week_ts + pd.Timedelta(days=6)),
                "rows": int(len(part)),
                "unique_days": int(datetime_series(part[date_col]).dt.normalize().nunique()),
                "positive_qty_rows": int((part_qty > 0).sum()),
                "qty_sum": float(part_qty.sum()),
            }
        )
    rows_by_week = {item["week_start"]: item for item in rows}
    coverage = []
    missing_weeks = []
    for week in full_weeks:
        key = _iso(week)
        item = rows_by_week.get(key)
        if item is None:
            missing_weeks.append(key)
            coverage.append(
                {
                    "week_start": key,
                    "week_end": _iso(week + pd.Timedelta(days=6)),
                    "rows": 0,
                    "unique_days": 0,
                    "positive_qty_rows": 0,
                    "qty_sum": 0.0,
                    "present": False,
                }
            )
        else:
            coverage.append({**item, "present": True})

    unique_days = int(dates.dt.normalize().nunique())
    calendar_days = int((dates.max().normalize() - dates.min().normalize()).days) + 1
    gaps = []
    ordered = sorted(pd.Timestamp(day).normalize() for day in dates.dt.normalize().unique())
    for prev, cur in zip(ordered, ordered[1:]):
        gap_days = int((cur - prev).days) - 1
        if gap_days > 7:
            gaps.append(
                {
                    "from": _iso(prev),
                    "to": _iso(cur),
                    "gap_days": gap_days,
                }
            )
    coverage_ratio = float((len(full_weeks) - len(missing_weeks)) / max(len(full_weeks), 1))
    continuity_2022_2024 = True
    requested_start = pd.Timestamp("2022-01-01")
    requested_end = pd.Timestamp("2024-12-31")
    observed_start = dates.min().normalize()
    observed_end = dates.max().normalize()
    covers_2022_2024 = observed_start <= requested_start and observed_end >= requested_end
    missing_in_2022_2024 = [
        week for week in missing_weeks
        if requested_start <= pd.Timestamp(week) <= requested_end
    ]
    continuity_2022_2024 = covers_2022_2024 and not missing_in_2022_2024
    return {
        "status": "ok",
        "date_min": _iso(observed_start),
        "date_max": _iso(observed_end),
        "calendar_days": calendar_days,
        "unique_days": unique_days,
        "weeks_total": int(len(full_weeks)),
        "weeks_present": int(len(full_weeks) - len(missing_weeks)),
        "weeks_missing": int(len(missing_weeks)),
        "coverage_ratio": coverage_ratio,
        "week_coverage": coverage,
        "missing_weeks": missing_weeks,
        "gaps": gaps,
        "continuity_2022_2024": continuity_2022_2024,
        "covers_2022_2024": covers_2022_2024,
        "missing_weeks_2022_2024": missing_in_2022_2024[:52],
    }


def select_regime(calendar_days: int, *, allow_override: bool = False, override_mode: str | None = None) -> dict[str, Any]:
    """Выбирает режим по порогам достаточности истории."""
    if allow_override and override_mode:
        mode = str(override_mode).strip().lower()
        if mode not in REGIMES:
            raise ValueError(f"Неизвестный режим sufficiency: {override_mode}")
        selected = dict(REGIMES[mode])
        selected["override_applied"] = True
        return selected
    if calendar_days >= 730:
        selected = dict(REGIMES["full"])
    elif calendar_days >= 392:
        selected = dict(REGIMES["weekly_only"])
    else:
        selected = dict(REGIMES["ets_only"])
    selected["override_applied"] = False
    return selected


def _yearly_lags(config: dict[str, Any]) -> tuple[int, int]:
    """Возвращает актуальный и устаревший годовой лаг для частоты панели."""
    if panel_frequency(config) == "W":
        return YEARLY_LAG_WEEKS, YEARLY_LAG_DAYS
    return YEARLY_LAG_DAYS, YEARLY_LAG_WEEKS


def _default_lags(config: dict[str, Any]) -> list[int]:
    """Возвращает базовые лаги для частоты панели."""
    return list(WEEKLY_LAGS if panel_frequency(config) == "W" else DAILY_LAGS)


def build_sufficiency_verdict(
    coverage: dict[str, Any],
    *,
    override_mode: str | None = None,
    override_basis: str | None = None,
) -> dict[str, Any]:
    """Формирует итоговый вердикт достаточности истории."""
    calendar_days = int(coverage.get("calendar_days") or 0)
    allow_override = bool(override_mode and override_basis)
    regime = select_regime(calendar_days, allow_override=allow_override, override_mode=override_mode)
    warnings: list[str] = []
    if regime["mode"] == "weekly_only":
        warnings.append(
            "Истории 392..729 дней: годовой лаг и годовая сезонность отключены; "
            "используется недельная сезонность."
        )
    elif regime["mode"] == "ets_only":
        warnings.append(
            "Истории <392 дней: ML заблокирован, разрешён только ETS/базовый режим."
        )
    if not coverage.get("continuity_2022_2024", False):
        warnings.append("Непрерывность 2022→2024 не подтверждена (есть разрывы или неполное покрытие).")
    if override_mode and not override_basis:
        raise ValueError("Ослабление порогов sufficiency требует basis в registry.decisions/явном основании")
    verdict = {
        "status": "ok",
        "calendar_days": calendar_days,
        "date_min": coverage.get("date_min"),
        "date_max": coverage.get("date_max"),
        "continuity_2022_2024": bool(coverage.get("continuity_2022_2024", False)),
        "covers_2022_2024": bool(coverage.get("covers_2022_2024", False)),
        "selected_mode": regime["mode"],
        "regime": regime,
        "thresholds": {
            "full_min_days": 730,
            "weekly_only_min_days": 392,
            "ets_only_below_days": 392,
        },
        "warnings": warnings,
        "override": {
            "requested_mode": override_mode,
            "basis": override_basis,
            "applied": bool(regime.get("override_applied")),
        },
    }
    return verdict


def apply_sufficiency_to_model_config(config: dict[str, Any], verdict: dict[str, Any]) -> dict[str, Any]:
    """Применяет режим sufficiency к ML-конфигу без изменения исходного файла."""
    result = json.loads(json.dumps(config))
    regime = verdict.get("regime", {})
    frequency = panel_frequency(result)
    yearly_lag, obsolete_lag = _yearly_lags(result)
    features = dict(result.get("features") or {})
    explicit = features.get("allow_yearly_lag")
    allow_yearly = (
        bool(regime.get("allow_yearly_lag")) if explicit is None else bool(explicit)
    )
    lags = [int(x) for x in features.get("lags", _default_lags(result))]
    lags = [lag for lag in lags if lag != obsolete_lag]
    if allow_yearly:
        if yearly_lag not in lags:
            lags.append(yearly_lag)
    else:
        lags = [lag for lag in lags if lag != yearly_lag]
    features["lags"] = sorted(set(lags))
    features["allow_yearly_lag"] = allow_yearly
    features["allow_weekly_seasonal_indices"] = bool(regime.get("allow_weekly_seasonal_indices"))
    result["features"] = features
    result.setdefault("sufficiency", {})
    result["sufficiency"] = {
        "mode": regime.get("mode"),
        "panel_frequency": frequency,
        "yearly_lag": yearly_lag,
        "calendar_days": verdict.get("calendar_days"),
        "continuity_2022_2024": verdict.get("continuity_2022_2024"),
        "ml_allowed": bool(regime.get("ml_allowed", True)),
        "ets_yearly_seasonality": bool(regime.get("allow_ets_yearly_seasonality")),
        "allow_yearly_lag": allow_yearly,
        "yearly_lag_explicit": explicit is not None,
    }
    model = dict(result.get("model") or {})
    model["ml_allowed"] = bool(regime.get("ml_allowed", True))
    result["model"] = model
    return result


def load_sufficiency_override(config: dict[str, Any]) -> dict[str, str | None]:
    """Читает последнее решение об ослаблении порогов из registry.decisions."""
    db_path = resolve_writable(str(config.get("paths", {}).get("registry", "data/registry.sqlite")))
    if not db_path.is_file():
        return {"mode": None, "basis": None}
    import sqlite3

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT decision, basis FROM decisions ORDER BY id DESC"
        ).fetchall()
    finally:
        conn.close()
    for row in rows:
        decision = str(row["decision"] or "")
        if decision.startswith("SUFFICIENCY_OVERRIDE_"):
            mode = decision.removeprefix("SUFFICIENCY_OVERRIDE_").strip().lower()
            basis = str(row["basis"] or "").strip() or None
            return {"mode": mode, "basis": basis}
    return {"mode": None, "basis": None}


def run_sufficiency(
    input_path: str | None = None,
    config_path: str = "configs/model.yaml",
    as_of: str | None = None,
) -> dict[str, Any]:
    """Считает покрытие истории и сохраняет артефакты sufficiency."""
    config = load_yaml_config(config_path, required=("paths", "data"))
    horizons = load_config("configs/horizons.yaml")
    source = input_path or str(config.get("data", {}).get("input") or config["paths"].get("cleaned_fact"))
    frame = read_fact(source, horizons)
    if as_of and str(as_of).lower() != "auto":
        dates = datetime_series(frame[horizons["columns"]["date"]])
        frame = frame[dates <= pd.Timestamp(as_of).normalize()].copy()
    coverage = build_history_coverage(frame, horizons)
    override = load_sufficiency_override(config)
    verdict = build_sufficiency_verdict(
        coverage,
        override_mode=override.get("mode"),
        override_basis=override.get("basis"),
    )
    coverage_path = write_json_atomic("data/history_coverage.json", coverage)
    verdict_path = write_json_atomic("data/sufficiency_verdict.json", verdict)
    return {
        "title": "Проверка достаточности истории",
        "coverage": coverage,
        "verdict": verdict,
        "artifacts": {
            "history_coverage": str(coverage_path),
            "sufficiency_verdict": str(verdict_path),
        },
        "warnings": list(verdict.get("warnings", [])),
        "metadata": {
            "selected_mode": verdict.get("selected_mode"),
            "calendar_days": verdict.get("calendar_days"),
            "continuity_2022_2024": verdict.get("continuity_2022_2024"),
        },
    }
