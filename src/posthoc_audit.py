from __future__ import annotations

"""Ablation-аудит post-hoc признаков для gross/return моделей run_id."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.features import (
    DATE,
    ENTITY_KEYS,
    TARGET,
    add_nonpromo_demand,
    build_features,
    categorical_columns,
    feature_columns,
    limit_entities,
    parse_as_of,
    prepare_panel,
    primary_target_name,
    promo_mode,
    promo_scenario,
    read_ml_fact,
    resolve_metric_column,
    return_policy,
)
from ml.hierarchical import aggregate_weekly_frame, is_hierarchical, smooth_nonpromo_demand
from ml.splits import select_fold
from ml.train import _fit_model, _predict_model, _reconcile_predictions, _stratified_sample
from src.experiments import auc_rank, is_na_indicator, is_post_hoc_feature, paired_bootstrap_delta_wape, wape
from src.registry import add_decision
from storage import load_yaml_config, read_json, read_parquet, resolve_writable, write_json_atomic, write_text_atomic


def _resolve_run_id(run_id: str | None, paths: dict[str, Any]) -> str:
    if run_id:
        return run_id
    latest = read_json(str(paths["latest_model"]))
    value = latest.get("run_id") if isinstance(latest, dict) else None
    if not value:
        raise ValueError("В latest_model.json нет run_id")
    return str(value)


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _load_model(path: Path):
    import lightgbm as lgb

    if not path.is_file():
        raise ValueError(f"Файл модели не найден: {path}")
    return lgb.Booster(model_file=str(path))


def _importance_frame(model: Any, columns: list[str], registry: list[dict[str, Any]]) -> list[dict[str, Any]]:
    names = list(model.feature_name()) if hasattr(model, "feature_name") else list(columns)
    gains = model.feature_importance(importance_type="gain") if hasattr(model, "feature_importance") else []
    splits = model.feature_importance(importance_type="split") if hasattr(model, "feature_importance") else []
    by_name = {str(item.get("feature")): item for item in registry}
    posthoc_names = {
        str(item.get("feature"))
        for item in registry
        if item.get("scope") == "post_hoc" or item.get("available_at") == "observed_after_shipment"
    }
    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(names):
        entry = by_name.get(name, {})
        posthoc = is_post_hoc_feature(name, registry)
        na_indicator = is_na_indicator(name, posthoc_names)
        rows.append(
            {
                "feature": name,
                "importance_gain": float(gains[idx]) if idx < len(gains) else 0.0,
                "importance_split": int(splits[idx]) if idx < len(splits) else 0,
                "source": entry.get("source"),
                "scope": entry.get("scope"),
                "available_at": entry.get("available_at"),
                "is_post_hoc": bool(posthoc),
                "is_na_indicator": bool(na_indicator),
                "posthoc_related": bool(posthoc or na_indicator),
            }
        )
    rows.sort(key=lambda item: (-float(item["importance_gain"]), str(item["feature"])))
    return rows


def _resolve_shelf_column(frame: pd.DataFrame, requested: str) -> str | None:
    aliases = [requested, "Остаточный срок годности %", "Остаточный срок годности, %"]
    for name in aliases:
        if name in frame.columns:
            return name
    for name in frame.columns:
        lowered = str(name).lower().replace(",", " ").replace("  ", " ").strip()
        if "остаточный срок годности" in lowered:
            return str(name)
    return None


def _is_missing_value(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.isna()
    text = series.astype("string").str.strip().str.lower()
    return series.isna() | text.isin({"", "-", "nan", "none", "nat", "<na>"})


def _missingness_test(cleaned: pd.DataFrame, excluded: pd.DataFrame | None = None) -> dict[str, Any]:
    requested = "Остаточный срок годности, %"
    frames: list[pd.DataFrame] = []
    if not cleaned.empty:
        part = cleaned.copy()
        part["_source"] = "cleaned_fact"
        frames.append(part)
    if excluded is not None and not excluded.empty:
        part = excluded.copy()
        part["_source"] = "excluded_rows"
        frames.append(part)
    if not frames:
        return {
            "column": requested,
            "status": "missing_data",
            "auc_is_return_by_missing": math.nan,
            "rows": 0,
            "missing_rows": 0,
            "return_rows": 0,
            "excluded": False,
            "reason": "нет данных для missingness-теста",
        }
    frame = pd.concat(frames, ignore_index=True, sort=False)
    shelf_col = _resolve_shelf_column(frame, requested)
    if shelf_col is None:
        return {
            "column": requested,
            "status": "missing_column",
            "auc_is_return_by_missing": math.nan,
            "rows": int(len(frame)),
            "missing_rows": 0,
            "return_rows": 0,
            "excluded": False,
            "reason": "колонка отсутствует в cleaned_fact/excluded_rows; тест не применим",
        }
    qty_col = "Отгружено шт" if "Отгружено шт" in frame.columns else ("Отгружено, шт" if "Отгружено, шт" in frame.columns else None)
    if qty_col is None:
        return {
            "column": shelf_col,
            "status": "missing_qty",
            "auc_is_return_by_missing": math.nan,
            "rows": int(len(frame)),
            "missing_rows": int(_is_missing_value(frame[shelf_col]).sum()),
            "return_rows": 0,
            "excluded": False,
            "reason": "нет колонки отгрузки для определения возврата",
        }
    missing = _is_missing_value(frame[shelf_col]).astype(int).to_numpy()
    qty = pd.to_numeric(frame[qty_col], errors="coerce").fillna(0.0)
    is_return = (qty < 0).astype(int).to_numpy()
    auc = auc_rank(is_return, missing)
    excluded_flag = bool(math.isfinite(auc) and auc > 0.7)
    return {
        "column": shelf_col,
        "status": "ok",
        "auc_is_return_by_missing": _safe_float(auc),
        "rows": int(len(frame)),
        "missing_rows": int(missing.sum()),
        "filled_rows": int((missing == 0).sum()),
        "return_rows": int((is_return == 1).sum()),
        "missing_rate": _safe_float(float(missing.mean()) if len(missing) else math.nan),
        "return_rate": _safe_float(float(is_return.mean()) if len(is_return) else math.nan),
        "excluded": excluded_flag,
        "reason": "AUC > 0.7: пропуск поля предсказывает возврат" if excluded_flag else "AUC <= 0.7 или недостаточно данных",
    }


def _target_for_model(role: str, policy: str, scenario: str) -> str:
    if role == "return":
        return "y_return"
    if role == "gross":
        return "y_gross"
    if scenario == "none" and policy != "net":
        return "y_nonpromo"
    return TARGET


def _actual_for_model(test: pd.DataFrame, role: str, policy: str, scenario: str) -> np.ndarray:
    target = _target_for_model(role, policy, scenario)
    if target in test.columns:
        col = target
    elif role == "return" and "y_true_return" in test.columns:
        col = "y_true_return"
    elif role == "gross" and "y_true_gross" in test.columns:
        col = "y_true_gross"
    elif scenario == "none" and "y_nonpromo" in test.columns:
        col = "y_nonpromo"
    else:
        col = TARGET
    return pd.to_numeric(test.get(col, 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)


def _load_run_config(run_dir: Path, config_path: str) -> dict[str, Any]:
    snapshot = run_dir / "config_snapshot.yaml"
    path = snapshot if snapshot.is_file() else Path(config_path)
    return load_yaml_config(str(path), required=("paths", "data", "target", "validation", "features"))


def _hash_frame(frame: pd.DataFrame) -> str:
    import hashlib

    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="uint64")
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def _reconstruct_training_frame(
    config: dict[str, Any],
    metadata: dict[str, Any],
    *,
    input_path_override: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], list[str], list[str], dict[str, Any]]:
    horizons = load_yaml_config("configs/horizons.yaml", required=("horizons", "defaults"))
    metric = str(metadata.get("metric") or config["data"].get("metric", "units"))
    as_of = parse_as_of(metadata.get("as_of") or config["data"]["as_of"])
    seed = int(metadata.get("seed", config.get("model", {}).get("seed", 42)))
    source = input_path_override or str(metadata.get("data_input") or config["data"].get("input"))
    frame = read_ml_fact(source, horizons, config, metric)
    hierarchical = is_hierarchical(config)
    if hierarchical:
        frame = aggregate_weekly_frame(frame, horizons, config, metric, as_of)
    frame, entity_sampling = limit_entities(frame, config, seed)
    panel = prepare_panel(frame, horizons, config, metric, as_of)
    scenario = promo_scenario(config)
    policy = return_policy(config)
    target_name = primary_target_name(config)
    if target_name not in panel.columns:
        panel[target_name] = pd.to_numeric(panel.get(TARGET, 0.0), errors="coerce").fillna(0.0)
    panel["_target_actual"] = pd.to_numeric(panel[target_name], errors="coerce").fillna(0.0)
    panel[TARGET] = pd.to_numeric(panel[target_name], errors="coerce").fillna(0.0)
    if scenario == "none" and not (hierarchical and not smooth_nonpromo_demand(config)):
        panel[TARGET] = add_nonpromo_demand(panel, config)
    training_full, registry = build_features(panel, horizons, config, metric)
    cutoff = as_of - pd.Timedelta(days=int(config["target"].get("censoring_days", 7)))
    lags = list(config.get("features", {}).get("lags", [7]))
    minimal_lag = max(int(lag) for lag in lags) if lags else 1
    ready_column = f"lag_{minimal_lag}"
    training = training_full[training_full[DATE] <= cutoff].copy()
    if ready_column in training.columns:
        training = training[training[ready_column].notna()].copy()
    if scenario == "none":
        if "is_promo" in training.columns:
            training = training[training["is_promo"].fillna(0).eq(0)].copy()
        if "y_nonpromo" in training.columns:
            training = training[training["y_nonpromo"].notna()].copy()
    training = training[training[TARGET].notna()].reset_index(drop=True)
    training, row_sampling = _stratified_sample(training, config, seed)
    columns = feature_columns(training, registry)
    categorical = categorical_columns(registry)
    hash_target = "_target_actual" if "_target_actual" in training.columns else TARGET
    data_hash = _hash_frame(training[[*ENTITY_KEYS, DATE, hash_target]].sort_values([*ENTITY_KEYS, DATE]))
    sampling = row_sampling if row_sampling.get("illustrative") else entity_sampling
    info = {
        "source": source,
        "metric": metric,
        "as_of": as_of.strftime("%Y-%m-%d"),
        "seed": seed,
        "rows": int(len(training)),
        "data_hash": data_hash,
        "sampling": sampling,
        "promo_scenario": scenario,
        "return_policy": policy,
    }
    return training, info, columns, categorical, {"registry": registry}


def _retrain_without_posthoc(
    *,
    config: dict[str, Any],
    features: pd.DataFrame,
    folds: list[dict[str, Any]],
    metadata: dict[str, Any],
    role: str,
    columns: list[str],
    categorical: list[str],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    policy = str(metadata.get("return_policy", config.get("target", {}).get("return_policy", "exclude_gross")))
    scenario = str(metadata.get("promo_scenario", config.get("forecast", {}).get("promo_scenario", "none")))
    target_name = _target_for_model(role, policy, scenario)
    if target_name not in features.columns:
        if role == "gross" and TARGET in features.columns:
            target_name = TARGET
        elif role == "return":
            raise ValueError(f"Для роли return нет колонки {target_name} в данных аудита")
    params = dict(metadata.get("params") or {})
    rows: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []
    clip_negative = not (policy == "net" and role != "return")
    for fold in folds:
        train_part, test_part = select_fold(features, fold, DATE)
        if train_part.empty or test_part.empty:
            continue
        model = _fit_model(train_part, columns, categorical, params, seed, target_name=target_name, config=config)
        pred, clip_stats = _predict_model(model, test_part, columns, categorical, clip_negative=clip_negative)
        # reconcile only when original flow did it (non-separate, scenario none)
        if scenario == "none" and policy != "separate":
            pred, reconciled = _reconcile_predictions(pred, train_part, test_part, config)
        else:
            reconciled = False
        actual = _actual_for_model(test_part, role, policy, scenario)
        out = test_part[[*ENTITY_KEYS, DATE]].copy()
        out["fold"] = int(fold["fold"])
        out["y_true"] = actual
        out["y_pred"] = pred
        out["_reconciled"] = bool(reconciled)
        rows.append(out)
        fold_metrics.append(
            {
                "fold": int(fold["fold"]),
                "rows": int(len(out)),
                "wape": _safe_float(wape(actual, pred)),
                "actual_sum": _safe_float(float(np.sum(actual))),
                "pred_sum": _safe_float(float(np.sum(pred))),
                "clipping": clip_stats,
                "target": target_name,
            }
        )
    if not rows:
        raise ValueError(f"Не удалось переобучить модель {role}: нет валидных фолдов")
    pred_df = pd.concat(rows, ignore_index=True)
    summary = {
        "role": role,
        "target": target_name,
        "folds": fold_metrics,
        "wape": _safe_float(wape(pred_df["y_true"].to_numpy(), pred_df["y_pred"].to_numpy())),
    }
    return pred_df, summary


def _model_specs(run_dir: Path, metadata: dict[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    policy = str(metadata.get("return_policy", "exclude_gross"))
    gross = run_dir / "gross" / "model.txt"
    ret = run_dir / "return" / "model.txt"
    if gross.is_file() or ret.is_file() or policy == "separate":
        if gross.is_file():
            specs.append({"role": "gross", "path": gross})
        elif (run_dir / "model.txt").is_file():
            specs.append({"role": "gross", "path": run_dir / "model.txt"})
        if ret.is_file():
            specs.append({"role": "return", "path": ret})
        elif (run_dir / "model_return.txt").is_file():
            specs.append({"role": "return", "path": run_dir / "model_return.txt"})
        else:
            specs.append({"role": "return", "path": run_dir / "return" / "model.txt", "missing": True})
    else:
        specs.append({"role": "gross", "path": run_dir / "model.txt"})
    return specs


def _collect_feature_lists(model: Any, metadata: dict[str, Any], registry: list[dict[str, Any]]) -> dict[str, Any]:
    columns = list(metadata.get("feature_columns") or model.feature_name())
    importance = _importance_frame(model, columns, registry)
    posthoc = [row["feature"] for row in importance if row["is_post_hoc"]]
    na_inds = [row["feature"] for row in importance if row["is_na_indicator"]]
    return {
        "feature_list": columns,
        "feature_count": len(columns),
        "feature_importance": importance,
        "post_hoc_features": posthoc,
        "na_indicator_features": na_inds,
    }


def run_posthoc_ablation(
    run_id: str | None = None,
    config_path: str = "configs/model.yaml",
    *,
    cleaned_fact_path: str | None = None,
    seed: int = 42,
    bootstrap_iterations: int = 1000,
) -> dict[str, Any]:
    """Аудит post-hoc признаков и ablation-переобучение без них."""
    base_config = load_yaml_config(config_path, required=("paths", "data", "target", "validation", "features"))
    paths = base_config["paths"]
    selected = _resolve_run_id(run_id, paths)
    run_dir = resolve_writable(f"{paths['models']}/{selected}")
    metadata = read_json(f"{paths['models']}/{selected}/metadata.json")
    config = _load_run_config(run_dir, config_path)
    # keep current output paths, but use run config for data/model semantics
    config["paths"] = {**config.get("paths", {}), **paths}
    registry_payload = read_json(f"{paths['models']}/{selected}/feature_registry.json")
    folds_payload = read_json(f"{paths['models']}/{selected}/folds.json")
    folds = list(folds_payload.get("folds", []))
    registry = list(registry_payload.get("features", []))

    training_features, recon_info, columns, categorical, extra = _reconstruct_training_frame(
        config, metadata
    )
    # sanity: keep registry from run if available
    if not registry:
        registry = list(extra.get("registry", []))

    cleaned_fact = cleaned_fact_path or str(config["paths"].get("cleaned_fact", "data/cleaned_fact.parquet"))
    try:
        fact = read_parquet(cleaned_fact)
    except Exception:
        fact = pd.DataFrame()
    excluded = None
    try:
        excluded_path = str(config["paths"].get("excluded_rows", "data/excluded_rows.parquet"))
        if Path(excluded_path).is_file():
            excluded = read_parquet(excluded_path)
    except Exception:
        excluded = None
    missingness = _missingness_test(fact, excluded)

    specs = _model_specs(run_dir, metadata)
    model_reports: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    any_leakage = False

    for spec in specs:
        role = spec["role"]
        if spec.get("missing") or not Path(spec["path"]).is_file():
            report = {
                "role": role,
                "model_path": str(spec["path"]),
                "status": "MISSING_MODEL",
                "reason": "модель не найдена; аудит роли невозможен",
                "feature_list": list(metadata.get("feature_columns") or []),
                "feature_count": len(list(metadata.get("feature_columns") or [])),
                "feature_importance": [],
                "post_hoc_features": [],
                "na_indicator_features": [],
            }
            model_reports.append(report)
            decisions.append(
                {
                    "run_id": selected,
                    "model_role": role,
                    "status": "MISSING_MODEL",
                    "delta_wape": {"delta": math.nan, "ci_low": math.nan, "ci_high": math.nan},
                    "excluded_features": [],
                    "missingness": missingness,
                }
            )
            continue

        model = _load_model(Path(spec["path"]))
        before = _collect_feature_lists(model, metadata, registry)
        pred_path = run_dir / "fold_predictions.parquet"
        preds = read_parquet(str(pred_path)) if pred_path.is_file() else pd.DataFrame()
        if preds.empty:
            raise ValueError("fold_predictions.parquet не найден: невозможно сравнить до/после")
        policy = str(metadata.get("return_policy", config.get("target", {}).get("return_policy", "exclude_gross")))
        scenario = str(metadata.get("promo_scenario", config.get("forecast", {}).get("promo_scenario", "none")))
        if role == "return":
            y_true_col = "y_true_return" if "y_true_return" in preds.columns else "y_true"
            y_pred_col = "y_pred_return" if "y_pred_return" in preds.columns else None
        elif role == "gross":
            y_true_col = "y_true_gross" if "y_true_gross" in preds.columns else "y_true"
            y_pred_col = "y_pred_gross" if "y_pred_gross" in preds.columns else ("y_pred" if policy != "separate" else None)
        else:
            y_true_col = "y_true"
            y_pred_col = "y_pred"
        if y_pred_col is None or y_pred_col not in preds.columns:
            y_pred_col = "y_pred" if "y_pred" in preds.columns else None
        if y_true_col not in preds.columns or y_pred_col is None:
            model_reports.append({"role": role, **before, "baseline": {"status": "missing_prediction_columns", "y_true_col": y_true_col, "y_pred_col": y_pred_col}})
            continue
        base_actual = pd.to_numeric(preds[y_true_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        base_pred = pd.to_numeric(preds[y_pred_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        baseline_wape = _safe_float(wape(base_actual, base_pred))

        posthoc_set = set(before["post_hoc_features"]) | set(before["na_indicator_features"])
        excluded_features = sorted(posthoc_set)
        if missingness.get("excluded"):
            for col in before["feature_list"]:
                low = str(col).lower()
                if "shelf_life" in low or "остаточный срок годности" in low:
                    if col not in excluded_features:
                        excluded_features.append(col)
            for c in before["feature_list"]:
                if is_na_indicator(c, set(excluded_features) | {"shelf_life", "posthoc_shelf_life"}):
                    if c not in excluded_features:
                        excluded_features.append(c)
            excluded_features = sorted(set(excluded_features))

        ablation_columns = [c for c in before["feature_list"] if c not in set(excluded_features)]
        ablation_categorical = [c for c in list(metadata.get("categorical_features") or categorical) if c in ablation_columns]
        if not ablation_columns:
            raise ValueError(f"После исключения post-hoc не осталось признаков для роли {role}")

        retrained, retrain_summary = _retrain_without_posthoc(
            config=config,
            features=training_features,
            folds=folds,
            metadata=metadata,
            role=role,
            columns=ablation_columns,
            categorical=ablation_categorical,
            seed=int(metadata.get("seed", seed)),
        )
        compare = preds[[*ENTITY_KEYS, DATE, "fold", y_true_col, y_pred_col]].copy()
        compare = compare.rename(columns={y_true_col: "y_true_before", y_pred_col: "y_pred_before"})
        merged = compare.merge(retrained, on=[*ENTITY_KEYS, DATE, "fold"], how="inner")
        if merged.empty:
            # fallback by fold then position
            merged_parts = []
            for fold_id, left in compare.groupby("fold", sort=True):
                right = retrained[retrained["fold"] == fold_id].reset_index(drop=True)
                left = left.reset_index(drop=True)
                n = min(len(left), len(right))
                if n == 0:
                    continue
                part = right.iloc[:n].copy()
                part["y_true_before"] = left.iloc[:n]["y_true_before"].to_numpy()
                part["y_pred_before"] = left.iloc[:n]["y_pred_before"].to_numpy()
                merged_parts.append(part)
            merged = pd.concat(merged_parts, ignore_index=True) if merged_parts else pd.DataFrame()
        if merged.empty:
            raise ValueError(f"Не удалось сопоставить baseline и ablation прогнозы для роли {role}")
        delta = paired_bootstrap_delta_wape(
            merged["y_true_before"].to_numpy(dtype=float),
            merged["y_pred_before"].to_numpy(dtype=float),
            merged["y_pred"].to_numpy(dtype=float),
            iterations=bootstrap_iterations,
            seed=seed,
        )
        after_wape = _safe_float(wape(merged["y_true"].to_numpy(dtype=float), merged["y_pred"].to_numpy(dtype=float)))
        before_wape_cmp = _safe_float(wape(merged["y_true_before"].to_numpy(dtype=float), merged["y_pred_before"].to_numpy(dtype=float)))
        ci_low = delta.get("ci_low", math.nan)
        material = (math.isfinite(delta.get("delta", math.nan)) and float(delta["delta"]) > 0.005) or (math.isfinite(ci_low) and float(ci_low) > 0)
        leakage_suspected = bool(material and len(excluded_features) > 0)
        any_leakage = any_leakage or leakage_suspected
        decision = {
            "run_id": selected,
            "model_role": role,
            "status": "LEAKAGE_SUSPECTED" if leakage_suspected else "OK",
            "delta_wape": delta,
            "before_wape": before_wape_cmp,
            "after_wape_no_posthoc": after_wape,
            "excluded_features": excluded_features,
            "missingness": missingness,
        }
        decisions.append(decision)
        model_reports.append(
            {
                "role": role,
                "model_path": str(spec["path"]),
                **before,
                "baseline": {
                    "y_true_col": y_true_col,
                    "y_pred_col": y_pred_col,
                    "rows": int(len(preds)),
                    "wape": baseline_wape,
                },
                "ablation": {
                    "excluded_features": excluded_features,
                    "kept_feature_count": len(ablation_columns),
                    "kept_features": ablation_columns,
                    "retrain_summary": retrain_summary,
                    "comparison_rows": int(len(merged)),
                    "before_wape": before_wape_cmp,
                    "after_wape_no_posthoc": after_wape,
                    "delta_after_minus_before": delta,
                    "leakage_suspected": leakage_suspected,
                    "label": "LEAKAGE_SUSPECTED" if leakage_suspected else "OK",
                },
            }
        )

    missing_roles = [d for d in decisions if d.get("status") == "MISSING_MODEL"]
    status = "LEAKAGE_SUSPECTED" if any_leakage else "OK"
    if missing_roles and status == "OK":
        status = "INCOMPLETE"
    report = {
        "run_id": selected,
        "config_path": config_path,
        "run_config_path": str((run_dir / "config_snapshot.yaml") if (run_dir / "config_snapshot.yaml").is_file() else config_path),
        "seed": int(metadata.get("seed", seed)),
        "bootstrap_iterations": bootstrap_iterations,
        "reconstruction": recon_info,
        "missingness_test": missingness,
        "models": model_reports,
        "decisions": decisions,
        "status": status,
    }

    audit_path = write_json_atomic(f"{paths['audits']}/{selected}_posthoc.json", report)
    lines = [
        f"# Post-hoc ablation: {selected}",
        "",
        f"- Статус: **{report['status']}**",
        f"- Seed: {report['seed']}; bootstrap: {bootstrap_iterations}",
        f"- Missingness `{missingness.get('column')}`: AUC(missing->return)={missingness.get('auc_is_return_by_missing')}, excluded={missingness.get('excluded')}",
        f"- Reconstruction: rows={recon_info.get('rows')}, data_hash={recon_info.get('data_hash')}",
        "",
    ]
    for model in model_reports:
        lines += [
            f"## Модель: {model['role']}",
            "",
            f"- Файл: `{model.get('model_path', '')}`",
            f"- Признаков: {model.get('feature_count', 0)}",
            f"- Post-hoc: {', '.join(model.get('post_hoc_features', [])) or 'нет'}",
            f"- NA-индикаторы: {', '.join(model.get('na_indicator_features', [])) or 'нет'}",
            "",
        ]
        if model.get("feature_importance"):
            lines += [
                "### Feature importance (полный список)",
                "",
                "| feature | gain | split | post_hoc | na_indicator | source | scope |",
                "|---|---:|---:|:---:|:---:|---|---|",
            ]
            for row in model["feature_importance"]:
                lines.append(
                    f"| {row['feature']} | {row['importance_gain']:.6g} | {row['importance_split']} | {'yes' if row['is_post_hoc'] else ''} | {'yes' if row['is_na_indicator'] else ''} | {row.get('source') or ''} | {row.get('scope') or ''} |"
                )
            lines.append("")
        ab = model.get("ablation", {})
        if ab:
            delta = ab.get("delta_after_minus_before", {})
            lines += [
                "### Ablation без post-hoc",
                "",
                f"- Исключено: {', '.join(ab.get('excluded_features', [])) or 'нет'}",
                f"- WAPE до: {ab.get('before_wape')}",
                f"- WAPE после (без post-hoc): {ab.get('after_wape_no_posthoc')}",
                f"- ΔWAPE(after-before): {delta.get('delta')} (95% CI {delta.get('ci_low')} .. {delta.get('ci_high')})",
                f"- Метка: **{ab.get('label', 'N/A')}**",
                "",
            ]
        elif model.get("status") == "MISSING_MODEL":
            lines += ["- Метка: **MISSING_MODEL** (модель роли отсутствует)", ""]
    lines += [
        "## Решение",
        "",
        "- Прирост, исчезающий без post-hoc, помечен `LEAKAGE_SUSPECTED` и не принимается.",
        "- При `AUC > 0.7` по пропуску `Остаточный срок годности, %` поле и его индикаторы исключаются из ablation/рекомендации.",
    ]
    md_path = write_text_atomic(f"{paths['audits']}/{selected}_ablation_posthoc.md", "\n".join(lines) + "\n")
    report["artifacts"] = {"audit_json": str(audit_path), "ablation_md": str(md_path)}

    try:
        add_decision(
            selected,
            decision=f"POSTHOC_ABLATION_{status}",
            decided_by="posthoc_audit",
            basis=json.dumps(
                {
                    "status": status,
                    "missingness_auc": missingness.get("auc_is_return_by_missing"),
                    "models": [
                        {
                            "role": m["role"],
                            "delta_wape": (m.get("ablation") or {}).get("delta_after_minus_before"),
                            "label": (m.get("ablation") or {}).get("label", m.get("status")),
                        }
                        for m in model_reports
                    ],
                },
                ensure_ascii=False,
            ),
            db_relative=str(config["paths"].get("registry", "data/registry.sqlite")),
        )
        report["registry_decision"] = "recorded"
    except Exception as exc:
        report["registry_decision"] = f"not_recorded: {exc}"
    return report
