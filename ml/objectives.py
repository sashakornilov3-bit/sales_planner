from __future__ import annotations

"""Пользовательские objective для LightGBM."""

from typing import Any

import numpy as np


def _as_float_array(values: Any) -> np.ndarray:
    """Преобразует вход в одномерный float-массив."""
    array = np.asarray(values, dtype=float).reshape(-1)
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def asymmetric_mae_objective(under_weight: float = 2.0) -> Any:
    """Возвращает asymmetric MAE objective для LightGBM.

    Args:
        under_weight: вес ошибки недопрогноза (actual > pred).

    Returns:
        Функция objective(preds, dataset) -> (grad, hess).
    """
    weight = float(under_weight)
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("under_weight должен быть положительным числом")

    def _objective(preds: Any, dataset: Any) -> tuple[np.ndarray, np.ndarray]:
        pred = _as_float_array(preds)
        target = _as_float_array(dataset.get_label())
        diff = pred - target
        grad = np.where(diff >= 0.0, 1.0, -weight)
        hess = np.ones_like(pred)
        return grad, hess

    return _objective


def resolve_objective(config: dict[str, Any]) -> tuple[dict[str, Any], Any | None]:
    """Возвращает параметры LightGBM и custom objective из конфига.

    Args:
        config: полный ML-конфиг.

    Returns:
        Пара (params_patch, fobj).
    """
    model = config.get("model", {}) if isinstance(config, dict) else {}
    params_block = model.get("params", {}) if isinstance(model.get("params"), dict) else {}
    objective = str(model.get("objective", params_block.get("objective", "regression"))).strip().lower()
    extra = model.get("objective_params", {}) if isinstance(model.get("objective_params"), dict) else {}
    merged = {**params_block, **extra}
    metric = str(model.get("metric", merged.get("metric", "l1"))).strip().lower()
    patch: dict[str, Any] = {"metric": metric}
    if objective in {"regression", "regression_l1", "l2", "mae", "mean_absolute_error", "mse", "regression_l2", "huber"}:
        if objective in {"mse", "regression_l2", "l2"}:
            patch["objective"] = "regression"
            patch["metric"] = str(model.get("metric", merged.get("metric", "l2"))).strip().lower() or "l2"
        elif objective == "huber":
            patch["objective"] = "huber"
            patch["metric"] = str(model.get("metric", merged.get("metric", "mae"))).strip().lower() or "mae"
            if "alpha" in merged:
                alpha = float(merged["alpha"])
                if not np.isfinite(alpha) or alpha <= 0:
                    raise ValueError("alpha для huber должен быть положительным числом")
                patch["alpha"] = alpha
        else:
            patch["objective"] = "regression_l1"
            patch["metric"] = str(model.get("metric", merged.get("metric", "l1"))).strip().lower() or "l1"
        return patch, None
    if objective == "tweedie":
        policy = str(config.get("target", {}).get("return_policy", "exclude_gross")).strip().lower()
        if policy == "net":
            raise ValueError("Tweedie запрещён при target.return_policy=net (возможен y < 0)")
        patch["objective"] = "tweedie"
        power = float(merged.get("tweedie_variance_power", 1.3))
        if not np.isfinite(power) or power < 1.0 or power >= 2.0:
            raise ValueError("tweedie_variance_power должен быть в диапазоне [1.0, 2.0)")
        patch["tweedie_variance_power"] = power
        patch.setdefault("metric", "l1")
        return patch, None
    if objective in {"quantile", "quantile_l1"}:
        alpha = float(merged.get("alpha", 0.6))
        if not np.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
            raise ValueError("alpha для quantile должен быть в диапазоне (0, 1)")
        patch["objective"] = "quantile"
        patch["alpha"] = alpha
        patch["metric"] = str(model.get("metric", merged.get("metric", "quantile"))).strip().lower() or "quantile"
        return patch, None
    if objective == "custom_asymmetric":
        patch["metric"] = str(model.get("metric", merged.get("metric", "mae"))).strip().lower() or "mae"
        patch["objective"] = asymmetric_mae_objective(float(merged.get("under_weight", 2.0)))
        return patch, patch["objective"]
    raise ValueError(f"Неизвестный model.objective: {objective}")
