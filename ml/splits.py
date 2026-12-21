from __future__ import annotations

"""Временное разбиение rolling-origin с эмбарго."""

from typing import Any

import pandas as pd

DATE = "Дата"


def _entity_date_index(frame: pd.DataFrame, keys: list[str], date_column: str) -> pd.MultiIndex:
    """Строит индекс (сущность, дата) для проверки пересечений."""
    return pd.MultiIndex.from_frame(frame[[*keys, date_column]])


def assert_no_entity_date_overlap(
    train: pd.DataFrame,
    test: pd.DataFrame,
    keys: list[str],
    date_column: str = DATE,
) -> None:
    """Проверяет отсутствие одной (сущность, дата) в train и test.

    Raises:
        ValueError: найдено пересечение.
    """
    overlap = _entity_date_index(train, keys, date_column).intersection(
        _entity_date_index(test, keys, date_column)
    )
    if len(overlap):
        raise ValueError(f"Пересечение (сущность, дата) между train и test: {len(overlap)}")


def rolling_origin_folds(
    frame: pd.DataFrame,
    model_config: dict[str, Any],
    date_column: str = DATE,
) -> list[dict[str, Any]]:
    """Строит rolling-origin фолды с минимальным окном обучения и эмбарго.

    Args:
        frame: признаки с датой и целевой переменной.
        model_config: конфигурация validation.
        date_column: имя колонки даты.

    Returns:
        Список фолдов с границами train/test.

    Raises:
        ValueError: истории недостаточно для 52 недель или 4 фолдов.
    """
    validation = model_config["validation"]
    scheme = str(validation.get("scheme", "rolling_origin")).strip().lower()
    if scheme == "rolling_origin_monthly":
        return rolling_origin_monthly_folds(frame, model_config, date_column)
    min_train_days = int(validation.get("min_train_weeks", 52)) * 7
    test_days = int(validation.get("test_window_weeks", 1)) * 7
    step_days = int(validation.get("step_weeks", 1)) * 7
    n_folds = int(validation.get("n_folds", 4))
    embargo_days = int(validation.get("embargo_days", 7))
    keys = list(validation.get("group_key", ["Клиент", "Номенклатура", "Адрес доставки"]))
    dates = pd.to_datetime(frame[date_column], errors="coerce").dropna()
    if dates.empty:
        raise ValueError("[НЕДОСТАТОЧНО ДАННЫХ] нет валидных дат")
    minimum = dates.min().normalize()
    maximum = dates.max().normalize()
    if (maximum - minimum).days + 1 < min_train_days + embargo_days + test_days:
        raise ValueError(
            f"[НЕДОСТАТОЧНО ДАННЫХ] нужно минимум {min_train_days} дней обучения "
            f"плюс {n_folds} тестовых окон; доступно {(maximum - minimum).days + 1}"
        )
    folds: list[dict[str, Any]] = []
    for index in range(n_folds):
        offset = (n_folds - 1 - index) * step_days
        test_end = maximum - pd.Timedelta(days=offset)
        test_start = test_end - pd.Timedelta(days=test_days - 1)
        train_end = test_start - pd.Timedelta(days=embargo_days + 1)
        train_start = minimum
        if (train_end - train_start).days + 1 < min_train_days:
            raise ValueError(
                f"[НЕДОСТАТОЧНО ДАННЫХ] фолд {index + 1}: окно обучения "
                "меньше минимального"
            )
        train = frame[
            (frame[date_column] >= train_start) & (frame[date_column] <= train_end)
        ]
        test = frame[
            (frame[date_column] >= test_start) & (frame[date_column] <= test_end)
        ]
        assert_no_entity_date_overlap(train, test, keys, date_column)
        if train.empty or test.empty:
            continue
        folds.append(
            {
                "fold": len(folds) + 1,
                "train_start": train_start.strftime("%Y-%m-%d"),
                "train_end": train_end.strftime("%Y-%m-%d"),
                "test_start": test_start.strftime("%Y-%m-%d"),
                "test_end": test_end.strftime("%Y-%m-%d"),
                "embargo_days": embargo_days,
            }
        )
    if len(folds) < 4:
        raise ValueError(
            f"[НЕДОСТАТОЧНО ДАННЫХ] получено {len(folds)} фолдов, требуется 4"
        )
    return folds


def rolling_origin_monthly_folds(
    frame: pd.DataFrame,
    model_config: dict[str, Any],
    date_column: str = DATE,
) -> list[dict[str, Any]]:
    """Строит rolling-origin фолды с календарным месяцем в тесте.

    Args:
        frame: признаки с датой и целевой переменной.
        model_config: конфигурация validation.
        date_column: имя колонки даты.

    Returns:
        Список фолдов с границами train/test.

    Raises:
        ValueError: истории недостаточно для месячного backtest.
    """
    validation = model_config["validation"]
    test_months = int(validation.get("test_window_months", 1))
    step_months = int(validation.get("step_months", 1))
    n_folds = int(validation.get("n_folds", 6))
    min_train_months = int(validation.get("min_train_months", 18))
    embargo_days = int(validation.get("embargo_days", 7))
    keys = list(validation.get("group_key", ["Клиент", "Номенклатура", "Адрес доставки"]))
    if test_months < 1 or step_months < 1 or n_folds < 1 or min_train_months < 1:
        raise ValueError("Параметры месячного backtest должны быть положительными")
    dates = pd.to_datetime(frame[date_column], errors="coerce").dropna()
    if dates.empty:
        raise ValueError("[НЕДОСТАТОЧНО ДАННЫХ] нет валидных дат")
    minimum = dates.min().normalize()
    maximum = dates.max().normalize()
    # Неполный последний месяц не годится как KPI-месяц: используем только
    # календарные месяцы, полностью покрытые историей.
    last_full_period = maximum.to_period("M")
    if maximum.day != maximum.days_in_month:
        last_full_period -= 1
    candidates = pd.period_range(minimum.to_period("M"), last_full_period, freq="M")
    if len(candidates) < min_train_months + test_months:
        raise ValueError(
            "[НЕДОСТАТОЧНО ДАННЫХ] нужно минимум "
            f"{min_train_months} месяцев обучения и {test_months} тестовых; "
            f"доступно {len(candidates)}"
        )
    folds: list[dict[str, Any]] = []
    # Строим окна от самых поздних к ранним, затем разворачиваем в хронологию.
    last_test_start_index = len(candidates) - test_months
    selected_indexes: list[int] = []
    for index in range(n_folds):
        test_start_index = last_test_start_index - index * step_months
        train_months_count = test_start_index
        if train_months_count < min_train_months:
            raise ValueError(
                f"[НЕДОСТАТОЧНО ДАННЫХ] фолд {index + 1}: обучение меньше "
                f"{min_train_months} месяцев"
            )
        selected_indexes.append(test_start_index)
    for fold_number, test_start_index in enumerate(reversed(selected_indexes), 1):
        test_start = candidates[test_start_index].to_timestamp(how="start").normalize()
        test_end_month = candidates[test_start_index + test_months - 1]
        test_end = test_end_month.to_timestamp(how="end").normalize()
        if test_end > maximum:
            # Неполный последний месяц нельзя использовать как KPI-месяц.
            raise ValueError(
                "[НЕДОСТАТОЧНО ДАННЫХ] последний тестовый месяц неполный: "
                f"{test_end_month}"
            )
        train_start = minimum
        train_end = test_start - pd.Timedelta(days=embargo_days + 1)
        if train_end < train_start:
            raise ValueError(
                f"[НЕДОСТАТОЧНО ДАННЫХ] фолд {fold_number}: пустое окно обучения"
            )
        train = frame[
            (frame[date_column] >= train_start) & (frame[date_column] <= train_end)
        ]
        test = frame[
            (frame[date_column] >= test_start) & (frame[date_column] <= test_end)
        ]
        assert_no_entity_date_overlap(train, test, keys, date_column)
        if train.empty or test.empty:
            continue
        folds.append(
            {
                "fold": len(folds) + 1,
                "scheme": "rolling_origin_monthly",
                "train_start": train_start.strftime("%Y-%m-%d"),
                "train_end": train_end.strftime("%Y-%m-%d"),
                "test_start": test_start.strftime("%Y-%m-%d"),
                "test_end": test_end.strftime("%Y-%m-%d"),
                "test_month": str(candidates[test_start_index]),
                "embargo_days": embargo_days,
            }
        )
    if len(folds) < n_folds:
        raise ValueError(
            f"[НЕДОСТАТОЧНО ДАННЫХ] получено {len(folds)} месячных фолдов, требуется {n_folds}"
        )
    return folds


def select_fold(
    frame: pd.DataFrame,
    fold: dict[str, Any],
    date_column: str = DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает train и test для фолда."""
    train_start = pd.Timestamp(fold["train_start"])
    train_end = pd.Timestamp(fold["train_end"])
    test_start = pd.Timestamp(fold["test_start"])
    test_end = pd.Timestamp(fold["test_end"])
    train = frame[
        (frame[date_column] >= train_start) & (frame[date_column] <= train_end)
    ].copy()
    test = frame[
        (frame[date_column] >= test_start) & (frame[date_column] <= test_end)
    ].copy()
    return train, test


def inner_tuning_folds(
    train: pd.DataFrame,
    model_config: dict[str, Any],
    date_column: str = DATE,
) -> list[dict[str, Any]]:
    """Строит внутренние временные фолды строго внутри train-окна."""
    validation = model_config["validation"]
    n_splits = int(model_config["model"].get("tuning", {}).get("inner_splits", 2))
    embargo_days = int(validation.get("embargo_days", 7))
    dates = pd.to_datetime(train[date_column], errors="coerce").dropna()
    if dates.empty:
        return []
    minimum = dates.min().normalize()
    maximum = dates.max().normalize()
    folds: list[dict[str, Any]] = []
    for index in range(n_splits):
        test_end = maximum - pd.Timedelta(days=index * 7)
        test_start = test_end - pd.Timedelta(days=6)
        train_end = test_start - pd.Timedelta(days=embargo_days + 1)
        if (train_end - minimum).days + 1 < 28:
            continue
        inner_train = train[
            (train[date_column] >= minimum) & (train[date_column] <= train_end)
        ]
        inner_test = train[
            (train[date_column] >= test_start) & (train[date_column] <= test_end)
        ]
        if inner_train.empty or inner_test.empty:
            continue
        folds.append(
            {
                "fold": len(folds) + 1,
                "train_start": minimum.strftime("%Y-%m-%d"),
                "train_end": train_end.strftime("%Y-%m-%d"),
                "test_start": test_start.strftime("%Y-%m-%d"),
                "test_end": test_end.strftime("%Y-%m-%d"),
                "embargo_days": embargo_days,
            }
        )
    if not folds:
        # Один внутренний holdout без пересечения дат — минимальный безопасный fallback.
        test_end = maximum
        test_start = maximum - pd.Timedelta(days=6)
        train_end = test_start - pd.Timedelta(days=embargo_days + 1)
        inner_train = train[train[date_column] <= train_end]
        inner_test = train[
            (train[date_column] >= test_start) & (train[date_column] <= test_end)
        ]
        if not inner_train.empty and not inner_test.empty:
            folds.append(
                {
                    "fold": 1,
                    "train_start": minimum.strftime("%Y-%m-%d"),
                    "train_end": train_end.strftime("%Y-%m-%d"),
                    "test_start": test_start.strftime("%Y-%m-%d"),
                    "test_end": test_end.strftime("%Y-%m-%d"),
                    "embargo_days": embargo_days,
                }
            )
    return folds
