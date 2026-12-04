from __future__ import annotations

"""Единый контракт прогресса для ML-операций."""

from typing import Callable

ProgressCallback = Callable[[int, str], None]


def report_progress(
    progress: ProgressCallback | None,
    percent: float,
    message: str,
) -> None:
    """Передаёт в callback процент в диапазоне 0–100 и текст этапа.

    Args:
        progress: необязательный получатель прогресса.
        percent: приблизительная доля выполненной работы.
        message: короткое описание текущего этапа.
    """
    if progress is None:
        return
    value = max(0, min(100, int(round(float(percent)))))
    progress(value, str(message))
