from __future__ import annotations

"""Windows GUI entry-point для собранного приложения."""

import sys
import tkinter as tk
from tkinter import messagebox

from storage import load_config


def show_error(text: str) -> None:
    """Показывает ошибку в окне, а при отсутствии дисплея — в stderr."""
    try:
        messagebox.showerror("Ошибка запуска", text)
    except tk.TclError:
        print(f"Ошибка запуска: {text}", file=sys.stderr)


def run() -> int:
    """Загружает конфигурацию и открывает графический интерфейс."""
    try:
        config = load_config()
        from gui import launch
    except (ImportError, ValueError) as exc:
        show_error(str(exc))
        return 1
    try:
        launch(config)
    except tk.TclError as exc:
        show_error(f"Не удалось открыть GUI: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(run())
