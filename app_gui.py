from __future__ import annotations

"""Windows GUI entry-point для собранного приложения."""

import sys

from storage import load_config


def show_error(text: str) -> None:
    """Показывает ошибку в окне, а при отсутствии дисплея — в stderr."""
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Ошибка запуска", text)
        root.destroy()
    except Exception:
        print(f"Ошибка запуска: {text}", file=sys.stderr)


def run() -> int:
    """Загружает конфигурацию и открывает графический интерфейс."""
    try:
        import tkinter as tk  # noqa: F401
    except Exception as exc:
        show_error(
            "Не найден tkinter. Установите Python с компонентом Tcl/Tk "
            f"(или используйте собранный exe). Детали: {exc}"
        )
        return 1
    try:
        config = load_config()
        from gui import launch
    except (ImportError, ValueError) as exc:
        show_error(str(exc))
        return 1
    try:
        launch(config)
    except Exception as exc:
        if exc.__class__.__name__ == "TclError":
            show_error(f"Не удалось открыть GUI: {exc}")
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(run())
