from __future__ import annotations

"""Windows CLI entry-point для собранного приложения."""

import sys

from planner import main


def run() -> int:
    """Передаёт аргументы командной строки в основной CLI."""
    return main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(run())
