from __future__ import annotations

"""Синтетическая панель для ML-тестов без реальных клинических данных."""

import numpy as np
import pandas as pd


def make_sales_frame(
    days: int = 600,
    clients: int = 4,
    skus: int = 3,
    nonpromo_marker: str = "-",
) -> pd.DataFrame:
    """Создаёт детерминированную панель клиент×SKU×адрес×день."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    rows: list[dict[str, object]] = []
    for client in range(clients):
        for sku in range(skus):
            address = f"A{client}{sku}"
            for date in dates:
                quantity = max(
                    0,
                    int(20 + 10 * np.sin(date.day_of_year / 7) + rng.normal(0, 8)),
                )
                promo = "Акция" if date.weekday() == 5 and sku % 3 == 0 else nonpromo_marker
                amount = quantity * 100.0
                rows.append(
                    {
                        "Клиент": f"C{client}",
                        "Юр.лицо": f"C{client}-legal",
                        "Адрес": address,
                        "Номенклатура": f"SKU{sku}",
                        "Супер Категория": "Супер",
                        "Категория": f"Кат{sku}",
                        "Группа": f"Груп{client % 2}",
                        "Торговая марка": f"Бренд{sku}",
                        "Город": "Москва",
                        "Область": "Москва",
                        "ФорматТТ": "Магазин",
                        "Адрес доставки": address,
                        "Дата": date,
                        "Канал продаж": "ТТ",
                        "Вид операции (промо)": promo,
                        "Вне бюджета": "",
                        "Статья промо": "Статья1",
                        "Тип промо": "Тип1",
                        "Отгружено шт": quantity,
                        "Отгружено кг": quantity * 0.5,
                        "Сумма без НДС": amount,
                        "Сумма с НДС": amount * 1.2,
                        "Остаточный срок годности %": 95.0,
                        "Недогруз шт": int(rng.integers(0, 3)),
                        "Доля согласованного возврата, руб. с НДС": float(rng.integers(0, 100)),
                    }
                )
    return pd.DataFrame(rows)
