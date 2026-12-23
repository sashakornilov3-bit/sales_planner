# Candidate Comparison (Stage 04)

## Gate / ограничения
- Gate 02: частично закрыт (point-in-time sanity + reference_date + fixed_origin_simulation scaffold для simple/routing separate_models+none). Полный parity не доказан.
- Новые тяжёлые прогоны в Stage 04 не запускались (кроме ранее разрешённого подтверждения на тестовом файле в Stage 03/confirm).
- Независимый OOT/аналогичный файл: использован `Данные для теста.xlsx` (as_of 2023-11-21) — это подтверждающий прогон на другом файле/срезе.

## Сравнение (реальные измерения)

### Основной срез (cleaned_fact.parquet, as_of 2024-12-30, 9587 rows, Σ|y| 22,244,399)
| Кандидат | Run | Pooled WAPE | BIAS | Δ vs 523 | Статус |
|---|---|---:|---:|---:|---|
| M00 baseline (recursive LGBM) | 523fd779c764 | 0.623893 | -0.358962 | 0.000 п.п. | REFERENCE |
| M03 routing 3-bucket | 2915e9d5511e | 0.615488 | -0.354437 | -0.840 п.п. | MEASURED, CI пересекает 0 |
| M03+F01 routing 3-bucket + intermittency | 84145b97611a | 0.612822 | -0.352078 | -1.107 п.п. | MEASURED, CI пересекает 0 |
| M04 hurdle CV no-weight | 5af83cd90b52 | 0.624568 | -0.376022 | +0.068 п.п. | NO GAIN |
| M04 hurdle CV + abs_weight | cddba38b9bcc | 0.625333 | -0.246975 | +0.144 п.п. | WAPE хуже |
| M04 abs_weight+hurdle fast | 5c880fd3fb46 | 0.638592 | -0.226115 | +1.470 п.п. | WORSE |

### Подтверждение на тестовом файле (Данные для теста.xlsx, as_of 2023-11-21, 7936 rows, Σ|y| 15,231,584)
| Вариант | Run | Pooled WAPE | BIAS | Δ vs baseline |
|---|---|---:|---:|---:|
| M00 baseline | 0a7232891906 | 0.489214 | -0.179366 | 0.000 п.п. |
| M03+F01 candidate | fd90932e0d3c | 0.512805 | -0.157606 | +2.359 п.п. (хуже) |

## Не выполнялось
- M01 direct horizon model — NOT_RUN (требует кодового изменения и тяжёлого прогона).
- M02 separate H1–H6 — NOT_RUN.
- M05 ETS/ensemble — NOT_RUN (нужен сопоставимый уровень).
- Tweedie/quantile/global bias-correction — не повторялись (ранее без подтверждённого выигрыша по WAPE).

## Решение
- **NO_GO** для кандидатов M03/M03+F01 как default/production.
- Причина: выигрыш на основном срезе не статистически подтверждён (CI пересекает 0) и **не подтверждён на тестовом файле** (ухудшение +2.359 п.п.).
- **Сохранить baseline** (`configs/model_hierarchical.yaml`) как безопасный выбор.

## Ограничения доказательств
- 4 перекрывающихся фолда — не независимые периоды.
- Bootstrap кластерный по series_key×fold; не IID.
- Один подтверждающий файл/срез; не доказательство для всех будущих файлов.
