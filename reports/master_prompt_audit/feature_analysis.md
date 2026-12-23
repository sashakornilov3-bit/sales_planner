# Feature Analysis (Stage 03)

## Gate status
- **HOLD**: Gate 02 не полностью PASS (нет общего fold-simulation == predict path). По master prompt новые feature/model эксперименты не запускаются до PASS по backtest. В этой сессии тяжёлые обучения не запускались; ниже — подготовка и анализ существующих артефактов.

## Базовые факты (существующие run'ы)
- 523fd779c764 (reference): pooled WAPE 0.623893, BIAS -0.358962, rows 9587, Σ|y| 22,244,399.
- 2915e9d5511e (best local candidate): pooled WAPE 0.615488, BIAS -0.354437, тот же срез; ΔWAPE -0.840 п.п., bootstrap 95% CI пересекает 0.
- Конфиг best: intermittency OFF, spike OFF, lags [1,2,3,4,6,8,12], rolling [4,8,12,26], routing 3-bucket ON.

## Приоритизация (из существующих отчётов, без нового запуска)
- [ФАКТ/источник 523] Основной вклад ошибки: zero_share <=30% / ABC=A / дистрибьюторы / категории 3 и 5 (см. `reports/523fd779c764/error_contribution_523fd779c764.md`, `reports/l1_wape_paths_523fd779c764/top_errors_control.csv`).
- [ОГРАНИЧЕНИЕ] Это наблюдение по старому reference run; после Gate 02 parity-refactor структура может измениться. Пересчёт на исправленном backtest: NOT_MEASURED.

## Эксперименты (подготовлены, не запускались)
| ID | Изменение | Config | Статус | Риск/замечание |
|---|---|---|---|---|
| F01 | Включить `features.intermittency.enabled=true` | `configs/exp_f01_intermittency.yaml` | NOT_RUN (HOLD) | Блок уже реализован; ablation полезна для интермиттентного спроса. |
| F02 | Недельный календарь (рабочие/праздничные дни периода) | не создан | NOT_IMPLEMENTED | Нужна честная дефиниция признака; без точного производственного календаря не называть “рабочими днями”. |
| F03a | Добавить лаги 13,26 | `configs/exp_f03_lags_13_26.yaml` | NOT_RUN (HOLD) | Безопаснее lag_52; сравнить на той же панели. |
| F03b | Добавить lag_52 | не создан | NOT_RUN/RISK | `lag_max.notna()` может удалить первые 52 недели/короткие ряды; нужна стратегия сохранения панели. |
| F04 | Клиентская/SKU история (point-in-time агрегаты) | не создан | NOT_IMPLEMENTED | Требует нового кода признаков; только past-only агрегаты. |
| F05 | Аудит пропущенных недель (valid zero vs unknown) | не создан | NOT_MEASURED | Нужны данные заказов/остатков/OOS; без них не имитировать. |
| F06 | Ablation цены/промо | не создан | NOT_RUN | Не смешивать gross/nonpromo WAPE; promo profile уже ограничен reference_date. |

## Решение Stage 03
- Минимальный набор реально полезных признаков: **NOT CONFIRMED** (нет запусков после Gate 02).
- Рекомендованный порядок при разрешении запусков: F01 → F03a → F04 (после реализации) → F02; F03b/F05/F06 только с отдельными guardrails.
