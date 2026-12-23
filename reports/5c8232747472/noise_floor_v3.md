# Диагностика шума/пола WAPE (proxy) — 5c8232747472

> Диагностический отчёт. Не меняет модель/метрику/порог. M1/M2/M3 — proxy.

- WAPE: 48.9214%
- BIAS: -17.9366%
- Алгебраический пол (WAPE-|BIAS|): 30.9847%
- Dust actual: 4.5409 pp

## M1 — сезонная реплика (lower-bound proxy)
- status: ok
- total: 193.1824% (nonzero 132.8982 pp + dust 60.2842 pp)
- coverage: 75.58% (4627/6122)
- note: Proxy нижней границы: медиана по той же ISO-неделе из прошлых лет (< test year), без leakage. Не покрывает все строки; не ошибка модели.

## M2 — квантили (dispersion proxy, НЕ floor)
- status: ok
- realized q50 WAPE: 51.4148%
- integral+actual dust: nan% (integral nonzero nan pp)
- coverage: [{'alpha': 0.1, 'nominal': 0.1, 'empirical': 0.5413306451612904, 'n': 7936}, {'alpha': 0.5, 'nominal': 0.5, 'empirical': 0.6504536290322581, 'n': 7936}, {'alpha': 0.9, 'nominal': 0.9, 'empirical': 0.8839465725806451, 'n': 7936}]
- note: M2 (диагностика квантилей): показаны realized q50 и coverage/PIT. Интеграл E|Y-q50| не публикуется в MVP (требует надёжной калиброванной аппроксимации); см. reports/quantile_calibration.json/noise_floor_v3.json для полной версии. Proxy, не floor.

## M3 — Tweedie proxy (upper-bound proxy)
- zero_share: 48.36%
- reference M3 total (if available): None
- note: M3 (Tweedie median) — верхняя proxy-оценка для strict median при intermittency; требует отдельной подгонки распределения. В этом отчёте фиксируем только входные факты (zero-share/mean/var); численный M3 берётся из noise_floor_v3.json если есть.

## Вердикт
- Достижимость 35%: **NOT_PROVEN_EITHER_WAY**
- Не доказано достижимо и не доказано недостижимо. M1/M2/M3 — proxy; решение по KPI принимает человек.
