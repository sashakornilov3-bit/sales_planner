# Диагностика шума/пола WAPE (proxy) — 5605b4cdab3c

> Диагностический отчёт. Не меняет модель/метрику/порог. M1/M2/M3 — proxy.

- WAPE: 56.6429%
- BIAS: -21.3175%
- Алгебраический пол (WAPE-|BIAS|): 35.3254%
- Dust actual: 5.4869 pp

## M1 — сезонная реплика (lower-bound proxy)
- status: ok
- total: 259.7261% (nonzero 124.9442 pp + dust 134.7819 pp)
- coverage: 80.51% (5675/7049)
- note: Proxy нижней границы: медиана по той же ISO-неделе из прошлых лет (< test year), без leakage. Не покрывает все строки; не ошибка модели.

## M2 — квантили (dispersion proxy, НЕ floor)
- status: ok
- realized q50 WAPE: 56.6429%
- integral+actual dust: nan% (integral nonzero nan pp)
- coverage: [{'alpha': 0.1, 'nominal': 0.1, 'empirical': 0.6668428843307254, 'n': 9458}, {'alpha': 0.5, 'nominal': 0.5, 'empirical': 0.7424402622118841, 'n': 9458}, {'alpha': 0.9, 'nominal': 0.9, 'empirical': 0.9044195390145908, 'n': 9458}]
- note: M2 (диагностика квантилей): показаны realized q50 и coverage/PIT. Интеграл E|Y-q50| не публикуется в MVP (требует надёжной калиброванной аппроксимации); см. reports/quantile_calibration.json/noise_floor_v3.json для полной версии. Proxy, не floor.

## M3 — Tweedie proxy (upper-bound proxy)
- zero_share: 59.64%
- reference M3 total (if available): None
- note: M3 (Tweedie median) — верхняя proxy-оценка для strict median при intermittency; требует отдельной подгонки распределения. В этом отчёте фиксируем только входные факты (zero-share/mean/var); численный M3 берётся из noise_floor_v3.json если есть.

## Вердикт
- Достижимость 35%: **NOT_PROVEN_EITHER_WAY**
- Не доказано достижимо и не доказано недостижимо. M1/M2/M3 — proxy; решение по KPI принимает человек.
