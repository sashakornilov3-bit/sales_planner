# ACCEPTANCE

- Сформировано: 2026-12-02T03:48:16Z
- Источник: `/mnt/c/sales_planner/data/cleaned_fact.parquet`
- Конфигурация: `configs/model_e2e.yaml`
- run_id модели: `5292d975b8ff`
- flow_run_id: `83a8cc668e0e`

## Пороговые проверки

| Проверка | Факт | Порог | Вердикт |
|---|---|---|---|
| Манифест создан | /mnt/c/sales_planner/data/manifests/5292d975b8ff.json | существует | PASS |
| Хеши совпадают | сверено | src/cleaned/config/excluded/env/code | PASS |
| Аудит утечек | PASS | PASS | PASS |
| Фолды | 4 | >= 4 | PASS |
| Метрики LightGBM | 4 | > 0 | PASS |
| Метрики ETS | 4 | > 0 | PASS |
| Отчёт Markdown | 5292d975b8ff.md | существует | PASS |
| Отчёт HTML | 5292d975b8ff.html | существует | PASS |
| Прогноз непустой | 76776 | > 0 строк | PASS |
| Иерархия | 2.0963e-16 | <= 0.005 | PASS |
| Статус прогноза | draft | draft | PASS |
| src без генераторов | чисто | np.random/make_/synthetic отсутствуют | PASS |

## Блокирующие причины

- Нет

## Итог: PASS
