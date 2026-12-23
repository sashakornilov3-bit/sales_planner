# QA REPORT (Stage 05)

## 1. Аудит изменений
- [ФАКТ] Рабочее дерево dirty (незакоммиченные изменения/артефакты присутствуют; не чистились). См. Stage 01.
- [ФАКТ] Post-hoc проверка: `python -m py_compile ml/features.py ml/train.py` — OK.
- [ФАКТ] Таргетные тесты (запускались): `tests/test_validation_parity.py` (2 OK), `tests/test_features.py` (21 OK), `tests/test_ml_train_window.py` (4 OK) = 27 OK. Полный suite ранее в сессии: 262 OK, 1 skipped.
- [ФАКТ] Изменения кода в этой сессии: `ml/features.py` (reference_date для promo profile), `ml/train.py` (fixed_origin_simulation scaffold + M01/M02 scaffold), `tests/test_validation_parity.py`, конфиги/отчёты.
- [ОГРАНИЧЕНИЕ] Изменение `configs/horizons.yaml` (default ML config) и GUI-изменения уже существовали в dirty worktree до этого QA; не откатывались.
- [ОГРАНИЧЕНИЕ] Run ID не переиспользовались: новые run’ы получили новые каталоги (`84145b97611a`, `312d6d37cd50`, `0a7232891906`, `fd90932e0d3c`, `86426c51039d`, `c8e6af1879bb`). Исторические run’ы не удалялись.

## 2. Контракт train/validation/predict
- [ФАКТ] Target: Отгружено шт, `return_policy=exclude_gross`, P3 client×SKU×week, horizon 1..6, promo_scenario none.
- [ФАКТ] Feature mutation sanity: изменение future target после cutoff не меняет past features (0 changed cells).
- [ФАКТ] Fixed-origin simulation scaffold добавлен (`validation.fixed_origin_simulation`, default off) для simple/routing separate_models+none путей. Полная parity всех веток не доказана.
- [ОГРАНИЧЕНИЕ] M01/M02 — экспериментальные scaffold’ы, не полная origin->lead реализация.

## 3. Оценка кандидатов
- [ФАКТ] Основной срез (cleaned_fact, 2024-12-30, 9587 rows, Σ|y| 22,244,399): F01 лучший по pooled WAPE (0.612822) vs 523 (0.623893), но 95% CI пересекает 0.
- [ФАКТ] Подтверждение на тестовом файле (Данные для теста.xlsx, 2023-11-21, 7936 rows, Σ|y| 15,231,584): baseline 0.489214 лучше F01 0.512805 (+2.359 п.п. хуже). M01/M02 идентичны baseline.
- [ФАКТ] Нет подтверждённого выигрыша кандидата на независимом тестовом файле.

## 4. Статус
- Методика: **PASS (частичный)** — point-in-time sanity и таргетные тесты зелёные; полный fixed-origin parity не закрыт.
- GO_CANDIDATE: **NO**.
- NO_GO: **YES** (для переключения default/production на F01/2915/M01/M02).
- HOLD: **YES** для production/default switch и для полного Gate 02 parity refactor.
