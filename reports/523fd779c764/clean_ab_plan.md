# Clean A/B plan (promo_scenario) — requires human confirmation before retrain

## Goal
Isolate effect of `forecast.promo_scenario` (`none` vs `historical`) on hierarchical P3 forecast quality.

## Why current AB is not interpretable
- 523fd779c764: 9587 rows, all nonpromo (`is_promo==0`), scenario none.
- 45810d1cbf19: 9921 rows (1074 promo + 8847 nonpromo); on 9587 base keys contains 1048 promo + 8539 nonpromo; 334 extra keys.
- `y_true_nonpromo` matches on common keys, but promo-row composition differs; AB delta mixes panel/target-handling/model effects.
- `ab_hier_promo_vs_none.json` stored delta was arithmetically inconsistent with stored WAPE values (corrected copy: `ab_hier_promo_vs_none.corrected.json`).

## Design (fixed before run)
| Item | Value |
|---|---|
| Base arm | `configs/model_hierarchical.yaml` (`forecast.promo_scenario: none`) |
| Treatment arm | same config + only `forecast.promo_scenario: historical` (and explicit `features.promo.future_source` as agreed) |
| Data | same input parquet + same `as_of` |
| Target | same `target.column=Отгружено шт`, `target.return_policy=exclude_gross` |
| Panel | identical keys/filters/aggregation; report both (a) nonpromo-only rows and (b) all rows with explicit target field |
| Validation | identical `validation.*` (rolling_origin, 4 folds, H1..H6, embargo 7d, min_train_weeks 52, step 1) |
| Seed | fixed (42) |
| Metric | pooled WAPE/BIAS = Σ|y-ŷ|/Σ|y|*100, Σ(ŷ-y)/Σ|y|*100; plus H1..H6 |
| CI | paired cluster bootstrap by entity key (`Клиент,Номенклатура,Адрес доставки`) or fold-entity, B=1000, seed=42 |
| Stop condition | if panels/keys/targets differ → 🔴 do not interpret delta |

## Acceptance
- A/B table: slice, keys, target, WAPE, BIAS, Δ, CI, method.
- Reproducible run IDs/manifests/config snapshots.
- No change to existing modules except approved config copy.

## Human approval required
- Metric owner confirms target field for promo rows (`y_true_nonpromo` semantics).
- Metric owner confirms CI method/cluster key.
- Approval to run retrain (cost/time).
