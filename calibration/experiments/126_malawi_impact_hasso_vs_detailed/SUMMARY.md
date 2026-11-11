# Exp 126 — Malawi impact and booster on Hasso-curve fits vs the detailed-data fits

**Date:** run 2026-11-09; written 2026-11-09.

**Question.** [Exp124](../124_hasso_hospital_age_by_site/SUMMARY.md) fitted the four symptom structures to a pooled Hasso hospital curve for Malawi (nine bins, shape only). [Exp114](../114_malawi_model_comparison_wide_beta/SUMMARY.md) fitted the same four structures to the detailed Malawi data (QEH surveillance, with and without the Madhi VE anchor). Do the simulated vaccine and booster impacts differ enough between the two sets to change a decision?

**Method.** [Exp117](../117_malawi_impact_wide_beta/SUMMARY.md)'s grid unchanged (`run.py` differs only in `load()`): 2-dose Rotarix at 6/10 wk, course take sweep (headline 0.6), primary coverage 0.40–0.89, FOI ×1 / ×0.85 / ×0.7, single-dose booster at 6 or 9 months (take 0.85) under the `primcov`, `blind`, `anydose` and `series` rules at MCV1 0.89, m = 0.43. Ridges: exp114 `ve` fits (3 seeds × 4 structures), exp114 `shape` fits (3 × 4), exp124 Malawi fits (2 × 4); 32 ridges, 5,760 runs on zebra (649 s, 24 workers).

**Result.** The ranking and sign of booster effects agree across all three sets, but absolute impact does not. At coverage 0.89, take 0.6, no booster, the detailed fits give <2 y symptomatic VE of 33.9–34.5% (infage, agebinned, mono) and 17.3–18.0% (infnum). The Hasso fits give 54.0% (infage) and 56.4% (mono), 32.5% (agebinned, seeds 25–40%) and 19.2% (infnum). The Hasso infage and mono fits reach 70–76% in the best case, where the detailed fits stay at 41–48%.

![No-booster VE, best-case VE and blind booster increment by structure, detailed (blue, orange) vs Hasso (red)](figures/hasso_vs_detailed_impact.png)

## Observations

1. **Detailed fits are insensitive to the VE anchor.** `detailed_ve` and `detailed_shape` agree within 0.8 points everywhere (e.g. infage 33.9 / 33.9, mono 34.5 / 34.5, infnum 18.0 / 17.3). The detailed natural-history data alone fix the VE; the Madhi anchor adds nothing here.
2. **Hasso infage and mono are about 20 points higher.** No booster, cov 0.89, take 0.6: infage 54.0 [53.5, 54.4] vs 33.9; mono 56.4 [56.1, 56.6] vs 34.5. Their mean maternal duration is 77 and 88 d against 104–115 d in the detailed fits, and the highest feasible take is 0.8 / 0.75 against 0.70. I did not test whether the duration drives the VE difference; infnum's Hasso maternal duration is longer (54–57 d vs 30 d) with almost the same VE (19.2 vs 18.0).
3. **Best case reaches 75% only on Hasso fits.** Cov 0.89, highest feasible take, no booster, FOI ×0.7 / ×1: infage 76.1 / 72.3, mono 74.6 / 70.4. Detailed fits: infage 42.2 / 41.3, mono 43.8 / 42.4, agebinned 43.9–48.7 / 42.2–46.7, infnum 48.3 / 47.2. Exp117's conclusion that 75% is unreachable holds for every detailed fit and fails for two of the four Hasso structures.
4. **Booster with primary 0.89, <2 y symptomatic VE (none → blind):** detailed infage 33.9 → 50.8; Hasso infage 54.0 → 74.9; Hasso mono 56.4 → 77.5 (above 75%); detailed infnum 18.2 → 39.5; Hasso infnum 19.2 → 37.6.
5. **Booster increments are more alike than levels.** Blind 9-month booster, primary 0.664, <2 y symptomatic: +17.7 to +22.8 points (detailed, all structures) against +19.6 (infnum), +24.1 (infage), +19.8 (agebinned) and +24.5 (mono) on Hasso fits. Rule order is blind first and series then none last in all 12 cells; anydose and primcov trade the middle places (primcov ahead in 6 cells, anydose in 6).
6. **Hasso agebinned is weakly determined:** its two seeds span 20.1–32.0% (primary 0.664) and 25.2–39.9% (0.89), against ≤ 0.1 spread in every detailed cell. The two seeds also differ in maternal duration (89 and 100 d).
7. **Structure matters as much as data.** Within the detailed fits infnum is 16 points below the other three (18 vs 34%). The shape comparison between structures was a 7–9 logL question (exp112/114); the impact consequence is as large as the data-source effect.

## Acceptance

Usable for two statements: (a) booster rule order and booster benefit (+10 to +25 points of <2 y symptomatic VE, bigger for broader rules) do not depend on whether the shape fit used the detailed or the pooled data; (b) the absolute VE and the 75% question do depend on it, so pooled shape-only fits should not be used for the 75% question. Not usable to say which of the two is closer to truth: neither has been checked against an independent VE outcome here beyond exp114's Madhi anchor (which the detailed fits satisfy at about 0.37 cohort VE in `ve` mode). The Hasso fits have no VE anchor, so I do not know their cohort VE; adding the Madhi anchor to the Hasso fit would show whether the 54% is compatible with it. Conditional on `m = 0.43`, the exp117 take and booster conventions, and two seeds for the Hasso cells.

## Next

- Done: Hasso Malawi curve refitted with a population-level time-series anchor ([exp127](../127_malawi_hasso_its_anchor/SUMMARY.md)) and this grid rerun on it ([exp128](../128_malawi_impact_hasso_its_anchor/SUMMARY.md)).
- Same comparison for India and Bangladesh, which need their own pipelines (exp85–87, exp88–91); not run.
- Diagnose what the Hasso curve leaves free that the detailed data do not (maternal duration, symptom probabilities), by profiling those parameters.

## Artifacts

- `run.py` — exp117 grid on 32 ridges; `analyze.py` — tables and figure.
- `outputs/raw_results.jsonl` (5,760 runs), `outputs/ve_results.csv`, `outputs/analysis.txt` (all numbers quoted), `outputs/run_exp126.log`.
- `figures/hasso_vs_detailed_impact.png` — left: no-booster <2 y symptomatic VE; middle: best case, dotted line 75%; right: blind 9-month booster increment; each dot one seed.
