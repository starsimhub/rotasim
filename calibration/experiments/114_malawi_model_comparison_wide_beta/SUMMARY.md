# Exp 114 — Malawi symptom-structure comparison with the `base_beta` bound widened (m = 0.43)

**Date:** run 2026-11-02; written 2026-11-02.

**Question.** [Exp112](../112_malawi_model_comparison_converged/SUMMARY.md) found `base_beta` at or near its upper bound (log 1.5) in all four structures (infnum 1.500, age_binned 1.500, infnum+age 1.483, monotone 1.450). Does the ranking of structures, or the odd infnum solution, change when the bound is raised to 6.0?

**Method.** Exp112 repeated with one change: `B.BASE_BOUNDS[0]` widened from log 1.5 to log 6.0 (`run_one_fit.py`). Four structures × `ve` / `shape` modes × 3 new seeds (31–33) = 24 fits on zebra, 24–74 min each, all 150 generations (`run.py`, 4 shards). Same objective, priors and search effort as exp112 (popsize 25, tol 1e-8); the initial population includes the exp112 best solutions, so a fit can only improve on exp112 unless the search wanders.

**Result.** Two structures improved and two did not. Age_binned gained 9.8 logL (`ve`; −4151.4 vs −4161.3) and moved `base_beta` from 1.50 to 2.5–2.6; infnum+age gained 1.9 (−4141.9 vs −4143.8) with `base_beta` 2.1–2.2. Infnum and monotone infnum are unchanged to two decimals (−4133.18, −4158.30). The ranking is now infnum > infnum+age > age_binned > monotone infnum (exp112 had monotone ahead of age_binned). Infnum's lead over infnum+age shrinks from 10.6 to 8.7 logL (`ve`), and age_binned's gap to infnum+age from 17.5 to 9.5.

![Best logL by structure under the 1.5 and 6.0 bounds, and fitted base_beta by structure](figures/wide_beta_comparison.png)

## Observations

1. **Best logL (`ve` / `shape`), exp114 vs exp112:** infnum −4133.18 / −4131.74 (0.00 change); infnum+age −4141.91 / −4141.45 (+1.88 / +1.66); monotone −4158.30 / −4157.29 (0.00); age_binned −4151.41 / −4150.90 (+9.84 / +9.54). Seed spread: 0.00 for infnum and monotone, 0.30–0.37 for infnum+age, 0.02–0.04 for age_binned.
2. **`base_beta` is no longer at a bound where it moved.** Infnum+age 2.05–2.27 and age_binned 2.51–2.60 are interior to [0.05, 6.0]. Exp112's reading that those two were bound-limited was right. Cohort VE is similar to exp112 (infnum+age 0.368, age_binned 0.365 in `ve` mode).
3. **Infnum and monotone did not move, and I cannot say why.** All three seeds in each reproduce the exp112 solution to 8 digits (`base_beta` 1.500 / 1.450 in `ve` mode), which are the warm-start solutions. So the wider search found nothing better, but it may simply not have left the warm-start basin. These two stayed at about 1.5 while the other two moved to 2–2.6; whether a higher-`base_beta` basin exists for them was not tested separately (for example by seeding from the infnum+age solution).
4. **The infnum solution is the same.** `order_mult` [0.05, 0.98, 0.05], maternal duration 30 d, `p_U` 0.387, VE 0.288, `sus_r3` 0. The implausible features noted in exp112 (order-2 ≫ order-1, short maternal protection) did not change.
5. **Infnum+age again sits at the multiplier bound.** Best `ve` fit `order_mult` [1.0, 1.0, 0.05], i.e. `symp_r2` = 1.0 as in exp110; maternal duration 104 d, `p_U` 0.736, `sus_after_1` 0.99, `sus_r2` 0.16, `sus_r3` 0.
6. **The two exp112 comparisons are not independent of the bound.** The earlier statement that age_binned was 17.5 behind infnum+age was partly a bound artefact; it is now 9.5. Infnum+age is still ahead after the parameter penalty (AIC 8311.8 vs 8326.8 in `ve` mode; 14 vs 12 parameters).

## Acceptance

Usable as evidence that exp112's ranking of the top two (infnum, then infnum+age) is unchanged and that age_binned was disadvantaged by the 1.5 bound. Not usable to say monotone infnum is worse than age_binned in general (the infnum and monotone fits may be stuck near their warm starts). The Malawi impact and booster results (exp111, 115) were built on infnum+age ridges from exp110 with the 1.5 bound; the infnum+age optimum has moved (+1.9 logL, `base_beta` 1.48 → 2.1), and those impact grids have not been rerun on it. Conditional on `m = 0.43`.

## Next

- Rerun the order-2 profile (exp110) with the wide bound, then the Malawi impact (exp111/115) on those ridges, to see whether the infnum+age impact and the 75% result move with `base_beta` ≈ 2.
- Test whether infnum and monotone have a higher-`base_beta` basin (seed their search from the infnum+age and age_binned solutions).
- Run the population impact on the infnum ridge under the new maternal mechanism, as a bracket against infnum+age.

## Artifacts

- `run_one_fit.py` — one fit (copy of exp112's with the widened bound; warm start from exp112); `run.py` — shard runner; `analyze.py` — tables and figure.
- `outputs/fits_{model}_{mode}.jsonl` — 3 fits each (8 files); `outputs/analysis.txt` — all numbers quoted above; `outputs/run_shard{0..3}.log` — shard logs.
- `figures/wide_beta_comparison.png` — left: logL by structure (exp114 dots, exp112 crosses); right: fitted `base_beta` by structure with the exp112 bound dashed.
