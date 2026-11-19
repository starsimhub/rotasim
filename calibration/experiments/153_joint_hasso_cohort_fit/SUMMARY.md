# Exp 153 — Joint fit of a birth cohort and the Hasso hospital case-age curve (Bangladesh, India)

**Date:** run 2026-11-13 on zebra (launched after exp152 finished); written 2026-11-16.

**Question.** Exps 141/148/152 fitted the cohort data and the Hasso hospital case-age curve of the same country separately. Can one natural-history parameter set (sigma, maternal duration, symptom model, take) fit both the birth cohort (Bangladesh: MAL-ED; India: Vellore) and the Hasso curve of that country, and does it need a separate force of infection (`base_beta`) for the two data sets? Motivated by exp154, which noted that a hospital curve and a cohort measure different severity-by-age links.

**Method.** `run_joint_fit.py` maximises the cohort composite (symptomatic incidence by age, repeat fraction, first-infection times, VE anchor, take prior; as exp147/148/152) + `SCALE_H` × the Hasso multinomial log-likelihood + the exp146/152 literature priors. `SCALE_H = min(1, 1000/N)`, so Bangladesh (N = 7,296) is down-weighted to 0.137 and India (N = 930) enters at 1.0. Two variants: **shared** (one `base_beta`) and **sepfoi** (extra `log_base_beta_hasso`). Two structures: infnum and age_binned. Differential evolution, 2 seeds (901, 902) per site × structure × variant = 16 fits, all `rc = 0`.

**Result.** **India needs a separate FOI for the hospital curve; Bangladesh does not.** Allowing separate FOIs improves India's objective by +25.3 (age_binned) and +23.7 (infnum), with `base_beta_hasso` 3.2–3.4× the cohort `base_beta`. For Bangladesh the gain is +0.7 / +0.9 and the two betas are within 6–21% of each other. The structures are indistinguishable for India (age_binned − infnum = +0.2 shared, +1.9 sepfoi); for Bangladesh age_binned is ahead by about +15.5 (see observation 3 for why this is not like-for-like).

![Objective, cohort and Hasso log-likelihood by site, structure and FOI variant](figures/joint_fit_comparison.png)

## Observations

1. **Bangladesh: one FOI is enough.** Best-of-2 objective, shared → sepfoi: age_binned −1784.5 → −1783.9, infnum −1800.2 → −1799.3. Fitted `base_beta` (cohort / Hasso): age_binned 1.75 / 1.87, infnum 1.84 / 2.24. The extra parameter buys under 1 log-likelihood unit.
2. **India: the cohort and the hospital curve pull the FOI apart.** Shared → sepfoi: age_binned −1992.4 → −1967.1, infnum −1992.6 → −1968.9. Cohort `base_beta` 0.43 (age_binned) / 0.37 (infnum) against Hasso 1.46 / 1.19. The cohort composite improves by 19.7 (age_binned) and 7.3 (infnum) and the Hasso log-likelihood by 4.3 and 16.2, so both sides gain from the split.
3. **Structure comparison.** Bangladesh: age_binned total is higher by 15.6 (shared) and 15.4 (sepfoi). The cohort composite is better by about 20 under age_binned (−209 to −214 vs −230 to −243), while the Hasso term is better by 40–90 unscaled (×0.137 ≈ 5–12) under infnum. Objectives are not strictly like-for-like: infnum carries a prior on P(symptomatic) by order (log-prior −4 to −21) that age_binned does not. India: no preference (0.2–1.9).
4. **Non-monotone P(symptomatic) by order in infnum.** Bangladesh infnum shared seed 901: [0.03, 0.78, 0.005]; India shared: [0.30, 0.00, 0.00 to 0.07]; sepfoi India [0.12–0.13, 0.45–0.46, 0.10–0.12]. The literature prior is [0.30, 0.28, 0.19] (sd 0.10). This is the same order-2 ≫ order-1 pattern flagged for Malawi in exp98.
5. **Bangladesh infnum seeds find different optima.** sepfoi seed 901: objective −1802.3, maternal 217 d, `base_beta` 5.32, take 0.71, P(symptomatic) [0.42, 0.39, 0.09]; seed 902: −1799.3, maternal 81 d, `base_beta` 1.85, take 0.94, [0.03, 0.69, 0.22]. A 3-unit gap with very different parameters, so infnum is not converged or is on a ridge there. age_binned seeds agree better (objective within 0.5 for shared and sepfoi).
6. **India take is unstable.** Fitted `course_take`: infnum shared 0.37, sepfoi 0.86–0.87; age_binned shared 0.52–0.55, sepfoi 0.61–0.63. The adopted pin is 0.5/0.6 (India TN-design, see memory), so only some fits land near it.
7. **Harness equivalence.** `outputs/equivalence.txt`: the cohort worker and the Hasso harness give the same equilibrium FOI (0.006911, rel diff 0) and identical unvaccinated cumulative symptomatic episodes at 3–24 m, so the shared-parameter coupling does not change the underlying model.

## Acceptance

Usable for the following: **India should be fitted with separate FOIs when the cohort and the Hasso curve are combined; Bangladesh can use one.** Not usable for a structure verdict (Bangladesh differences confounded by the symptom prior, India indistinguishable) or as converged infnum estimates for Bangladesh (observation 5). Only 2 seeds per fit, 60 iterations of differential evolution, one Hasso weight (`HASSO_W = 1`, `N_EFF = 1000`), and no weight sensitivity was run. Results are point fits without uncertainty.

## Next

- Why does the Vellore cohort FOI differ from the India hospital FOI by about 3×? Candidates are age-structure of the cohort, urban/rural, and the Hasso severity filter. A hospital-severity link (P(severe | symptomatic) by age) is the natural extra parameter.
- Check sensitivity of the India result to `HASSO_W` and `N_EFF`, since the Hasso term is down-weighted in Bangladesh but not in India.
- More seeds for Bangladesh infnum before using it downstream.

## Artifacts

- `run.py` / `run_joint_fit.py` — orchestrator and fit; `launch_after_152.sh` — zebra launcher (waits for exp152 tmux sessions); `equivalence_check.py` → `outputs/equivalence.txt`.
- `summarize.py` → `outputs/analysis.txt` (all numbers quoted above) and `figures/joint_fit_comparison.png`.
- `outputs/fits_{site}_{model}_{shared|sepfoi}.jsonl` — one record per seed; `outputs/run_*.log`, `outputs/chain.log`, `outputs/launch.log` — run logs. The four `*_shared.jsonl.local_bak_1116` files are older local copies replaced by the zebra versions.
