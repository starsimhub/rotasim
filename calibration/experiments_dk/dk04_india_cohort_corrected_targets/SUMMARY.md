# dk04 — On Alicia's incidence targets, the infection-order model still cannot make the 6–11-month peak

**Date:** 2026-12-17 (fits 00:09–01:00 UTC on Coiled spot; closed the same night).
**Parent:** [`dk03_india_cohort_smc_eq`](../dk03_india_cohort_smc_eq/SUMMARY.md).
**Uses:** `dk02_india_cohort_fast_likelihood` (model, copied into `model/`), `dk01_india_cohort_smc_slice` (sampler and
runner, copied here).

**Requested and produced.**
- Requested: a refit of the infection-order model on Alicia's incidence targets, with one maternal-duration parameter
  replacing five, and the code carried in this folder. Four replicates × 20,000 particles, the posterior predictive
  check, and the log evidence as the reference for dk05–dk07.
- Produced:
  - all of the above;
  - `outputs/posterior_thinned.npz` (1,000 draws per replicate), `outputs/ppc_draws.npz` and `outputs/ppc_summary.json`;
  - three figures.
- The full particle sets (4 MB each) stay out of git, in blob `20261216-rotasim-smc-slice` under
  `outputs/dk04-n20k/r00_n20000_s30/` (and `r01`–`r03`).

**Question.** dk01–dk03 had used a stale local incidence file. On the targets Alicia's runs used, the data peak at
6–11 months: 0.40 / 1.71 / 0.61 symptomatic cases per 100 person-months at under 6, 6–11 and 12–23 months. Does the
infection-order model fit that shape?

**Result.** No.
- **Reproducible:** the four replicates agree (R-hat 1.00; log evidence −283.18 to −283.21).
- **Flat profile:** the posterior predictive incidence is 0.88 / 0.88 / 0.77 against data of 0.40 / 1.71 / 0.61. The
  three-bin shape test gives p = 0.004.
- **The biggest miss is the peak:** 23 cases at 6–11 months where the model expects about 12.
- **Everything else fits:** age at first infection, the repeat fraction and the VE anchor.
- **Maternal protection near zero:** with maternal immunity able only to block infection, the fit wants it almost gone.
  The median duration is 14 days [90%: 8–31]. 9% of draws sit within a day of the new 7-day lower bound.

**Expectation.** Met: the profile stays flat and overshoots at 12–23 months (0.77 against 0.61) as well as under
6 months, `p_symp_order2` stays above `p_symp_order1` (0.46 against 0.39), and the replicates agree. **Refuted if**
(shape p > 0.1) did not happen, so the theory that corrected targets suffice is refuted.

**Theories.** The infection-order model is adequate once the targets are corrected (T03): **refuted.**
- Step 1 held: the targets reproduce her exp148 log-likelihoods to 0.002.
- Step 2 held: the data peak.
- Step 3 held: the model stays flat.
- The prediction was correct, and it refutes the theory: shape p = 0.004.

**Learning** (flat prior → pooled posterior, `learning.py`):

| Parameter | Contraction | Shift (prior sds) |
|---|---|---|
| `log_base_beta` | 0.89 | −0.72 |
| `log_maternal_mean_days` | 0.86 | −1.11 |
| `p_symp_order1` | 0.83 | −0.33 |
| `course_take` | 0.63 | +0.21 |
| `sus_after_1` | 0.32 | +0.42 |
| `p_symp_order2` | 0.30 | −0.06 |
| `sus_r2` | 0.15 | −0.64 |
| `p_symp_order3plus` | 0.08 | −0.27 |
| `sus_r3` | 0.02 | −0.36 |

![Posterior predictive check against every likelihood term. Incidence by age (left): the model is flat at about
0.8–0.9 per 100 person-months, against data of 0.40, 1.71 and 0.61; the 6–11-month point sits well above the model's
90% interval. The repeat fraction (model 0.09 against 0.14) and the VE (0.35 against 0.355) fall inside the data's
intervals, and age at first infection overlaps at 6, 12, 18 and 24 months](figures/ppc.png)

![5/50/95% of each parameter for each of the four replicates: the bars coincide](figures/replicate_agreement.png)

![Pooled marginals across each parameter's bounds. log_maternal_mean_days is pushed toward its lower bound (7 days);
sus_r3 and p_symp_order3plus are close to flat](figures/marginals.png)

## Observations

1. **The misfit is the peak, not the under-6 bin alone.** On the corrected targets, the 6–11-month bin carries most of
   the shortfall: expected about 12 cases, observed 23. The under-6 and 12–23-month bins are high by about 6 and 4
   cases. dk03's framing, "too many symptomatic infants under 6 months", described the stale data.
2. **With full blocking, the data want maternal protection gone.** Freed from the old box's floor of about 25 days,
   the duration falls to 14 days [8–31] and presses on the new 7-day bound. Early first infections (7% by 6 months)
   rule out any long period of complete protection.
3. **`p_symp_order2` above `p_symp_order1` persists** (0.46 against 0.39), but less extreme than in dk03 (0.70 against
   0.55, on the stale targets).
4. **The ridge is as before:** `log_base_beta` against `sus_r2` (−0.60), and `course_take` against the order-1 and
   order-2 symptom probabilities through the VE anchor (−0.40, +0.51).
5. **Cost:** 13.0M model runs and 48–53 minutes per replicate on one 32-vCPU spot VM, 7 stages. No restarts or stalls;
   the worker pool recycled 20 times per fit, as designed.

## Next

Which structure makes the peak? dk05 (maternal antibody softens disease), dk06 (symptom multiplier under 6 months)
and dk07 (Alicia's age-binned symptoms) ran in parallel from this base; see their SUMMARYs and dk07's model comparison.

**Skills used:** `project-workflow`, `misfit-diagnosis` (triage, levers, theory cards), `experiment-close`,
`bayes-decision-idm:coiled`, `dataviz`.

**Branch:** live
