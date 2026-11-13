# Exp 147 — Bangladesh MAL-ED birth-cohort infnum refit with literature priors

**Date:** run 2026-11-12 on zebra (3 fits, 22–45 min each); written 2026-11-13.

**Question.** The Hasso fits (exp146) and the MAL-ED birth cohort imply very different regimes. With the same literature priors, how close does the cohort infnum fit come to the published values?

**Method.** The exp102 Bangladesh infnum fit (`bd_infnum_freetake`: symptomatic incidence by age, repeat-infection fraction, first-infection times, two-window PROVIDE VE anchor, course take free) with the exp146 priors (σ 0.61/0.48/0.33 sd 0.15, P(symptomatic) 0.30/0.28/0.19 sd 0.10, maternal mean 180 d sd 50 d) and `base_beta` bound widened to log 6.0. Seeds 701–703, population 15, 60 iterations (`run_one_fit.py`, `run.py`).

**Result.** The cohort data accommodate the priors much better than the Hasso data do: σ after 1/2/3 infections 0.80–0.85 / 0.49–0.54 / 0.41–0.45 and P(symptomatic) 0.42–0.43 / 0.46–0.47 / 0.30–0.32 are monotone and much nearer the literature than the Hasso fits (σ₂ within 0.06 and σ₃ within 0.12 of the prior mean; P(symptomatic) 0.12–0.18 above the prior at each order). The cost is 5.7–7.2 logL against the unconstrained fit (joint no-prior logL −211.1 to −212.6 vs −205.4), and maternal duration stays at 54–62 d.

![Fitted susceptibility, symptom probability by order and maternal duration against the literature values and the unconstrained exp102 fit](figures/prior_fits_vs_literature.png)

## Observations

1. **Seeds agree:** objective −219.08, −219.41, −219.42; σ and P(symptomatic) within 0.05 across seeds.
2. **Unconstrained baseline (exp102 best of 6, seed 2):** σ 1.0 / 0.32 / 0.32, P(symptomatic) 0.39 / 0.73 / 0.56, joint logL −205.39, so the prior mostly removes the non-monotone second-infection peak and the 3rd+ P(symptomatic) of 0.56.
3. **Maternal duration 54–62 d** against a prior mean of 180 d (about 2.4 sd below), so the cohort data still want short maternal protection, consistent with the 25–39 d of the earlier cohort fits.
4. **`base_beta` 0.07** (log −2.6), a different FOI regime from the Hasso fits (1.8–2.95 in exp146).
5. **VE anchors:** ve1 0.44–0.46 (PROVIDE year 1 target 0.507 ± 0.079), ve2 0.33–0.36 (target 0.244 ± 0.157).
6. **Course take is 0.98–0.99, at its upper bound of 0.99.** The unconstrained exp102 fit was also at 0.99, so the priors did not cause it; it means the fit needs near-perfect take to reach the PROVIDE anchor with this immunity structure, which is not a credible vaccine take and shows the structure and anchor are in tension.
7. Only 60 iterations at population 15 (fewer than the Hasso fits); seed agreement suggests convergence but this was not tested with more.

## Acceptance

Usable as the Bangladesh cohort infnum parameter set with literature priors for comparing σ and symptom structure across fits. Not usable for VE or booster claims because course take is pinned at its bound. Conditional on the prior widths, 60 iterations, and the exp102 anchor design.

## Next

- Rerun with course take pinned at 0.6–0.7 (as the Hasso fits) to see what the anchor costs.
- Booster impact on this ridge (exp138/149-style) and comparison with exp146 Bangladesh.
- India counterpart: [exp148](../148_india_cohort_infnum_litprior/SUMMARY.md).

## Artifacts

- `run_one_fit.py`, `run.py`, `analyze.py`.
- `outputs/fits_bangladesh_cohort_infnum_litprior.jsonl` (3 fits), `outputs/analysis.txt`, `outputs/run_bangladesh_cohort.log`.
- `figures/prior_fits_vs_literature.png` — σ, P(symptomatic) by order and maternal duration against `base_beta` (blue: seeds, red: exp102 best, black star: literature).
