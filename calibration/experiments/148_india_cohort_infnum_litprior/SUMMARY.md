# Exp 148 — India (Vellore/TN) birth-cohort infnum fit with literature priors

**Date:** run 2026-11-12/13 on zebra (3 fits, 17–33 min each); written 2026-11-13.

**Question.** Does the India Vellore/TN cohort, fitted here for the first time with an infnum structure that has three vaccine dose tracks, agree with the published σ and P(symptomatic) values when the priors are applied?

**Method.** New India infnum cohort worker (`make_worker.py` builds `cohort_india_infnum_maternal.py` and `run_one_seed_india_infnum.py` from the exp94 infnum cohort model and the exp102 Bangladesh infnum worker): births 16 / deaths 7 per 1,000, three doses at 42/70/98 d, Tamil Nadu VE anchor 0.355 ± 0.036 at 6–24 months, course take free (floor from the anchor), plus the exp146 priors and `base_beta` bound 6.0. Warm starts from the exp59 India infnum fits. Seeds 801–803, population 15, 60 iterations (`run_one_fit.py`, `run.py`).

**Result.** The India cohort fit is close to the published values: σ after 1/2/3 infections 0.64–0.73 / 0.45–0.49 / 0.17–0.26 and P(symptomatic) 0.30–0.33 / 0.28–0.30 / 0.14–0.20 (prior 0.30 / 0.28 / 0.19). Fitted take is 0.69–0.72 and the TN VE is 0.353–0.356 (target 0.355). Maternal duration is 28–35 d (prior 180 d) and `base_beta` 0.09–0.11.

![Fitted susceptibility, symptom probability by order and maternal duration against the literature values and the unconstrained exp59 fit](figures/prior_fits_vs_literature.png)

## Observations

1. **Objective:** −280.25, −279.96, −280.31 (prior term −4.8 to −5.2); no-prior logL −274.8 to −275.5. Seeds agree on P(symptomatic) to 0.03; σ after three infections ranges 0.17–0.26.
2. **The prior barely binds on symptoms:** P(symptomatic) 0.31/0.29/0.18 (seed 801) is within 0.01 of the prior mean at every order, i.e. the cohort data are compatible with the published values. This is the only fit in the series where that holds.
3. **Compared with exp59 (best of 6):** σ 1 / 0.95 / 0.02 / 0.01 and P(symptomatic) 0.34 / 0.38 / 0.71, so the unconstrained fit has third-infection symptoms *higher* than the first, and almost no susceptibility after the second infection. The exp59 logL (−293.4) is from an older composite and is not comparable.
4. **Maternal duration 28–35 d** is the main departure from the literature (about 3 sd below the prior mean), as in the Bangladesh cohort (54–62 d). Cohort fits therefore agree with each other about short maternal protection and disagree with the Hasso fits (60–239 d).
5. **FOI regime:** `base_beta` 0.09–0.11, in line with the Bangladesh cohort (0.07) and about 15–20× lower than the India Hasso fit (1.8).
6. **Take 0.69–0.72** was free and landed near the 0.7 used elsewhere, unlike exp147 (0.99 at bound).
7. This worker is new; it ran 60 iterations at population 15 and was checked only against the exp59 warm starts, not against a separate implementation.

## Acceptance

Usable as the India cohort infnum parameter set with literature priors, and as the cleanest example in this series of a fit whose symptom probabilities match the published values. The new worker has no independent check, and maternal duration (about 30 d) conflicts with the literature value. Conditional on the TN anchor, three-dose schedule at 42/70/98 d, prior widths and 60 iterations.

## Next

- Booster impact on this ridge; compare with the India Hasso and age_binned fits.
- Reconcile the India cohort and Hasso first-infection ages and maternal durations (28–35 d vs 60 d, `base_beta` 0.1 vs 1.8).
- Independent check of the India infnum worker (for example reproduce the exp59 best logL from it).

## Artifacts

- `make_worker.py`, `cohort_india_infnum_maternal.py`, `run_one_seed_india_infnum.py`, `run_one_fit.py`, `run.py`, `launch_after_147.sh`, `analyze.py`.
- `outputs/fits_india_cohort_infnum_litprior.jsonl` (3 fits), `outputs/analysis.txt`, `outputs/run_india_cohort.log`, `outputs/chain.log`.
- `figures/prior_fits_vs_literature.png` — σ, P(symptomatic) by order and maternal duration against `base_beta` (blue: seeds, red: exp59 best, black star: literature).
