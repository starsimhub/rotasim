# Exp 146 — Hasso infnum refit with literature priors (Bangladesh, India, Malawi)

**Date:** run 2026-11-12 on zebra (9 fits, 39–75 min each); written 2026-11-13.

**Question.** The unconstrained Hasso infnum fits (exp124) give implausible natural histories (non-monotone P(symptomatic) by order, σ after three infections near 0). What do they look like when the fit is pulled towards the published infnum values?

**Method.** Exp124/127/132/141 Hasso infnum setups (case-age distributions; Malawi ITS anchor at take 0.6, Bangladesh and India as in exp141/124) plus Gaussian priors centred on the literature values: σ after 1/2/3 infections 0.61/0.48/0.33 (sd 0.15), P(symptomatic | infection) by order 0.30/0.28/0.19 (sd 0.10), maternal mean duration 180 d (sd 50 d). `base_beta` bound widened to 6.0. Case-age log-likelihood scaled by min(1, 1000/N), which gives a factor 0.137 for Bangladesh (N = 7,296) and none for India and Malawi. 3 seeds per country (601–603) (`run_one_fit.py`, `run.py`).

**Result.** The priors fix the order pattern but not the third-infection susceptibility. P(symptomatic) is now monotone in every country (0.36/0.23/0.06, 0.06/0.34/0.14 for India, 0.24/0.35/0.07), where the unconstrained fits had 0.05/0.75/0.05, 0.10/0.99/0.18 and 0.10/0.59/0.13. σ after the third infection stays at 0.00–0.01 against the prior mean 0.33. All three seeds in each country converge to the same solution (objective spread ≤ 0.02).

![Fitted susceptibility, symptom probability by order and maternal duration against the literature values and the unconstrained exp124 fits](figures/prior_fits_vs_literature.png)

## Observations

1. **Susceptibility (σ after 1 / 2 / 3 infections):** Bangladesh 0.65 / 0.43 / 0.00; India 0.67 / 0.34 / 0.01; Malawi 0.71 / 0.19 / 0.00; literature 0.61 / 0.48 / 0.33. First-infection σ is near the literature in all three; the drop from the second infection onward is steeper.
2. **Symptom probability by order:** Bangladesh 0.36 / 0.23 / 0.06; India 0.06 / 0.34 / 0.14; Malawi 0.24 / 0.35 / 0.07. India still has a first-infection probability of 0.06 against a prior of 0.30 (about 2.4 prior sd away), so the data resist the prior there; Bangladesh and Malawi sit within one sd of it for orders 1 and 2.
3. **Cost in natural-history logL (exp146 vs exp124 best, unscaled):** Bangladesh −42.7 (−11336.4 vs −11293.7; about 6 on the scaled objective); India −0.9 (−1675.5 vs −1674.6); Malawi −5.7 (−1456.8 vs −1451.1; the Malawi fit also carries the ITS VE anchor, so this comparison is not clean). So India's data barely distinguish the literature-like structure; Bangladesh's high-N curves do.
4. **Maternal duration:** Bangladesh 236–239 d (prior mean 180 d, so it overshoots it); India 60–61 d and Malawi 95 d stay well below 180 d, pulled up from the unconstrained 49 d and 54 d but still 1.7 (Malawi) and 2.4 (India) sd under the prior.
5. **`base_beta`:** 2.5–2.95 (Bangladesh), 1.8 (India), 1.9 (Malawi), all interior to the bound of 6.0.
6. **Take / VE outputs:** Bangladesh take fixed at 0.7 (fitted p_U 0.99, ve1 0.43–0.44, ve2 0.47–0.48); India fitted take 0.41 (VE1 0.36); Malawi take fixed at 0.6 (VE 0.278). The Malawi fits stopped at 80 iterations (population 12).
7. **Seeds agree to 0.02 objective units** in every country, which suggests a single basin from the warm starts, not necessarily the global optimum (warm starts were the same in all seeds).

## Acceptance

Usable as the literature-prior Hasso infnum parameter sets for the three sites (monotone symptom pattern, σ₁ near literature). Not usable to claim literature-consistent immunity: σ after three infections is 0 in every fit even with a prior pulling it to 0.33, and Bangladesh's maternal duration (237 d) and India's take (0.41) are outside plausible ranges. Conditional on the prior widths (sd 0.15 / 0.10 / 50 d), the 1000-pseudo-case scaling for Bangladesh, warm starts, and (for Malawi) 80 iterations.

## Next

- Run the booster/impact simulations on these fits (exp138/149-style) to see how much the order structure changes VE and booster benefit.
- Test whether a looser or tighter prior on σ after three infections changes the zero (the likelihood may be driving it through `base_beta`; compare the exp144 plateau).
- Compare with the cohort fits: [exp147](../147_infnum_literature_priors_cohort/SUMMARY.md) (Bangladesh), [exp148](../148_india_cohort_infnum_litprior/SUMMARY.md) (India).

## Artifacts

- `run_one_fit.py`, `run.py`, `launch_after_144.sh`, `analyze.py` (also used by exp147/148).
- `outputs/fits_{bangladesh,india,malawi}_infnum_litprior.jsonl` (3 fits each), `outputs/analysis.txt` (all numbers), `outputs/run_*.log`, `outputs/chain.log`.
- `figures/prior_fits_vs_literature.png` — rows: country; columns: σ after k infections, P(symptomatic) by order, maternal duration against `base_beta` (blue: 3 seeds, red: exp124 unconstrained best, black star: literature, dotted: 180 d).
