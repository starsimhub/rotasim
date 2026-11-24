# Exp 161 — Hasso infnum fits with the natural history fixed at published values

**Date:** run 2026-11-20 to 2026-11-23 on zebra (shared, niced scheduler); written 2026-11-23.

**Question.** What does it cost the infnum-preferring Hasso sites (India, Malawi, Bangladesh, Guatemala) to hold the natural history at published values with only the rest fitted, and what do those models then predict for goodness of fit and for booster VE, compared with the cohort-supported fits? Exp146/155 used Gaussian priors; the exact-values test existed only for Mexico (exp160).

**Method.** `run_fixed_hasso.py`: exp146/155 setups (case-age curve + site VE anchor, take as before), `base_beta` bound 6.0, no priors, objective = joint − (1 − SCALE) × case-age logL. Four variants, seeds 1401 and 1402 (32 fits): **free** (reference), **vellore** (sigma 0.61/0.48/0.33, P(symptomatic) 0.30/0.28/0.19, maternal 180 d; 7 df; Gladstone 2011 values as used in exp146), **velaz** (sigma 0.62/0.40/0.34, Velazquez 1996 NEJM abstract; 3 df) and **gladsig** (sigma 0.61/0.48/0.33 only; 3 df; added after the first fits for a sigma-for-sigma comparison). Thresholds (half the chi-square 95% point) 7.03 and 3.91, fixed in the README before the runs. `analyze_costs.py`, `gof_hasso161.py`, `project_boosters.py` (exp139/140 machinery, mode B, course take 0.7 capped where the fit's maternal duration makes 0.7 unreachable, booster from 2035) and `plot_boosters.py`.

**Result.** **Fixing the Vellore values makes the Hasso curves unfittable; fixing only sigma costs little at three sites and rejects at Malawi; the Velazquez and Gladstone sigma sets are interchangeable.**

| Site | free objective | Vellore values (7 df, thr 7.03) | Velazquez sigma (3 df, thr 3.91) | Gladstone sigma (3 df, thr 3.91) |
|---|---|---|---|---|
| India | −1674.67 | 368.75, rejected | 3.59, borderline | 3.52, borderline |
| Malawi | −1452.31 | 318.65, rejected | 10.13, rejected | 10.17, rejected |
| Bangladesh | −1552.51 | 523.45, rejected | 3.10, borderline | 3.08, borderline |
| Guatemala | −177.09 | 36.61, rejected | 0.00, not rejected | 0.00, not rejected |

![Projected VE with a blind 9-month booster from 2035, fits with fixed natural history against cohort and earlier Hasso fits](figures/booster_projection.png)

## Observations

1. **The Vellore variant collapses.** India, Malawi and Guatemala return zero-transmission fits whose predicted case-age shares are exactly uniform (1/9 per bin; India case-age logL −2043.42 = 930 × ln(1/9)). Bangladesh transmits but puts about 47% of predicted cases at 24 months or older (observed 4.7%; 29% against 1.0% from 36 months). A probe of one random feasible draw for India, scanning `base_beta` 0.02 to 6, scored every endemic solution below the uniform fit, so the collapse looks like the constrained optimum rather than a missed search, but this is one draw. The VE anchors reported by the collapsed fits are not meaningful.
2. **Sigma alone is not the cause.** Velazquez and Gladstone sigma give costs within 0.1 of each other at every site (the two sets differ by at most 0.08), so the Vellore failure comes from P(symptomatic) 0.30/0.28/0.19, the 180 d maternal period, or both. The variants do not separate those two.
3. **Sigma fixed:** India 3.6 and Bangladesh 3.1 sit within 0.4 to 0.8 of the 3.91 threshold (borderline); Malawi 10.1 is above it, partly through the ITS anchor (VE 0.505 against 0.37); Guatemala costs nothing (91 pseudo-cases cannot separate anything).
4. **Fitted natural history moves a lot.** With sigma fixed, P(symptomatic) is non-monotone (India 0.06/0.83/0.01, Malawi 0.82/0.08/0.00), maternal duration is 25 d (India) to 225 d (Bangladesh), and `base_beta` is 0.07 to 0.11 against 1.9 to 6.0 in the free fits, i.e. near the transmission threshold. The free fits themselves are not well identified: Malawi's sits on the `base_beta` bound (6.0), Guatemala's has P(symptomatic) 1.0/0/0.
5. **Goodness of fit.** The free, Velazquez and Gladstone-sigma fits match the Hasso case-age curves to within 0.03 per bin (Guatemala 0.034); the Vellore fits do not.
6. **Booster projections differ strongly from the cohort-supported fits.** Under-2 VE primary-only in 2034 / increment from a 2035 booster in 2036: Malawi sigma-fixed 72 / 13 points against surveillance infnum + age 52 / 24; Bangladesh sigma-fixed 49 / 16 against cohort age_binned 44 / 43; India sigma-fixed 17 / 24 against cohort age_binned 64 / 27, rising to about 57 in 2046 as primary VE rises. The sigma-fixed fits decline with a per-fit decay constant k of 0.016 to 0.023 against 0.07 to 0.08 for the free fits, which reflects their near-threshold `base_beta`; the Vellore Bangladesh fit (increment 15) is shown only to illustrate the failed fit.

## Acceptance

Usable conclusion for the collaborator question: **taking the immune parameters from published data and fitting the rest under infnum does not work for the Hasso curves when P(symptomatic) and maternal duration are also fixed (cost 37 to 523), and fixing only sigma changes the projected VE and booster benefit substantially relative to the cohort-supported fits even where the likelihood cost is small.** Limits: point fits of differential evolution with two seeds that agree to 0.01 (Malawi free seeds differ by 2.8, so its reference is the better seed); costs are approximate likelihood ratios on smoothed curves (Bangladesh down-weighted to 1000 effective cases); the collapse is not proven to be the global constrained optimum; Guatemala is not projected (no exp140 site settings); projections cap the take at 0.674 to 0.68 for Bangladesh fits and use a common 0.7 elsewhere; Velazquez risk ratios are from the abstract; the sigma-fixed fits' `base_beta` near the threshold makes their projections sensitive to the decline rate.

## Next

- Separate P(symptomatic) from the 180 d maternal period: fix each alone (the reverse of exp160's follow-up).
- Hasso fits with P(symptomatic) monotone (mono) and infnum + age under fixed sigma, to see whether the non-monotone P(symptomatic) drives the projection difference.
- Population-level `base_beta` and take sensitivity for the near-threshold fits before quoting a projected VE.

## Artifacts

- `README.md` (design, thresholds, addenda before runs); `run_fixed_hasso.py`, `scheduler.py`, `jobs.txt`; `analyze_costs.py` → `outputs/analysis.txt`; `gof_hasso161.py` → `figures/gof_<site>.png`, `outputs/gof_numbers.txt`; `project_boosters.py` → `outputs/booster_raw.jsonl`; `plot_boosters.py` → `figures/booster_projection.png`, `outputs/booster_table.txt`.
- `outputs/fits_<site>_<variant>.jsonl` — one record per seed; `outputs/run_*.log`.
