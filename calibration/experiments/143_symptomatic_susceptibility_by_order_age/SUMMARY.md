# Exp 143 — Relative susceptibility to symptomatic rotavirus by infection number and age (winning age_binned fits)

**Date:** run and written 2026-11-12 (locally, seconds).

**Question.** The age_binned fits give P(symptomatic | infection) by age and the susceptibility parameters give infection risk by infection number. What is their product, relative susceptibility to symptomatic rotavirus by infection number and age, for the winning fits of each site?

**Method.** For the exp138 winners (Bangladesh cohort age_binned, 6 seeds; India cohort age_binned, 6 seeds; Malawi infnum+age r2 = 1.0, 3 seeds, added as the Malawi winner): sigma = [1, s1, s1·r2, s1·r2·r3] for the 1st, 2nd, 3rd and 4th-or-later infection (`ode_model.sigma_from_params`) times age weight × order multiplier. Maternal protection is not included (`analyze.py`).

**Result.** The fits give almost no protection from one prior infection and a steep drop from the third: relative to the first infection at the same age, the 2nd is about 1.0 (Bangladesh), 0.92 (India), 1.0 (Malawi); the 3rd 0.27, 0.11, 0.16 (Malawi's symptom multiplier for 3rd+ is 0.05, so its 3rd and later infections are about zero); the 4th+ 0.09, 0.02, 0.00. Age: Bangladesh and India peak at 6–11 months (weights 0.32/1.00/0.56 and 0.18/0.78/0.27 for <6/6–11/12+ m); Malawi rises with age (0.25/0.42/0.70).

![Relative susceptibility to symptomatic rotavirus by infection number and age](figures/symptomatic_susceptibility_by_order_age.png)

## Observations

1. `sus_r2` and `sus_r3` are cumulative ratios (susceptibility to the 3rd infection is `sus_after_1 × sus_r2`, to the 4th+ `sus_after_1 × sus_r2 × sus_r3`), so the 2nd-infection susceptibility is `sus_after_1`, which is 0.92–1.0 in these fits.
2. Seed spread is widest for the 3rd and 4th+ infections (Bangladesh 3rd 0.20–0.37, 4th+ 0.003–0.16).
3. Literature values (σ 0.61/0.48/0.33, symptom probabilities 0.30/0.28/0.19) give relative symptomatic susceptibility 1.0, 0.57, 0.29, 0.23 (see [exp145](../145_infnum_to_agebinned_mapping/SUMMARY.md)).

## Acceptance

Usable as a picture of what the winning fits assume about protection by infection number and age. Not a fit result in itself: maternal protection (which lowers infant risk separately) is omitted, and the Malawi panel is not age_binned. Conditional on the fits of exp102 and exp116.

## Next

- Compare with the literature-prior infnum fits of exp146–148 when finished.

## Artifacts

- `analyze.py`; `outputs/symptomatic_susceptibility.csv`, `outputs/analysis.txt`; `figures/symptomatic_susceptibility_by_order_age.png`.
