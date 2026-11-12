# Exp 145 — Literature infnum parameters mapped to age_binned weights and reinfection rates by age

**Date:** run and written 2026-11-12 (locally, about 1 minute).

**Question.** Literature infnum parameters (AK): susceptibility after 1 / 2 / 3 infections 0.61 / 0.48 / 0.33 (σ = [1, 0.61, 0.48, 0.33]); P(symptomatic | infection) by order 0.30 / 0.28 / 0.18 (4th+ 0.21); maternal protection about 180 d. What age_binned weights (P(symptomatic | infection, age) for <6, 6–11, 12+ months) do those parameters imply, and what reinfection rates by age go with them, compared with the fitted age_binned weights?

**Method.** The exp101 cohort ODE (`simulate_cohort`, unvaccinated, 0–60 months) with these σ and order probabilities gives infections by age and order for a grid of forces of infection (0.2–8 per year; maternal 180 d, with 30 d and 4th+ = 0.21 as sensitivities). The implied age_binned weight for an age group is the infection-weighted mean symptom probability; reinfection share is the proportion of infections that are order ≥ 2. The same calculation is repeated at the equilibrium FOI of each exp138 winner (Bangladesh and India cohort age_binned, Malawi infnum+age r2 = 1.0). `run.py`, `analyze.py`.

**Result.** Literature infnum implies an almost flat age pattern: the <6 and 6–11 month weights are 0.30 and the 12+ month weight falls from 0.29 to 0.19 as FOI rises from 0.2 to 5.8 per year (more infections are reinfections). The fitted age_binned weights are far from that: Bangladesh 0.32 / 1.00 / 0.56 and India 0.18 / 0.78 / 0.27, a 3–4× peak at 6–11 months.

![Implied age_binned weights, reinfection share by age and year-1 infections against FOI](figures/infnum_to_agebinned_mapping.png)

## Observations

1. **Implied weights, 180 d maternal** (`outputs/analysis.txt`): FOI 0.52 per year 0.30 / 0.30 / 0.28; 1.37: 0.30 / 0.30 / 0.24; 3.59: 0.30 / 0.29 / 0.21.
2. **Reinfection share by age** at FOI 1.37 per year: 0–6 m 0.01, 6–12 m 0.11, 12–24 m 0.50, 24–36 m 0.84; at 0.52: 0.01 / 0.04 / 0.22 / 0.47.
3. **At each winner's own FOI** (median over seeds): Bangladesh 1.60 per year, fitted 0.32 / 1.00 / 0.56, literature-implied 0.30 / 0.30 / 0.23; India 0.49, fitted 0.18 / 0.78 / 0.27, implied 0.30 / 0.30 / 0.28; Malawi 8.86, implied 0.30 / 0.28 / 0.19 (the Malawi fit's weights, 0.25 / 0.42 / 0.70, are multiplied by order multipliers 1 / 1 / 0.05, so they are not the same quantity).
4. **Year-1 infections per child** at the fitted FOI: Bangladesh 1.07 in the fit against 0.60 with literature σ and 180 d maternal protection; India 0.41 against 0.23; Malawi 1.90 against 1.53. Gladstone's Vellore cohort has 1.20. Literature σ would need about 3.6 per year to give about 1.0 in year 1.
5. **Reading.** Symptomatic incidence is infection incidence times P(symptomatic | infection), and the data fix the product. With P(symptomatic) near 0.30, the infection incidence has to be higher than the cohort age_binned fits imply, by about a factor of 3 at 6–11 months. That is the direction of the Hasso fits (higher `base_β`, long maternal duration) and of the Gladstone year-1 rate. This is an argument from the structure, not something I tested by refitting.

## Acceptance

Usable as the ballpark map from literature infnum parameters to age_binned weights, and as a check that the cohort age_binned weights (peaking at 1.0 and 0.78 at 6–11 months) are not compatible with literature-level symptom probabilities at the fitted FOI. Not a fit: nothing was optimised against case data, FOI is a free grid (not matched to any site's symptomatic incidence), and the Malawi comparison is not like for like. Conditional on the exp101 cohort ODE (infection hazard = FOI × σ × susceptible; 4th+ shares the order-3 symptom probability), unvaccinated.

## Next

- Refit infnum with literature-centered priors on σ and the order probabilities and a maternal-duration prior near 180 d (priors, not hard bounds), per site, and then derive age_binned warm starts by this mapping.
- Choose the weight of the case-age likelihood (pseudo-counts overstate precision, exp124), since it decides whether the priors can bind.

## Artifacts

- `run.py` (grid and fitted-FOI runs), `analyze.py`; `outputs/results.json`, `outputs/analysis.txt`; `figures/infnum_to_agebinned_mapping.png` (implied weights with fitted age_binned markers; reinfection share by age; year-1 infections against FOI).
