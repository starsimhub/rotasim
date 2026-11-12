# Exp 150 — Why VE falls when burden falls more slowly: swapping one immune ingredient at a time

**Date:** run and written 2026-11-12 (locally, 1,466 s for 2,205 simulations).

**Question.** In [exp140](../140_booster_forecast_rollout_series/SUMMARY.md) and [exp149](../149_booster_forecast_slow_and_no_decline/SUMMARY.md) VE is lower when burden falls slowly (e.g. 2045 primary-only VE 57 / 38 / 53% under slow decline against 68 / 58 / 83% under the fast forecast, Malawi / Bangladesh / India). Is that a property of burden itself, or of particular immune parameters (maternal protection, susceptibility after infection, symptom probabilities)?

**Method.** Steady-state <2 y symptomatic VE (2 or 3 doses, coverage 0.85, course take 0.6; and with the blind 9-month booster) against force of infection (`base_beta` × 0.25–2, seven values) for the winning fits of exp138: Bangladesh and India cohort age_binned (6 seeds each) and Malawi infnum+age r2 = 1.0 (3 seeds). One ingredient is swapped at a time without refitting: maternal protection set to 180 d (`mat180`), susceptibility after 1/2/3 infections set to 0.61/0.48/0.33 (`sig_lit`) or to 1 (`sig_none`), symptom probability set to literature infnum values 0.30/0.28/0.19 (`sym_lit`) or flat 0.30 (`sym_flat`), and all three literature values together (`all_lit`). Course take is 0.6, not 0.7, because at 180 d maternal protection two doses at 6 and 10 weeks cannot reach 0.7 (maximum about 0.675). The x axis is the unvaccinated <2 y symptomatic incidence, so variants are compared at matched burden (`run.py`, `analyze.py`).

**Result.** At matched burden VE is a similar function of burden in all variants (primary-only VE 21–49% across variants and burdens of 0.5–2.0 per 100 person-months; at any one burden the variants span 10–18 points), and VE rises as burden falls in every variant that retains natural protection. Maternal duration and the symptom structure shift the level (maternal 180 d raises VE by about 7–9 points; flat or literature symptom probabilities change it by 1–3) but not the slope. Susceptibility is what carries VE in the age_binned fits: with no natural protection VE is 0 at every burden, and with literature susceptibility the fitted FOI is so high that the median first infection is at 1.8 months and VE is about 1.5%, though VE at matched burden then follows nearly the same curve.

![Primary-only VE against unvaccinated symptomatic incidence by variant](figures/ve_vs_burden_primary.png)

![VE with booster against unvaccinated symptomatic incidence by variant](figures/ve_vs_burden_booster.png)

![VE gain when burden halves, by variant](figures/ve_gain_from_halving_burden.png)

## Observations

1. **VE at matched unvaccinated incidence** (primary / booster %, median over fits; `outputs/ve_at_matched_burden.txt`): Bangladesh at 1.0 per 100 person-months: fitted 30 / 68, maternal 180 d 38 / 69, sig_lit 36 / 70, sym_lit 29 / 62, sym_flat 27 / 60, all_lit 35 / 56; India at 1.0: 37 / 72, 45 / 74, 33 / 60, 37 / 71, 36 / 70, 36 / 56. At 0.5 the spread is 30–45% (Bangladesh) and 39–49% (India) for primary-only.
2. **Gain from halving burden** (points, primary / booster, from each variant's own FOI × 1): Bangladesh fitted 3.7 / 9.6, mat180 4.5 / 8.1, sym_lit 4.2 / 10.6, sym_flat 4.0 / 10.0; India 3.0 / 6.3, 3.6 / 5.3, 3.4 / 6.5, 3.2 / 6.5. Swapping susceptibility gives larger gains (sig_lit 7.2–7.9 / 14; all_lit 11.9–12.5 / 20) because those variants start at much higher burden, where VE is steepest.
3. **Susceptibility carries VE in age_binned.** With σ = 1 after any number of infections (`sig_none`) VE is 0.0% at every FOI in Bangladesh and India: the symptom probability does not depend on infection order in age_binned, so the vaccine's order advance gives no benefit unless later orders are less susceptible. Symptom-only swaps leave VE within about 3 points.
4. **VE depends on when infection happens relative to dosing.** Maternal 180 d moves the median first-infection age from 7.1 to 13.4 months (Bangladesh) and 19.7 to 25.8 months (India) and raises VE by 7–9 points; literature susceptibility moves it to 1.8 months (before the second dose at 10 weeks) and VE falls to about 1.5%.
5. **Malawi cannot be tested this way.** Its unvaccinated incidence stays about 3.1–3.5 per 100 person-months across the whole × 0.25–2 grid, so there is no burden range and the gain-on-halving is undefined; VE is nearly flat, 32–37% for the fitted variant (the fitted `base_beta` of 2–3 puts it where incidence barely responds to transmission, as exp137 found).
6. **Why VE rises as burden falls (interpretation).** At high exposure unvaccinated children also accumulate natural protection quickly, and some infections occur before the doses act, so the difference between vaccinated and unvaccinated children is small; at low exposure that advantage persists. This follows from observations 3 and 4 but I did not isolate the two effects separately.

## Acceptance

Usable as evidence that, for the age_binned Bangladesh and India fits, VE as a function of unvaccinated burden is similar whichever of maternal duration or symptom probabilities is swapped in, so the lower VE under slower decline in exp149 is a burden effect. Susceptibility matters for where on the curve a fit sits and for the slope at high burden. Not usable for Malawi (no response over the grid) or for refitted parameter sets: nothing was refitted, so the variants differ in the burden they imply at FOI × 1, and only matched-burden comparisons (the x axis) are like for like. Conditional on the exp106 population model (steady state, constant FOI), course take 0.6, coverage 0.85, `m = 0.43`, and the age_binned structure for Bangladesh and India.

## Next

- Repeat on the literature-prior infnum fits of exp146–148 once they finish.
- Separate the exposure-timing and natural-protection effects directly (for example by fixing the age of first infection while varying σ).
- Extend the FOI grid below × 0.25 for Malawi, or refit with a lower `base_beta` bound, to get a burden range there.

## Artifacts

- `run.py` (2,205 runs), `analyze.py`; `outputs/raw_results.jsonl`, `outputs/mechanism_summary.csv`, `outputs/analysis.txt`, `outputs/ve_at_matched_burden.txt`, `outputs/run_exp150.log`.
- `figures/ve_vs_burden_primary.png`, `figures/ve_vs_burden_booster.png` (each point is a base_beta multiplier; burden falls to the left), `figures/ve_gain_from_halving_burden.png`.
