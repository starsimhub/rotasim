# Exp 135 — India: VE and booster increment against median age of first infection (natural history fixed)

**Date:** run 2026-11-10 (locally, 61 min), written 2026-11-10.

**Question.** [Exp130](../130_india_impact_cohort_vs_hasso/SUMMARY.md) and [exp133](../133_india_impact_hasso_tn_anchor/SUMMARY.md) found the cohort ridges give a larger booster increment than the Hasso fits (blind 9-month, take 0.6: +33.7 against +27.5 for agebinned) with the same take pins and fitted natural immunity. The fitted models differ greatly in when infection happens (median age of first infection about 20 months in the cohort fits, 7 months in the Hasso agebinned fits at FOI ×1). Does matching the median age of first infection remove the gap? This also replaces the FOI multiplier of [exp134](../134_india_foi_sweep_fixed_natural_history/SUMMARY.md) with an interpretable x axis, and uses higher coverage and take.

**Method.** Exp134's design with: primary coverage 0.85 and 0.92 (WUENIC 2024 India rotavirus is 92%), course take 0.7 and 0.8, FOI multiplier 0.25–4 (11 values), blind and series boosters at 6 and 9 months (booster take 0.85, MCV1 0.97), on Hasso agebinned and infnum (exp124, seeds 111/112) and the six exp102 cohort TN age_binned fits. For each run the unvaccinated model is evaluated at the same FOI and its median age of first infection is computed from the stationary first-infection event rates by age bin, uniform within bins (`ages()` in `run.py`); the median age of all infections and of symptomatic cases is also stored. 2,860 runs. Per-seed curves are interpolated (log age) at fixed median ages in `analyze.py` → `outputs/matched_age.txt`.

**Result.** At the same median age of first infection the cohort and Hasso agebinned fits give almost the same booster increment, so most of the gap is the difference in age of infection, not in immunity. Coverage 0.92, take 0.7, blind 9-month increment (<2 y symptomatic) at 8 / 12 / 20 months median age: Hasso agebinned 26.6 / 28.1 / 28.7, cohort 27.1 / 29.0 / 30.7 (at each fit's own FOI ×1, with median ages of 7 and about 20 months, the increments are +25.3 and +30.6, a 5-point gap). The no-booster VE level does not match: Hasso agebinned is 3–8 points higher at equal median age.

![Coverage 0.92: no-booster VE, blind 9-month booster VE and increment against median age of first infection, take 0.7 and 0.8](figures/median_age_sweep_cov92.png)

## Observations

1. **Age of infection at the fitted FOI (×1):** cohort TN age_binned 19.0–21.6 months (six seeds); Hasso agebinned 7.3 (both seeds); Hasso infnum 2.4 and 3.6. The cohort fits imply most infants are uninfected at 6–9 months; the Hasso fits imply over half are infected by 7 months. MAL-ED India's first detected infection (Kaplan–Meier, 243 children, 65 events) reached 28% by 24 months and never reached the median, a detected-infection measure that is not the model's all-infection median.
2. **Increment at matched median age** (cov 0.92, take 0.7, 9-month blind; mean over seeds): 6 months: Hasso agebinned 23.4, cohort 25.2; 8 months: 26.6 vs 27.1; 12 months: 28.1 vs 29.0; 16 months: 28.5 vs 29.9; 20 months: 28.7 vs 30.7. Gap 0.5–2 points above 6 months, against 5 points at each fit's own FOI (+25.3 and +30.6 at ×1). At take 0.8 the cohort increment is 1.5–4 points higher (e.g. 25.5 vs 22.9 at 12 months) and at coverage 0.85 the pattern is the same.
3. **6-month booster:** a gap remains (cohort about 3 points above Hasso agebinned at 8–20 months: 32.0 vs 28.5, 33.0 vs 29.2), so age of infection explains the 9-month gap better than the 6-month one.
4. **No-booster VE level is not explained by age of infection.** At 8 months median age (cov 0.92, take 0.7): Hasso agebinned 48.6, cohort 42.7 [40.5, 45.0]; at 20 months: 56.0 vs 47.6. Boosted VE differs by the same amount, so the difference is in level, not in what the booster adds.
5. **Everything rises steeply below about 6 months median age and flattens above about 12.** Hasso agebinned increment: 14.6 (4 months), 23.4 (6), 28.1 (12), 28.7 (20). VE and increment are therefore insensitive to the age of infection if it is above about a year and very sensitive below 6 months.
6. **Infnum behaves differently.** Its median age of first infection never exceeds 9 months even at FOI ×0.25 (seed 112), its no-booster VE is flat (28–31%) over 4–8 months, and its 9-month increment rises to 35 at 8 months (+27.5 at 3.6 months). Matching on age is only possible over 2–9 months for infnum, and over that range it gives a larger increment than agebinned (35.4 against 26.6 at 8 months).
7. **Invalid and excluded runs.** The same ODE failures as exp134 (infnum seed 111 below FOI ×0.85: 4 reference runs and 3 vaccinated runs dropped, the rest of that seed's low-FOI curve omitted from the figure). For the cohort fits at the lowest FOI the median first infection falls in the open 36 months+ bin and is undefined; those points are not plotted or interpolated.

## Acceptance

Usable as evidence that the cohort-versus-Hasso difference in booster increment (age-term structures) is mostly due to when infection occurs in the fitted models. Conditional on:
- the median age being the all-infection first-infection median in the unvaccinated model (interpolated within coarse bins, so about 1–2 months uncertain below 12 months);
- FOI as a one-parameter family on each fit (it does not refit to the data at other FOI values);
- only two Hasso agebinned seeds, one usable Hasso infnum seed at low FOI, and the exp124 unanchored fits (the exp132 TN-anchored fits were not included because their fitted takes of 0.35 are far below the 0.7–0.8 used here);
- coverage 0.85/0.92 and take 0.7/0.8 chosen by the user's request (not fitted).
It does not say which median age is right for India; the case-age data for both datasets agree (Hasso and MAL-ED median case ages 9.9 and 10.4 months, 44 MAL-ED cases), so this needs infection-timing data such as MAL-ED first detected infection or seroprevalence.

## Next

- Add an infection-timing target (age-at-first-detected-infection, or seroprevalence) to the Hasso fits, as in the cohort fits, and see whether the fitted FOI moves to the cohort value.
- Explain the VE level difference at equal median age (maternal duration 27 against 75 days, age-symptom curves; observation 4).
- Same sweep for Malawi and Bangladesh.

## Artifacts

- `run.py` (exp134 machinery with coverage 0.85/0.92, takes 0.7/0.8, FOI ×0.25–4, and `ages()`), `analyze.py`.
- `outputs/raw_results.jsonl` (2,860 runs; reference rows hold the median ages), `outputs/median_age_sweep_ve.csv`, `outputs/analysis.txt` (per-seed curves by median age), `outputs/matched_age.txt` (interpolated comparison), `outputs/run_exp135.log`.
- `figures/median_age_sweep_cov92.png` and `figures/median_age_sweep_cov85.png` — columns: no-booster VE, blind 9-month booster VE (same y axis), increment (9 months solid, 6 months dashed); rows: take 0.7 and 0.8.
