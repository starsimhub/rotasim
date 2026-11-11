# Exp 138 — Predicted <2 y VE with and without a booster at each fit's own FOI, by site (common and fitted take)

**Date:** run and written 2026-11-11 (108 new runs locally, 79 s; the common-take figure reuses exp135 and exp137 outputs).

**Question.** [Exp135–137](../137_cross_site_foi_gradient/SUMMARY.md) varied FOI and fixed take at 0.7, so the plots mostly showed natural history. What do the fits themselves predict at their own fitted FOI (×1), with and without a booster, how much do they vary within a site, and how does that change when each fit is run at its own fitted course take instead of a common one?

**Method.** Primary coverage 0.85, blind 9-month booster (booster take 0.85, MCV1 India 0.97 / Bangladesh 0.96 / Malawi 0.89), outcome <2 y symptomatic VE, FOI ×1, unvaccinated reference at the same layout. Fits are grouped by site and family (cohort or surveillance fits; Hasso-curve fits). Sites are ordered on the x axis by the median age of first infection of the cohort / surveillance fits (common-take figure: Malawi 5.5, Bangladesh 7.4, India 19.7 months; Hasso-curve fits 4.9, 5.8, 5.3. Fitted-take figure: cohort fits 5.5, 7.0, 19.7; Hasso-curve fits 4.9, none, 7.0, because it holds different fits), which is printed under each site, and the fitted take of each group is printed on the fitted-take figure. Common take 0.7: exp137's fits (India from exp135). Fitted take (`run.py`): India cohort TN age_binned (exp102, take 0.67–0.73), India Hasso + TN anchor, four structures (exp132, 0.34–0.39), Bangladesh cohort free-take refits (exp102, age_binned 0.74–0.93, infnum 0.95–0.99), Malawi infnum+age (exp116, order-2 multiplier 0.75 and 1.0) and ITS-anchored Hasso agebinned and infnum (exp127), whose take is **pinned at 0.6, not fitted**. Bangladesh has no Hasso-curve fits in the fitted-take figure because their take was never fitted; the Bangladesh sweep ridges (take-pinned) are replaced by the free-take refits.

**Result.** At a common take of 0.7 the booster increment orders by fitted infection age rather than by VE level: India cohort fits +31 (lowest FOI, median first infection about 20 months), Bangladesh cohort +27.5 (7–8 months), Malawi +16 to +21 (5.5 months); the no-booster VE is 45%, 32% and 41% in the same order. Running each fit at its own fitted take mostly changes the VE level and the within-site spread, not the ordering of increments.

![<2y symptomatic VE no booster, blind 9-month booster and increment by site at the common take 0.7](figures/site_ve_common_take.png)

![The same at each fit's own fitted course take](figures/site_ve_fitted_take.png)

## Observations

1. **Common take 0.7, medians (range) of no-booster VE / blind-booster VE / increment.** Bangladesh cohort (n = 12) 32.5 (26.4–33.5) / 59.9 (43.0–61.7) / +27.5 (16.6–28.5); Bangladesh Hasso (infnum seed 111 only) 24.3 / 51.1 / +26.9. India cohort (n = 6) 45.5 (43.4–48.4) / 76.4 (74.2–79.8) / +31.0 (30.8–31.8); India Hasso (n = 4) 38.6 (28.8–44.5) / 63.4 (56.1–70.2) / +25.7 (23.2–28.0). Malawi detailed infnum+age (n = 6) 41.1 (39.9–42.4) / 57.0 (55.7–58.3) / +15.8 (15.7–16.0); Malawi Hasso+ITS (n = 4) 37.3 (26.6–47.2) / 57.0 (45.1–68.5) / +19.9 (18.0–21.4).
2. **Fitted take, medians.** Bangladesh cohort (n = 12, take 0.74–0.99) 41.1 (30.6–48.9) / 65.3 (38.5–74.6) / +25.5 (7.9–27.8); India cohort (0.67–0.73) 46.1 (45.3–47.4) / 77.4 (75.8–77.9) / +30.4 (30.0–32.6); India Hasso+TN (n = 8, 0.34–0.39) 18.4 (11.6–19.2) / 47.0 (42.1–50.2) / +30.4 (27.4–31.5); Malawi detailed (take 0.6) 33.9 (32.7–35.0) / 51.0 (49.8–52.2) / +17.1 (17.0–17.3); Malawi Hasso+ITS (0.6) 30.1 (21.4–38.3) / 51.0 (40.8–61.1) / +21.1 (18.9–22.8).
3. **Take moves the no-booster level and the blind-booster level together and the increment little.** Moving from take 0.7 to the fitted take changes the India Hasso medians from 38.6 to 18.4 (no booster) and 63.4 to 47.0 (booster) but the increment only from +25.7 to +30.4; for India cohort and Malawi detailed the increment moves by 1–2 points.
4. **Within-site spread is set by the symptom structure and the family, not the seed.** Within the age-binned families the fits agree to within about 2–3 points (India cohort 45.3–47.4 no-booster at fitted take, Malawi detailed 32.7–35.0, India Hasso agebinned seeds nearly identical); the infnum fits are the spread (Bangladesh cohort infnum seeds 2 and 5 at +16.6 and +19.7 at common take, +7.9 at fitted take; Malawi and India Hasso infnum 10–20 points below agebinned on VE).
5. **Three contexts appear (user's reading, checked against the fits).** Malawi: highest FOI (fitted `base_beta` 1.6–2.9, median first infection 5.5 months) with take 0.6 (pinned) and the smallest increment (+17 to +21). India cohort: lowest FOI (median first infection 19–21 months), moderate take (0.67–0.73) and the largest increment (+30 to +32). Bangladesh cohort: moderate FOI (7–8 months) and the highest fitted take (0.74–0.99), increment about +25 with the widest spread.

## Acceptance

Usable as a description of what each set of fits predicts, and for choosing archetypes. Not usable as a statement that these are the sites' true values: India's FOI is the cohort one (the Hasso India fits sit at 7 months and have the lowest take, 0.34–0.39, so India is a different archetype under them), Malawi's take is an assumption, Bangladesh's cohort take is at or near the 0.99 bound for infnum, the fitted-take comparison mixes anchors (TN, PROVIDE, Madhi/ITS), and the Bangladesh Hasso side is a single fit. Conditional on coverage 0.85, FOI ×1 (no refit), the exp103/106 population model and `m = 0.43`.

## Next

- Choose the archetype fits (one per site and data source) and put them on one set of settings for booster scenarios, including coverage and the MMR proxy for booster uptake.
- The Hasso Bangladesh refit with take fixed at 0.7 (exp136 Next) so it can sit in this figure.
- Add an infection-timing or infection-incidence reference (the biweekly Vellore cohort: 1.2 infections per child-year in year 1) to decide between the India cohort and Hasso archetypes.

## Artifacts

- `run.py` — fitted-take runs; `analyze.py` — both figures and tables.
- `outputs/raw_results.jsonl` (108 runs), `outputs/fitted_take_ve.csv`, `outputs/common_take_ve.csv`, `outputs/analysis.txt`.
- `figures/site_ve_common_take.png`, `figures/site_ve_fitted_take.png` — panels: no booster, blind 9-month booster, increment; boxes where a family has at least 3 fits, markers by structure.
