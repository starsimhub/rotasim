# Exp 164 — Direct VE over age by transmission intensity, course take 1

**Date:** run 2026-11-24 (local, 70 cohort ODE solves per setting, about 35 s each).

**Question.** Does the confounding of VE estimates seen in exp163 (window VE per birth falling at older ages, per-susceptible VE above per-birth VE early, measures converging after about 3 years) depend on transmission intensity, and what is the direct-VE ceiling at take 1? Follow-up: is the Malawi ceiling set by natural immunity or by the maternal-take assumption?

**Method.** `README.md` (written before the sweep). exp163's two-arm cohort ODE (`cf_ve.py`, exp101 maternal-aware), immunity parameters fixed at each fit's values, `base_beta` swept 0.2x to 20x plus the fitted value, equal FOI in both arms; per-dose take 1. Two settings for maternally protected infants: `m043` (take 0.43 x 1, the model's rule) and `m1` (take 1, same as other infants). Fits (one seed each): India exp102 cohort age_binned (doses 42/70/98 d); Bangladesh exp102 cohort age_binned and infnum (70/119 d); Malawi exp127 age_binned and infnum (42/70 d). Transmission intensity is shown as approximate R0 (next-generation-matrix R0 of the base ODE in a fully naive population, `ode_model.r0_ngm`, so not an external estimate) and median age at first infection of the unvaccinated cohort (from the simulated ever-infected curve, includes the maternally protected period). Figures: `figures/ve_by_foi_m1.png`, `figures/ve_by_foi_m043.png` (linear month axis; smooth curves from sliding 3-month windows computed every month, plotted at window midpoint; cumulative VE every month; FOI <= 0.1 per day only). The window-VE table values above are from the earlier 6- to 60-month windows; the smooth curves use finer windows, so read table and curves as the same quantity at different resolution. Numbers: `outputs/sweep_{m043,m1}.jsonl`.

## Results at the fitted transmission (detected symptomatic, take 1, m1)

| Fit | R0 (approx.) | Median age first infection | Window VE per birth: 0–6 / 6–12 / 12–18 / 24–36 / 36–60 / 60–120 m | Cumulative VE 24 m / 60 m |
|---|---|---|---|---|
| India age_binned | 9 | 17 mo | 0.70 / 0.95 / 0.95 / 0.94 / 0.91 / 0.81 | 0.92 / 0.92 |
| Bangladesh age_binned | 30 | 5.8 mo | 0.34 / 0.87 / 0.85 / 0.74 / 0.60 / 0.53 | 0.78 / 0.75 |
| Bangladesh infnum | 22 | 7.0 mo | 0.38 / 0.94 / 0.94 / 0.93 / 0.87 / 0.69 | 0.78 / 0.81 |
| Malawi age_binned | 65 | 4.7 mo | 0.95 / 0.99 / 0.99 / 0.90 / 0.38 / 0.04 | 0.97 / 0.97 |
| Malawi infnum | 118 | 3.1 mo | 0.68 / 0.91 / 0.86 / 0.73 / 0.47 / 0.02 | 0.81 / 0.80 |

With m043 the fitted-point numbers are identical for India and Bangladesh and fall for Malawi: age_binned window VE 0.51 / 0.50 / 0.59 / 0.58 / 0.25 / 0.02 and cumulative 0.52 / 0.52; infnum 0.07 / 0.63 / 0.62 / 0.47 / 0.30 / 0.01, cumulative 0.41 / 0.41.

## Observations

1. **Confounding depends strongly on transmission intensity.** India (m1): VE per birth stays 0.91–0.95 at every age when the median age at first infection is above about 30 months (R0 about 6 or lower); at median 4 months (R0 18) it falls to 0.46 at 24–36 and 0.25 at 60–120 months; at median 1.5 months (R0 27) it is 0.10 by 24–36 months. The age at which VE collapses moves earlier as transmission rises (Bangladesh age_binned: drop at 36–60 months at the fitted R0 30, at 24–36 months for R0 about 90 and above).
2. **Cumulative VE is more robust than window VE.** At the fitted transmission India's cumulative VE is 0.92 at 60 months; it falls to 0.79 at median age 4 months (R0 18) and 0.36 at median 1.5 months (R0 27). In Bangladesh age_binned it stays 0.64–0.80 for R0 from 6 to 280.
3. **The Malawi ceiling is the maternal-take assumption, not natural immunity.** Setting the take of maternally protected infants to 1 raises Malawi age_binned cumulative VE from 0.52 to 0.97 and infnum from 0.41 to 0.81, at the same fitted transmission. India and Bangladesh (maternal mean duration 27–35 d) do not change. The m043 ceiling is therefore a statement about the assumed m = 0.43 and the fitted 76–87 d maternal duration; if maternal antibody does not impair take, Malawi's ceiling is close to India's.
4. **Even with take 1 and no maternal effect, VE per birth falls to near zero after 36–60 months at Malawi's fitted R0** (65–118; window VE 0.04 / 0.02 at 60–120 months) and to 0.53–0.69 in Bangladesh at 60–120 months, because nearly all unvaccinated children are infected by 12 months and few cases remain to prevent (cumulative VE is flat).
5. **Per-susceptible VE (b2) exceeds per-birth VE at early ages and the gap widens with transmission** (figure column 2), as in exp163.
6. **infnum fits give lower early VE** (Bangladesh infnum 0.38 and Malawi infnum 0.68 at 0–6 months vs 0.34 and 0.95 for age_binned; Malawi infnum m043 0.07) from the non-monotone P(symptomatic) by order (known exp98 artifact).

## Overlay with anchors, pinned and fitted take (2026-11-24)
Dashed black = the fit at its own transmission with the pinned course take 0.6 (maternal rule 0.43; `pinned_take.py`). Red dash-dot = the fitted course take where take was a fitted parameter (`fitted_take.py`): India exp102 cohort_tn (T 0.70 for the sweep's seed; same parameters as the colored curves) and the exp102 Bangladesh free-take fits (T 0.90 age_binned, 0.99 infnum; these are separate fits with their own parameters, best seed per structure, so their transmission differs slightly from the colored curves). Malawi's take was pinned in its fits, so it has no fitted-take curve. Markers = site VE anchors with 95% CI: PROVIDE 0.507 (4.1–12 m) and 0.244 (12–24 m); own Tamil Nadu 0.355 (6–23 m); Madhi 0.494 (window assumed <12 m); Malawi ITS 0.37 (hollow, population-level). Nair's India VE is not shown (age window not verified). VE over each anchor window below is the exact window ratio:

| Site / fit | Pinned take 0.6 | Fitted take | Anchor (95% CI) |
|---|---|---|---|
| India cohort age_binned, 6–23 m | 0.28 (per-dose 0.27) | 0.36 (T 0.70, per-dose 0.34) | TN 0.355 (0.28–0.43) |
| Bangladesh age_binned, 4.1–12 / 12–24 m | 0.29 / 0.36 | 0.43 / 0.44 (T 0.90) | 0.507 (0.33–0.64) / 0.244 (−0.13 to 0.49) |
| Bangladesh infnum, 4.1–12 / 12–24 m | 0.27 / 0.41 | 0.46 / 0.44 (T 0.99) | same |
| Malawi age_binned / infnum, 4–12 m | 0.33 / 0.34 | none (pinned) | Madhi 0.494 (0.19–0.68); ITS 0.37 (0.25–0.47) |

- The India fitted-take curve reproduces the TN anchor (0.356 vs 0.355) and the Bangladesh free-take curves reproduce their own stored fit VEs (0.434 / 0.459 at year 1) and sit inside the PROVIDE year-1 CI at the edge; the pinned take 0.6 curves for India and Bangladesh year 1 fall below their anchors' CIs (India 0.28 at the CI edge).
- The Bangladesh infnum free-take fit sits at its take bound (0.99), so its year-1 VE is still below the PROVIDE point (0.46 vs 0.507).
- Observed timing: MAL-ED Bangladesh KM median age at first detected infection 12.1 months vs modelled 5.8 and 7.0 (detection is partial, so a bound only); MAL-ED India median not reached (65 events in 243 children).

## Dose schedules checked against the trials
- **Bangladesh (PROVIDE) 70/119 d: correct.** Rotarix at 10 and 17 weeks (10 weeks = 70 d, 17 weeks = 119 d) per the trial reports ([CID 2016](https://academic.oup.com/cid/article-pdf/63/5/634/6713630/ciw346.pdf)).
- **India (Rotavac) 42/70/98 d: as expected, not re-verified here.** Rotavac is given at 6, 10 and 14 weeks in the Indian trial and programme (from general knowledge; the Tamil Nadu estimate is AK's own analysis).
- **Malawi 42/70 d is the programme (6 and 10 week) schedule used for the ITS anchor, but NOT the Madhi 2010 trial schedule.** Madhi gave vaccine or placebo at 6, 10 and 14 weeks (two-dose arm: two vaccine doses plus one placebo; three-dose arm: three vaccine doses; [NEJM 2010](https://repository.up.ac.za/items/46b16748-a204-4ac4-9187-e7e2b27e1801)). The 49.4% Malawi anchor is the pooled-arm estimate, so a 42/70 d two-dose model is a poor match for it. With the Madhi three-dose schedule (42/70/98 d) at pinned take 0.6, VE over 4–12 months rises to 0.56 (age_binned) and 0.57 (infnum), against 0.33 and 0.34 under 42/70 d, closer to the Madhi point (0.494). The 2-dose arm's exact weeks (probably 10 and 14) were not verified. The comparison is drawn as the orange dotted curve in the Malawi rows of the figures. Cumulative VE to 12 / 24 months: age_binned 0.54 / 0.56 (vs 0.33 / 0.35 at 42/70 d), infnum 0.40 / 0.43 (vs 0.20 / 0.24). Caveat: the per-dose take (0.67 and 0.62) is the one calibrated so a two-dose course at 42/70 d has take 0.6, and the third dose adds independently on top, so the Madhi-schedule curve is a three-dose course with the same per-dose take, not a course of take 0.6; the Malawi fits themselves were not refitted to this schedule or to the Madhi anchor.

## Booster on an imperfect primary series, by transmission intensity (2026-11-24 addendum 2; the headline booster result)
Per AK: the primary series stays at its own take and only the booster takes at 1, so the booster is judged on top of an imperfect vaccine. Primary take = each site's own value: India cohort fit T 0.70 (exp102 3-dose conversion, per-dose 0.34), Bangladesh and Malawi pinned 0.6 (per-dose 0.37, and 0.67 / 0.62 for Malawi age_binned / infnum); booster per-dose take 1 at 9 months (6 months also run); maternal rule 0.43 x take (m043; m = 1 also run). Immunity at fitted values, `base_beta` swept, equal FOI in both arms (`sweep_booster_imperfect.py`, `plot_booster.py <b9|b6> <m043|m1> boosterP`; `figures/boosterP_b9_m043.png`, `boosterP_b6_m043.png`, `boosterP_b9_m1.png`; `outputs/boosterP_*.jsonl`; `cf_ve.solve_arms(extra_doses=[(day, take)])`).

Cumulative VE (detected symptomatic) at the fitted transmission, primary only / primary + 9-month take-1 booster:

| Fit (primary take) | 24 m | 60 m | 120 m | net cases averted per 100 births at 120 m |
|---|---|---|---|---|
| India age_binned (T 0.70) | 0.34 / 0.57 | 0.38 / 0.65 | 0.37 / 0.64 | 16 / 28 |
| Bangladesh age_binned (0.6) | 0.29 / 0.55 | 0.29 / 0.59 | 0.27 / 0.59 | 32 / 70 |
| Bangladesh infnum (0.6) | 0.28 / 0.51 | 0.32 / 0.59 | 0.32 / 0.59 | 34 / 63 |
| Malawi age_binned (0.6) | 0.35 / 0.54 | 0.35 / 0.55 | 0.34 / 0.55 | 32 / 51 |
| Malawi infnum (0.6) | 0.24 / 0.41 | 0.24 / 0.42 | 0.24 / 0.42 | 19 / 34 |

A 6-month booster adds more: cumulative VE at 24 / 60 / 120 m is 0.67 / 0.70 / 0.69 (India), 0.64 / 0.64 / 0.62 (Bangladesh age_binned), 0.58 / 0.64 / 0.64 (Bangladesh infnum), 0.66 / 0.66 / 0.66 (Malawi age_binned), 0.53 / 0.54 / 0.53 (Malawi infnum). With maternal take 1 the 9-month results are nearly unchanged (Malawi infnum 0.22 / 0.39 at 24 m).

1. **A take-1 booster raises cumulative VE by about 0.2–0.3 on top of an imperfect primary series** (India +0.23 to +0.27, Bangladesh age_binned +0.26 to +0.32, Bangladesh infnum +0.23 to +0.27, Malawi age_binned +0.19 to +0.21, Malawi infnum +0.17 to +0.18 at 24–120 months), roughly doubling cases averted per 100 births. The gain is larger than in addendum 1 because the primary series leaves children at order 1 to 2, so the booster still moves them up.
2. **The timing of the gain depends on transmission.** In window VE per birth the booster adds about +0.38 (India), +0.43 (Bangladesh) and up to +0.57 (Malawi age_binned) right after the booster at the fitted transmission and holds +0.31 to +0.43 at 60 months in the age_binned fits; in Malawi infnum it peaks at +0.53 at 21 months and has fallen to +0.10 by 60 months. At very high transmission (R0 above about 100) the increase is as large but disappears within 1 to 3 years as both arms are infected; at low transmission it persists for years but with lower absolute benefit.
3. **A 6-month booster beats a 9-month one in cumulative VE** by about 0.07 to 0.12 at the fitted transmission, because more of the early infections are prevented.
4. **Structure still matters** (Bangladesh age_binned vs infnum, 120-month cases averted 70 vs 63 per 100 births with the booster) but less than in addendum 1.

Caveats: the booster is take 1, so these are upper bounds on the booster's gain over the stated primary take, not expected program effects; Bangladesh's pinned 0.6 reproduces PROVIDE year 1 poorly (0.29 vs 0.507) and the exp102 free-take fits (take 0.90 / 0.99) have a better primary series, which would shrink the booster's gain; direct effects only, FOI fixed, one seed per fit; the booster's maternal take is irrelevant by 6 to 9 months.

## Booster, upper bound: every dose take 1 (addendum 1; superseded as the headline by the section above)
Same framework (immunity at fitted values, `base_beta` swept, equal FOI in both arms), every dose take 1, plus one booster at 9 months (also 6 months for m1) after the primary schedule (`sweep_booster.py`, `plot_booster.py`; `figures/booster_b9_m1.png`, `booster_b9_m043.png`, `booster_b6_m1.png`; numbers `outputs/booster_*.jsonl`). A dose that takes advances the infection-order counter by one (capped at order 3+), so with take 1 the booster moves a child who took two primary doses from order 2 to order 3.

Cumulative VE (detected symptomatic) at the fitted transmission, primary only / primary + 9-month booster:

| Fit | 24 m | 60 m | 120 m |
|---|---|---|---|
| India age_binned (3 primary doses) | 0.92 / 0.92 | 0.92 / 0.92 | 0.90 / 0.90 |
| Bangladesh age_binned | 0.78 / 0.87 | 0.75 / 0.90 | 0.72 / 0.91 |
| Bangladesh infnum | 0.78 / 0.81 | 0.81 / 0.85 | 0.81 / 0.85 |
| Malawi age_binned (m = 1) | 0.97 / 0.98 | 0.97 / 0.97 | 0.95 / 0.97 |
| Malawi age_binned (m = 0.43) | 0.52 / 0.66 | 0.52 / 0.67 | 0.51 / 0.67 |
| Malawi infnum (m = 1) | 0.81 / 0.85 | 0.80 / 0.85 | 0.80 / 0.84 |
| Malawi infnum (m = 0.43) | 0.41 / 0.52 | 0.41 / 0.53 | 0.40 / 0.52 |

A 6-month booster gives slightly more (Bangladesh age_binned 0.90 / 0.92 / 0.93 at 24 / 60 / 120 m; Malawi infnum 0.87 / 0.87 / 0.86).

1. **The booster's ceiling gain depends on transmission and arrives later at lower FOI.** In window VE per birth the booster adds nothing until the unvaccinated-arm cases appear at older ages: at the fitted transmission it adds about +0.43 (Bangladesh age_binned) and +0.65 (Malawi age_binned) from about 48 to 60 months on, while at higher transmission the gain appears earlier (Malawi at R0 about 130–280: +0.55 to +0.65 from 18–30 months) and, for infnum, peaks (+0.2 at about 25 months at the fitted FOI) and then falls as both arms converge. At low transmission the gain is small within the horizon.
2. **Cumulative gains are modest where VE is already near its ceiling.** Malawi age_binned with m = 1 gains 0.01–0.02; with m = 0.43 it gains 0.14–0.16, so Malawi's apparent booster value is largely the maternal-take assumption restated: the booster is recovering doses lost to maternal antibody. Bangladesh age_binned gains 0.09 at 24 months and 0.19 by 120 months; Bangladesh infnum only 0.03–0.04.
3. **India shows exactly zero booster gain here, as an artifact of order saturation (not present when the primary series is imperfect, see the section above).** With take 1 the three primary doses already put every child at order 3+, and a fourth dose cannot advance the counter further, so the booster ceiling there is 0 by construction. It would be nonzero only if primary take were below 1 (the fitted take 0.7 leaves children at orders 1–2), which this sweep does not do; a ceiling for India needs the booster compared against the primary at its fitted take.
4. **Structure matters as much as transmission.** age_binned and infnum fits at the same site give different booster gains (Bangladesh +0.19 vs +0.04 at 120 months); infnum's non-monotone P(symptomatic) by order means moving a child to order 3 may not reduce symptoms.

Caveats: take 1 for primary and booster, so these are ceilings and not expected program effects; direct effects only (FOI fixed); the maternal rule affects the primary schedule, not the booster (maternal protection has waned by 6–9 months); a booster at take below 1 and the expected-take comparison are not run; one seed per fit.

## Acceptance
Usable as a stress test of how the fits' natural-history structure converts transmission into VE by age. Limits: one seed per fit; immunity parameters were fitted at one FOI, so points far from the fitted beta test the structure and do not predict a real site; the model's R0 values (9 India, 30 and 22 Bangladesh, 65 and 118 Malawi) are high and reflect fitted `base_beta` (several at their caps), so treat R0 as an internal scale, not a literature comparison; FOI above 0.1 per day (up to 15 per day at 20x) is excluded from the figures; direct effects only, FOI fixed (no herd effects, no decline under a program); the median age of first infection is the simulated unvaccinated cohort's, which includes the maternally protected period; for Bangladesh the dose schedule follows the exp163 primary scenario (70/119 d), so the 0–6 month window is only partly exposed.

## Next
- Overlay the anchor VEs and each site's observed age distribution to show where real programs sit in the sweep.
- Severe-disease outcome once a severity layer is settled (exp162 follow-up).
- Replicate across seeds for the cohort fits (spread in exp163 was up to about 0.1 in Bangladesh age_binned).

## Artifacts
`README.md`, `sweep.py` (env `MTAKE`, `TAG`, `WORKERS`), `plot.py <m043|m1>`; `outputs/sweep_m043.jsonl`, `outputs/sweep_m1.jsonl`; `figures/ve_by_foi_m1.png`, `figures/ve_by_foi_m043.png`.
