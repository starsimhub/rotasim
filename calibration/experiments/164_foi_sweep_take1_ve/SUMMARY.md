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

## Acceptance
Usable as a stress test of how the fits' natural-history structure converts transmission into VE by age. Limits: one seed per fit; immunity parameters were fitted at one FOI, so points far from the fitted beta test the structure and do not predict a real site; the model's R0 values (9 India, 30 and 22 Bangladesh, 65 and 118 Malawi) are high and reflect fitted `base_beta` (several at their caps), so treat R0 as an internal scale, not a literature comparison; FOI above 0.1 per day (up to 15 per day at 20x) is excluded from the figures; direct effects only, FOI fixed (no herd effects, no decline under a program); the median age of first infection is the simulated unvaccinated cohort's, which includes the maternally protected period; for Bangladesh the dose schedule follows the exp163 primary scenario (70/119 d), so the 0–6 month window is only partly exposed.

## Next
- Overlay the anchor VEs and each site's observed age distribution to show where real programs sit in the sweep.
- Severe-disease outcome once a severity layer is settled (exp162 follow-up).
- Replicate across seeds for the cohort fits (spread in exp163 was up to about 0.1 in Bangladesh age_binned).

## Artifacts
`README.md`, `sweep.py` (env `MTAKE`, `TAG`, `WORKERS`), `plot.py <m043|m1>`; `outputs/sweep_m043.jsonl`, `outputs/sweep_m1.jsonl`; `figures/ve_by_foi_m1.png`, `figures/ve_by_foi_m043.png`.
