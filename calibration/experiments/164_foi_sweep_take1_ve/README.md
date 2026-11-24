# Exp 164 — Direct VE over age by force of infection, at course take 1

**Date:** 2026-11-24 (written before the sweep ran).

**Question (AK, from the exp163 results).** Does the apparent confounding of VE estimates (window VE per birth falling at older ages; per-susceptible VE exceeding per-birth VE in early life; the three measures converging after about 3 years) depend on the force of infection (FOI)? And what is the ceiling on direct VE when the vaccine takes in everyone (take 1), so VE and impact bounds are not conflated with the fitted take?

**Design.** Immunity parameters held at each fit's values (sigma, maternal protection, symptom structure); only `base_beta` is swept, on a log grid covering roughly 0.2x to 20x the fitted value, so equilibrium FOI (from the age-structured ODE, as exp163 `foi_eq`) spans low-transmission to Bangladesh/Hasso-like levels. Both arms use the same FOI (no herd effects), as in exp163 (`cf_ve.solve_arms`, exp101 maternal-aware cohort ODE). **Per-dose take 1** for non-maternally-protected infants (`take_override=1.0`); maternally protected infants take m x 1 with m = 0.43 as in the model, so take-1 here is the model's ceiling, not 100% for every infant. Sites and fits: India (exp102 cohort age_binned fits, doses 42/70/98 d) and Malawi (exp127 Hasso+ITS age_binned and infnum fits, doses 42/70 d). Outputs per (fit, FOI): window VE per birth, VE per susceptible person-time (b1) and per child susceptible at window start (b2) for 0-6, 6-12, 12-18, 18-24, 24-36, 36-60, 60-120 months; cumulative VE to 6/12/24/36/60/120 months; unvaccinated ever-infected fraction by age; detected-symptomatic outcome.

**Acceptance.** VE = 0 check not needed (take is 1); instead check that at the fitted beta and take set to the fitted course take the exp163 numbers are reproduced, and that VE at very low FOI approaches the first-infection ceiling (VE per birth in the window close to the per-dose efficacy). Caveats stated in advance: direct effects only; FOI fixed at its equilibrium value for the unvaccinated population so the sweep says nothing about FOI declining under a program; the immunity parameters were fitted at one FOI, so extrapolating the sweep far from the fitted beta is a stress test of the structure, not a prediction for a real site; low-beta points near extinction have no case-age pattern and are dropped.

## Addendum (2026-11-24): maternal take 1, Bangladesh, axes
Added at AK's request after the first sweep: (a) the sweep is repeated with maternally protected infants taking the vaccine at 1 (`m1`) alongside the model's 0.43 x 1 (`m043`), to separate the maternal-take assumption from natural immunity; (b) Bangladesh (exp102 cohort age_binned and infnum, doses 70/119 d as the exp163 primary scenario) is added; (c) the figures use a linear month axis and show transmission intensity as approximate R0 and median age at first infection instead of FOI per day.

(2026-11-24) Figures redrawn as smooth curves: VE per birth and per susceptible (b2) in sliding 3-month windows every month, cumulative VE every month; `sweep.py` stores the fine windows.

(2026-11-24) Overlay added: `pinned_take.py` (fitted transmission at pinned take 0.6) and site VE anchors with 95% CI in `plot.py`.

(2026-11-24) Fitted-take curves added (`fitted_take.py`: India exp102 cohort_tn T 0.70; Bangladesh free-take fits). Found and fixed an India take-conversion bug in `cf_ve` use (exp101 two-dose `solve_p_U` vs exp102's three-dose); the take-1 sweep is unaffected (per-dose take 1) but the pinned/fitted India curves use the corrected conversion. Dose schedules checked against the trials; see SUMMARY.

(2026-11-24) Malawi Madhi-schedule curve (42/70/98 d, pinned per-dose take) added to the Malawi rows (`fitted_take.py` kind `madhi_schedule_pinned`).

(2026-11-24) Booster-ceiling addendum: `sweep_booster.py`, `plot_booster.py` (take-1 booster at 9 and 6 months on top of the take-1 primary series, same FOI sweep); see SUMMARY.

(2026-11-24) Booster addendum 2: primary series at its own take, booster take 1 (`sweep_booster_imperfect.py`, plots with prefix boosterP); the take-1-everywhere booster result is kept as an upper bound.
