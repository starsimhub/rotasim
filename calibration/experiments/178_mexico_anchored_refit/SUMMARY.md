# Exp 178 — Mexico anchored refit (partial): adding the Salinas trial VE to the cohort fit moves `infnum` from 32% to about 40% direct VE and `age_binned` barely at all, at a cost of 1-2 log-lik; the forecast was not run

**Date:** fits run 2026-12-14 (zebra, 1,000-2,900 s per fit); SUMMARY written 2026-12-16. **Status: partial.** The booster forecast (`run_forecast.py`) and the `sus_after_1` diagnostic sweep (`profile_sus1.py`) were written but have no outputs because the Mexico work was paused.

**Question.** [Exp177](../177_mexico_city_booster_headroom/SUMMARY.md) found that the exp159 Mexico fits give a direct VE over 4.4-12 months of 7% (`age_binned`) to 32% (`infnum`) at course take 0.6 and m = 1, against the Salinas 2005 efficacy of 70% (46-84) against any rotavirus gastroenteritis. If the fit is asked to match the trial, what natural history does it need, how much cohort likelihood does that cost, and what does the booster forecast become? (Design and predictions in `README.md`.)

**Method.** Exp159's cohort likelihood plus a Gaussian anchor on the cohort-ODE direct VE (take fixed 0.6, m = 1, doses 60 and 120 d): -0.5 ((VE - 0.70) / 0.097)^2. `age_binned` and `infnum`, with and without the literature prior, 2 seeds each (1781, 1782), differential evolution warm-started from the exp159 fits (60 iterations).

**Result.** **The anchor is not reached. The anchored `infnum` fits give a direct VE of 38-41% (anchor log-lik -4.6 to -5.4), the `age_binned` fits 9-14% (anchor log-lik -16.9 to -19.6), against the trial's 70%. The cohort log-lik cost relative to the exp159 fits (prior included) is small, 0.7 to 2.0 log-lik, so the cohort does not resist a higher VE, but the model structure cannot produce one: `sus_after_1` stays at 0.98-1.00 for the no-prior fits (0.81-0.89 with the prior) and the rest of the gain comes from small changes in `sus_r2` and the symptom probabilities.**

![Anchor VE (left, with the trial CI 46-84 shaded and the point estimate 70%) and cohort log-lik cost against the exp159 fits (right), for each of the eight anchored fits](figures/anchored_fits.png)

| Structure, prior | Seeds | Anchor VE (exp159 fit, from exp177) | Anchor VE (anchored) | Cohort cost vs exp159 | `sus_after_1` | `sus_r2` | P(symptomatic) (infnum by order 1/2/3+; age_binned by <6 / 6-11 / 12+ m) |
|---|---|---|---|---|---|---|---|
| `age_binned`, no prior | 1781, 1782 | 7% | 9.3%, 11.2% | 0.7, 1.6 | 0.98, 0.99 | 0.64, 0.56 | 0.52 / 0.30 / 0.14 |
| `age_binned`, prior | 1781, 1782 | not run in exp177 anchor (no-prior fits only) | 13.3%, 13.6% | 0.7, 0.8 | 0.84, 0.81 | 0.61, 0.64 | 0.52 / 0.30 / 0.14 |
| `infnum`, no prior | 1781, 1782 | 32-33% | 39.0%, 40.6% | 1.1, 2.0 | 1.00, 1.00 | 0.67, 0.65 | 0.42-0.44 / 0.12-0.13 / 0.11-0.12 (exp159: 0.40 / 0.16 / 0.16) |
| `infnum`, prior | 1781, 1782 | not run | 38.2%, 38.7% | 1.0, 1.2 | 0.89, 0.87 | 0.63, 0.64 | 0.40-0.41 / 0.15 / 0.12-0.13 (exp159: 0.38 / 0.17 / 0.17) |

Cost is (exp159 `loglik` + `log_prior`) minus (exp178 `loglik` + `log_prior`), anchor term excluded. Table is `outputs/anchored_fit_table.csv`.

## Observations

1. **The cohort does not pay much to move toward the trial, but it does not move far.** Costs are 0.7 to 2.0 log-lik, all inside the README's wrong-if threshold of 3, yet the anchor VE is still 30 to 60 points below the trial value, so the likelihood has plateaued against the model structure, not against the cohort.
2. **`infnum` gets nearer by lowering symptom probability at orders 2 and 3 and raising it at order 1.** Order 1 P(symptomatic) rises from 0.38-0.40 to 0.40-0.44, orders 2 and 3 fall from 0.16-0.17 to 0.12-0.15. That raises the first-infection symptoms that the vaccine prevents by advancing order. The anchor VE gain is about 7 points (32-33% to 38-41%).
3. **`age_binned` cannot use that route.** Its symptom probability depends on age, not infection order, and `sus_after_1` ends at 0.98-0.99 (no prior) or 0.81-0.84 (prior), so the vaccine has almost no protection to offer after the first infection; anchor VE ends at 9-14%.
4. **`sus_after_1` hits the model's ceiling in the no-prior fits.** It is 0.976-1.000 in the four no-prior fits and 0.81-0.89 in the four prior fits, so the anchor and the cohort both leave natural protection after one infection weak. A diagnostic sweep of `sus_after_1` (`profile_sus1.py`) was written but not run.
5. **Maternal duration is unchanged by the anchor** (49-51 d without the prior, 55-60 d with it, against 48 and 56 d in exp159).
6. **Prediction check (README).** Anchor VE 50-65% for the no-prior fits: wrong (9-11% `age_binned`, 39-41% `infnum`). Under 50% for the prior fits: right (13-14%, 38-39%). Cohort cost 5-20 log-lik (no prior) and 10-30 (prior): wrong (0.7-2.0 and 0.7-1.2). `sus_after_1` stays near 1: right for the no-prior fits, not for the prior fits (0.81-0.89). Gain through lower `sus_r2`/`sus_r3` and higher order 1 P(symptomatic) for `infnum`: partly right (`sus_r2` 0.65-0.67 against 0.72 in exp159; order 1 up by 0.02-0.05). Wrong-if conditions: the anchor was not reached, so the first is not triggered; the forecast condition is untestable. Forecast predictions (fast 50-75%, none 20-45%): not tested.

## Acceptance

Usable only as a statement that a Gaussian VE anchor does not fix the Mexico natural history inside this structure: the cohort leaves room (cost 1-2 log-lik) but the model cannot reach the trial VE with the available parameters, which suggests a structural limit (no age-specific susceptibility, or a trial VE that is not comparable with the model's detected symptomatic VE, which the README flags). It does not produce a forecast. Limits: 8 fits (2 seeds per cell, one seed pair is not an independent check); anchor from the abstract only and defined at take 0.6, m = 1; trial is multi-country and measures any rotavirus gastroenteritis in year 1; the `age_binned` exp159 baselines for the anchor VE come from the exp177 anchor run for no-prior fits only.

## Next

- Run `run_forecast.py` on the eight anchored fits (not needed unless Mexico work resumes) and compare with the unanchored exp177 forecast.
- Run `profile_sus1.py` to see whether a higher anchor VE at the cost of cohort likelihood needs `sus_after_1` far below 1.
- If Mexico stays paused, state in the cross-site synthesis that Mexico's primary-series VE conflicts with the trial and that the Mexico forecast (exp177) is a lower bound.

## Artifacts

`README.md` (design, expectation), `run.py` (orchestrator), `run_one_fit.py` (fit), `profile_sus1.py` and `run_forecast.py` (written, no outputs), `analyze.py`, the four fit files in `outputs/` named fits_mexico_<structure>_<prior> (8 fits), `outputs/anchored_fit_table.csv`, `outputs/anchored_fit_summary.txt`, per-fit run logs in `outputs/`, `mexico_city_gap_times.csv` (input); `figures/anchored_fits.png`.
