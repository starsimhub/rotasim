# Exp 163 — Counterfactual VE: window, per-susceptible and cumulative, with averted vs delayed infections

**Date:** run 2026-11-23 (local, 58 cohort ODE runs).

**Question.** A collaborator suggested VE may have a ceiling because unvaccinated children acquire natural immunity, so risks converge later in childhood. Our site anchors already contrast a vaccinated and an unvaccinated cohort per birth over an age window; what do cumulative, per-susceptible and averted-versus-delayed measures show?

**Method.** The exp101 maternal-aware cohort ODE (the model behind the exp102/132/141 anchors): two arms (all vaccinated vs none), same FOI in both, each starting from mass 1 at birth; no herd effects, no waning; counts are solver-integrated accumulators. Fits: India exp102 cohort age_binned; Bangladesh exp102 cohort age_binned and infnum; Malawi exp127 Hasso+ITS age_binned and infnum; the exp161 free Hasso infnum fit at each site. Course take 0.5/0.6 (India, doses 42/70/98 d), 0.6/0.7 at 70/119 d plus 0.6 at 42/70 d (Bangladesh), 0.6 at 42/70 d (Malawi); horizon 120 months. Definitions: window VE per birth (the existing definition); b1 = rate per susceptible person-time; b2 = risk among children susceptible at window start; cumulative VE to 6/12/24/36/60/120 months; net cases averted per 100 births. Code `cf_ve.py`, `run.py`, `plot.py`; numbers `outputs/summary_primary.csv`, `outputs/summary_all.csv`.

**Verification** (`outputs/verification.txt`, all pass): take = 0 gives |VE| below 5.3e-4 everywhere (BDF restart floor); the exp161 free-fit anchors are reproduced (Bangladesh 0.3494 / 0.5203; India 0.3575); accumulators agree to 1e-14; cohort mass is 1 to 2e-11; 0 of 58 runs infeasible.

## Correction (2026-11-24): India cohort numbers
The first run converted the India cohort_tn course take to a per-dose take with exp101's `solve_p_U`, which uses only the first two of the three doses; the exp102 India fits were fitted with `maternal_common.solve_p_U` (all three doses). Per-dose take was therefore too high (0.38 vs 0.27 at T 0.6), overstating India cohort VE (e.g. 6-24 m 0.39 vs 0.26 at T 0.6). Found when the exp102 fit's own VE (0.359 at its fitted take 0.70) was not reproduced; with the correct conversion it is (0.359). The India rows below were rerun (`outputs/`; superseded run kept in `outputs_before_pU_fix/`, `figures_before_pU_fix/`). Bangladesh and Malawi were not affected (two-dose schedules, formulas agree; Bangladesh free-take fits reproduce their own VE) and the India Hasso free fit is unchanged. Conclusion changes: India's cumulative VE at the pinned takes is about 0.29 (T 0.6) and 0.23 (T 0.5), lower than first reported, so the India cohort fit needs its fitted take (0.70) to meet the TN anchor.

## Results (course take 0.6, detected-symptomatic, median over seeds)

Window VE per birth by age (months):

| Fit | 0–6 | 6–12 | 12–18 | 18–24 | 24–36 | 36–60 | 60–120 |
|---|---|---|---|---|---|---|---|
| India cohort age_binned | 0.13 | 0.24 | 0.28 | 0.31 | 0.34 | 0.36 | 0.31 |
| India Hasso free | −0.32 | 0.53 | 0.60 | 0.58 | 0.52 | 0.38 | 0.05 |
| Bangladesh cohort age_binned | 0.08 | 0.30 | 0.36 | 0.36 | 0.31 | 0.20 | 0.13 |
| Bangladesh cohort infnum | 0.09 | 0.29 | 0.37 | 0.41 | 0.41 | 0.32 | 0.09 |
| Bangladesh Hasso free | −0.17 | 0.33 | 0.43 | 0.45 | 0.41 | 0.21 | 0.04 |
| Malawi age_binned | 0.34 | 0.33 | 0.41 | 0.44 | 0.42 | 0.18 | 0.01 |
| Malawi infnum | −0.06 | 0.43 | 0.42 | 0.35 | 0.31 | 0.20 | 0.01 |
| Malawi Hasso free | 0.36 | 0.53 | 0.51 | 0.45 | 0.37 | 0.29 | 0.08 |

Cumulative VE:

| Fit | 12 m | 24 m | 60 m | 120 m |
|---|---|---|---|---|
| India cohort (T 0.6) | 0.22 | 0.25 | 0.29 | 0.29 |
| India cohort (T 0.5) | 0.16 | 0.19 | 0.23 | 0.23 |
| Bangladesh cohort age_binned | 0.25 | 0.29 | 0.28 | 0.26 |
| Bangladesh Hasso free | 0.23 | 0.31 | 0.31 | 0.31 |
| Malawi age_binned | 0.33 | 0.35 | 0.35 | 0.35 |

## Observations

1. **The ceiling is real only where natural immunity accrues fast.** Window VE falls after 24–36 months in the high-FOI fits (Bangladesh cohort age_binned 0.36 → 0.20 → 0.13; Malawi 0.42 → 0.18 → 0.01). In the Bangladesh cohort fits 73–80% of unvaccinated children are infected by 12 months and 94–96% by 24 months; the Hasso free fits have about 100% infected by 12 months because their FOI is extreme (0.07–0.08 per day, `base_beta` at its cap). India's cohort fit has low FOI (0.0014 per day, 61% infected by 24 months) and its VE keeps rising to 0.36 at 36–60 months, 0.31 at 60–120.
2. **The late decline is not lost benefit.** Cumulative VE is flat from about 24 months, and net cases averted per 100 births never fall after the peak (peak at the end of the horizon in every fit). By 120 months detected-symptomatic cases averted per 100 births are 14 (India cohort), 32 (Bangladesh cohort), 31 (Malawi age_binned). Late windows show low VE because few cases remain in either arm.
3. **The VE definition matters most in early life.** Per-susceptible VE (b1, b2) exceeds per-birth VE by 0.02–0.15 at 6–36 months in high-FOI fits (Bangladesh Hasso free, 6–12 months: 0.33 per birth, 0.46 b1, 0.56 b2). After about 36 months the three agree.
4. **infnum gives negative early VE** (0–6 months: −0.17 Bangladesh, −0.32 India, −0.06 Malawi) from its non-monotone P(symptomatic) by order; the known exp98 artifact, not a ceiling effect.
5. **The pins do not reproduce the anchors for the exp102 cohort fits**, which were calibrated at their own take: Bangladesh Y1 0.27–0.29 vs PROVIDE 0.507 at T 0.6 (0.34–0.36 at 0.7); India 6–24 months 0.26 at T 0.6 and 0.20 at T 0.5 vs TN 0.355 (the fit's own fitted take 0.70 reproduces 0.359; see correction).
6. **Severe disease (external sensitivity only).** The fits have no severity layer, so I applied Gladstone P(severe | symptomatic) 0.17/0.23/0.24 by order. Cumulative severe VE to 60 months: 0.23 India cohort, 0.25–0.27 Bangladesh cohort, 0.23–0.45 elsewhere. Gladstone's fractions are flat by order, so this moves VE by a few points and says nothing about a severity ceiling. Lewnard Table 2 slopes were not used as probabilities.

## Acceptance
Usable as the counterfactual VE description for the cohort-supported fits, with these limits: FOI held fixed, direct effects only, no waning, so population-level VE (exp88/98/140) will differ; Malawi's anchor is a population-level ITS VE and these are its direct-effect analogue; India cohort_tn fits now use exp102's 3-dose course-take conversion (`maternal_common.solve_p_U`), as they were fitted; the India Hasso free fit keeps the exp132 convention (its own anchor is reproduced); Hasso free fits' late convergence is built in by the extreme FOI and they use the best seed only; a first-event trial-style hazard ratio is not computed (no episode history), b1/b2 are the nearest analogues; seed spread is in `summary_all.csv` (Bangladesh cohort age_binned window VE spans up to about 0.1 across seeds).

## Next
- Severity-layer version once exp162 settles which severity weights (if any) the Hasso fits can support.
- Repeat with take and FOI at the anchors' own values for the exp102 cohort fits (observation 5).
- Population-level comparison with exp140 for the same fits.

## Artifacts
`README.md`, `cf_ve.py`, `run.py`, `plot.py`; `outputs/results.jsonl`, `summary_all.csv`, `summary_primary.csv`, `verification.txt`, `run.log`; `figures/cf_ve_{india,bangladesh,malawi}.png`.
