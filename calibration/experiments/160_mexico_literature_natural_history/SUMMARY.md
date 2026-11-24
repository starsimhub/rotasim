# Exp 160 — Cost of fixing the Mexico City natural history at the literature values (Vellore and Velazquez)

**Date:** run 2026-11-19 on zebra (3–14 minutes per seed); written 2026-11-19.

**Question.** If the Mexico City cohort fit is forced to the Vellore-derived literature natural history (sigma 0.61 / 0.48 / 0.33, maternal duration 180 d; for one variant also infnum P(symptomatic) 0.30 / 0.28 / 0.19), how much does the cohort log-likelihood fall when every other parameter re-adjusts? Reference is the exp159 no-prior best (infnum −2226.68, age_binned −2220.18). The decision rule was fixed in `README.md` before any run: cost above 4.74 (4 df) or 7.03 (7 df) means Mexico rejects fixing those values.

**Method.** `run_fixed_fit.py` holds the quantities exactly (maternal efficacy is solved per draw so the mean duration is exactly 180 d) and fits the rest by differential evolution (popsize 20, up to 80 iterations, warm start from the exp159 best). Four variants × 3 seeds (1301–1303): infnum and age_binned with sigma + maternal fixed ("sigmat", 4 df); infnum with P(symptomatic) also fixed ("all", 7 df); and, added after the first three finished, "velaz" (3 df): sigma fixed at the Velazquez 1996 infection risk ratios 0.62 / 0.40 / 0.34 (NEJM abstract; full text not checked) with maternal duration free, infnum and age_binned, threshold 3.91 written in the README before the run. `summarize.py` writes `outputs/analysis.txt` and the figure.

**Result.** **Mexico rejects both the Vellore-derived values and, less strongly, the Velazquez sigma. Most of the original cost came from the 180 d maternal period, not from sigma.** Costs against the exp159 no-prior best (infnum −2226.68, age_binned −2220.18):

| Variant | Best log-lik | Cost | Threshold | Verdict |
|---|---|---|---|---|
| infnum, literature sigma + 180 d maternal fixed (4 df) | -2299.35 | 72.67 | 4.74 | rejected |
| age_binned, literature sigma + 180 d maternal fixed (4 df) | -2292.85 | 72.67 | 4.74 | rejected |
| infnum, + P(symptomatic) fixed (7 df) | -2307.06 | 80.39 | 7.03 | rejected |
| infnum, Velazquez sigma fixed, maternal free (3 df) | -2239.20 | 12.52 | 3.91 | rejected (3.2x) |
| age_binned, Velazquez sigma fixed, maternal free (3 df) | -2232.70 | 12.52 | 3.91 | rejected (3.2x) |

![Cost of fixing literature values and where it arises](figures/cost_of_fixing.png)

## Observations

1. **All three seeds of every variant agree to 0.01 log-likelihood units**, so costs are not search noise. infnum and age_binned have identical cost in each variant because the cost sits in components the two structures share.
2. **The maternal period carries most of the first three variants' cost.** Freeing maternal duration while fixing the Velazquez sigma cuts the cost from 72.7 to 12.5, so about 60 log-lik units belong to the 180 d period (the fit chooses 61 d; exp159 had 48 d). This tests the attribution that the first-infection component (72.02 of 72.67) suggested.
3. **Sigma still costs something.** With maternal free, the Velazquez sigma loses 12.52: 5.43 in the first-infection component, 7.09 in repeat infections, 0.00 in diarrhea. The data prefer weaker protection than Velazquez's 0.62 / 0.40 / 0.34 (exp159: 1.0 / 0.72 / 0.72), mostly through repeat infections. This sits at 3.2 times the threshold, so it is not borderline under the likelihood-ratio approximation, though that approximation is rough for point fits with parameters on caps.
4. **Compensation by transmission.** Fixing sigma raises base_beta to 0.083 (FOI 0.0057/day) against 0.045 (0.0045/day) in exp159; fixing the 180 d period raised it to 0.094 (0.0084/day). The extra transmission does not recover the first-infection timing.
5. **Fixing P(symptomatic) is a small extra cost (7.7)** compared with the maternal/sigma cost, and is not separable from it.
6. **Titer and maternal-efficacy parameters sit on flat directions** (e.g. infnum sigmat maternal efficacy 0.50 to 0.72, titer gsd 1.4 to 4.7 at identical log-likelihood); only the cost and the fixed quantities are interpretable.

## Acceptance

Closes the question exp159 left open, and the Velazquez follow-up. Usable conclusion: **the Mexico City cohort does not support the Vellore-derived natural history (cost 73 to 80), mostly because of the 180 d maternal period, and it also prefers weaker protection than Velazquez's own published risk ratios (cost 12.5 with maternal duration free).** Fixing the literature values for a Hasso refit would be an assumption this cohort contradicts. Limits: one cohort; point fits (parameters at caps, exp159 reference not guaranteed global optimum), so thresholds are approximate; Velazquez risk ratios are from the abstract and are adjusted risk ratios, not necessarily the model's sigma; detection assumed complete and the 60-day repeat-gap truncation unverified (exp156 caveats); model infection timing is too early (exp156 observation 3), so part of the cost may reflect missing structure such as an age-varying FOI.

## Next

- Fix maternal duration at 180 d with sigma free, to complete the separation (the reverse of the velaz variant).
- Decide, for the Hasso fits, which natural history to fix per site (literature values, or the Mexico estimates: sigma 1.0 / 0.72 / 0.72, maternal about 50 to 60 d) and record it as an assumption.
- Add an age-varying exposure or FOI term to the cohort model (carried over from exp159).

## Artifacts

- `README.md` — question and decision rule (fixed before runs); `run.py`, `run_fixed_fit.py`, `base_fit.py` — orchestrator, constrained fit, exp159 fit module; `mexico_city_gap_times.csv` — cohort data (gitignored).
- `summarize.py` → `outputs/analysis.txt` (all numbers quoted) and `figures/cost_of_fixing.png`.
- `outputs/fits_fixed_{infnum_sigmat,agebinned_sigmat,infnum_all,infnum_velaz,agebinned_velaz}.jsonl` — one record per seed; `outputs/run_*.log` — run logs (gitignored).
