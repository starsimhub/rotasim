# Exp 155 — Guatemala Hasso case-age curve with the Bolivia VE anchor (infnum, age_binned)

**Date:** run 2026-11-13 on zebra; written 2026-11-16.

**Question.** Following exp154 (the Guatemala Hasso curve is typical of Latin American sites and close to India), can the Guatemala case-age curve plus the Bolivia two-window VE anchor identify the natural-history parameters as a Hasso-only fit, as was done for Bangladesh (exp141), India (exp132) and Malawi? Does the infnum or the age_binned structure fit better?

**Method.** `run_one_prior_fit.py` fits the Guatemala Hasso case-age curve (91 pseudo-cases, no down-weighting) plus the Bolivia 2-dose test-negative VE anchor (6–11 m 64% (34–80), ≥12 m 72% (52–86); doses at 61/122 d; take fixed 0.7; maternal efficacy 0.43) plus the exp146/152 literature priors on sigma and maternal duration (and, for infnum, on P(symptomatic) by order). Births/deaths 29.0 / 5.5 per 1,000. `base_beta` upper bound 6.0. Differential evolution, popsize 25, 150 iterations, warm-started from the exp141 Bangladesh fits, 3 seeds (1001–1003) per structure.

**Result.** infnum is better by 3.7 log-likelihood units (best objective −184.33 vs −188.03) and is **reproducible across seeds**, but both structures **under-reach the Bolivia VE anchor**, and age_binned **does not identify `base_beta`** (0.99 to 5.93 across seeds with objectives within 2.1). The infnum solution sits on the literature prior for sigma (0.64 / 0.48 / 0.33 vs prior 0.61 / 0.48 / 0.33), so the data add little beyond the prior.

![Objective, base_beta, anchor-window VE and sigma by seed for each structure](figures/seed_agreement.png)

## Observations

1. **infnum seeds are identical.** All 3 seeds give objective −184.327, case-age log-likelihood −177.45, sigma [1.0, 0.64, 0.48, 0.33], P(symptomatic) by order [0.347, 0.083, 0.0], maternal 85.8 d, `base_beta` 0.079. This is one well-converged optimum, but `base_beta` 0.079 is very low compared with the age_binned and other-site fits (1.0–6.0), and P(symptomatic | order ≥ 3) is exactly 0. Whether `base_beta` or the order terms are at a bound was not checked.
2. **age_binned has a ridge in `base_beta`.** Seeds 1001/1002/1003: objective −188.03 / −190.17 / −190.17, `base_beta` 5.93 / 1.18 / 0.99, maternal 86 / 66 / 66 d, age weights [0.23, 0.44, 0.93] / [0.44, 0.70, 0.79] / [0.54, 0.83, 0.91]. Sigma for order 3+ is about 0.001–0.008 in every seed, i.e. complete protection after two infections.
3. **VE anchor.** Model VE at the two anchor windows: infnum 0.599 / 0.588; age_binned 0.42–0.46 / 0.51–0.54, against 0.64 / 0.72. At take 0.7 the model cannot reach the Bolivia values for either structure, age_binned by 15–20 points. The anchor's uncertainty (34–80% and 52–86%) covers the infnum values and the upper age_binned values.
4. **Case-age fit.** Case-age log-likelihood −177.45 (infnum) and −176.8 to −179.2 (age_binned): nearly equal, so the 3.7-unit gap in the objective comes mostly from the prior and VE terms (log-prior −5.66 vs −4.2 to −10.0), not from the shape of the curve.
5. **Priors matter.** The literature priors are from the Vellore cohort (Gladstone 2011), so a Guatemala fit that lands on them is partly circular for the India-versus-Latin-America comparison.

## Acceptance

Not usable as an independent Latin America natural-history estimate: infnum is prior-dominated and reproduces the prior sigma, age_binned does not identify `base_beta`, neither reaches the Bolivia VE at take 0.7, and a 91-pseudo-case smoothed curve (exp154 observation 3) carries little shape information. Usable as a check that nothing in the Latin American hospital curve contradicts the India-derived structure, and as a warm start. Take is fixed at 0.7 (not fitted), so VE under-reach could be partly a take choice. There is no sensitivity to the prior widths (`SD_SIGMA`, `SD_P`, `SD_MAT`) or to take.

## Next

- Rerun with take free, or at the 0.5/0.6 India pin, to see whether the VE shortfall is a take artefact.
- Rerun without the literature priors (as exp156 did for Mexico) to see how much of the infnum result is the prior.
- A Mexico City cohort fit (exp156) now supplies the natural-history parameters that this Hasso-only fit cannot identify.

## Artifacts

- `run.py` / `run_one_prior_fit.py` / `run_one_fit.py` — orchestrator, fit and the exp141-derived evaluator; `hasso_guatemala_case_age.csv` — input curve; `run_one_seed_uk.py` — shared model code.
- `summarize.py` → `outputs/analysis.txt` (all numbers quoted above) and `figures/seed_agreement.png`.
- `outputs/fits_guatemala_{infnum,agebinned}_litprior.jsonl` — one record per seed; `outputs/run_{infnum,agebinned}.log` — run logs.
