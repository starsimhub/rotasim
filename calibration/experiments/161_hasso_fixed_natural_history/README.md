# Exp 161 — Hasso infnum fits with the natural history fixed at published values

**Date:** 2026-11-20 (set up before any run).

**Question.** Collaborators will ask what happens if the immune parameters are taken from published data and only the rest is fitted under infnum. Exp146/155 used Gaussian priors on the literature values; the exact-values test (exp160) exists only for the Mexico City cohort. For the sites whose hospital curves prefer infnum (Hasso India, Malawi, Bangladesh, Guatemala), how much log-likelihood does it cost to hold the natural history at the published values, and what do those models then predict (goodness of fit, booster VE) compared with the cohort-supported age_binned fits?

**Design.** Same setups as exp146 (Bangladesh PROVIDE two-window anchor, take 0.7; India TN anchor, take free; Malawi ITS anchor, take 0.6) and exp155 (Guatemala, Bolivia two-window anchor, take 0.7), `base_beta` upper bound 6.0, case-age log-likelihood scaled by min(1, 1000/N) as in exp146. No priors. Three variants:
- **free**: no constraint; the same-objective reference.
- **vellore**: sigma after 1/2/3 infections 0.61 / 0.48 / 0.33 (Gladstone 2011, Vellore), P(symptomatic) by order 0.30 / 0.28 / 0.19, maternal mean duration 180 d (maternal efficacy solved per draw), all held exactly (7 df).
- **velaz**: sigma 0.62 / 0.40 / 0.34 (Velazquez 1996 NEJM adjusted infection risk ratios, abstract only), everything else free (3 df).
Warm starts: exp141/132/127 unconstrained fits and the exp146/155 prior fits. Seeds 1401, 1402 (2 seeds; exp146 seeds agreed to 0.02). Run niced on zebra, which is shared.

**Cost and decision rule (fixed before the runs).** Cost = best `free` objective minus the best fixed-variant objective (objective = joint minus (1 − SCALE) × case-age logL). Treat as a likelihood-ratio statistic: rejection thresholds on the log-likelihood scale (half the chi-square 95% point) **7.03 for 7 df (vellore), 3.91 for 3 df (velaz)**; within 1 unit of a threshold is borderline. Caveats stated in advance: point fits; Hasso curves are smoothed (exp124 obs. 5), and Bangladesh is down-weighted to 1000 effective cases, so these are approximate effective-N likelihood ratios; parameters on caps make df approximate.

**Follow-ups after the fits (separate analysis scripts).** Goodness-of-fit figures for the fixed fits next to the free and cohort age_binned fits; booster VE projections with the exp138/140 machinery for the fixed fits against the cohort age_binned fits (India, Bangladesh; Malawi infnum + age; no cohort comparator for Guatemala).

## Addendum (2026-11-20, before the run): variant `gladsig`

Added after the first fits, at the request of the project lead, so sigma can be compared with sigma: **sigma fixed at 0.61 / 0.48 / 0.33 (Gladstone 2011, Vellore) only; P(symptomatic) and maternal duration free; 3 df.** This isolates the sigma values from the `vellore` variant's extra constraints (P(symptomatic) 0.30 / 0.28 / 0.19 and maternal 180 d), which the first results (India and Malawi collapse to a zero-transmission fit) suggest drive that variant's failure. Same setups, seeds, bounds and decision rule as `velaz`: threshold **3.91** (3 df), borderline within 1 unit. Costs are against this experiment's own `free` fit once it exists; until then they are provisional (marked `*` in `analyze_costs.py`) and search-limited in both directions.
