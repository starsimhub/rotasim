# Exp 166 — Hasso fits with a fixed age shape on the symptom/severity weight (Lewnard Table 2 slope)

**Date:** run 2026-11-24/25 on zebra (outputs synced to the local folder 2026-12-04); written 2026-12-04.

**Question.** [Exp 162](../162_severe_layer_fixed_natural_history/SUMMARY.md) showed that fixing severity by infection order (Gladstone) adds no age shape and is rejected at every Hasso site. Hospital (Hasso) cases fall with age. Does an age slope from Lewnard et al. 2018 (Table 2, Vesikari >= 11, rate ratio per log-month of age) fit the curves at no cost compared with a freely fitted age effect? Structure `infage` (exp100): weight = p_age(<6, 6-11, 12+ months) x order multipliers (1, r2, r2*r3). Sigma, maternal parameters, transmission, order multipliers and the weight level p_age(<6 m) are free; the other two age bins are tied to p_age(<6 m) by the slope at assumed ages 3 / 9 / 18 months (2 constraints). Weights carry shape only; levels are free, so this tests shape, not severity levels. Hasso is the hospital-based surveillance source, which is why the severity layer matters here and not for the cohorts.

**Result.** **Only the shallow Vellore first-infection slope (RR 0.86) is compatible with the Hasso curves, and only at some sites; the Mexico City slope (RR 0.56) and the steep Vellore bracket (RR 0.38) are rejected at all four sites.** Cost = best `free` objective minus the variant's best objective (same objective), threshold 3.00 (half the chi-square 95% point, 2 df), fixed in the README before the runs.

![Cost of each fixed age slope against the free age fit, by site, and the Bangladesh split into case-age and VE-anchor parts](figures/cost_vs_free.png)

| Site | vfirst (RR 0.86) | mfirst (RR 0.56) | vsteep (RR 0.38) |
|---|---|---|---|
| Bangladesh | **1.32** | 9.92 | 34.38 |
| Guatemala | **1.58** | 5.06 | 8.66 |
| Malawi | 3.92 (borderline) | 18.82 | 41.68 |
| India | 11.53 | 29.41 | 49.01 |

Both seeds (1401, 1402) agree to within about 1.5 for every variant and site (largest: Bangladesh `vsteep`, 1.5). 32 fits = 4 sites x 4 variants x 2 seeds. Full table: `outputs/cost_table.csv`.

## Observations

1. **Shape, not anchors, drives the cost at Bangladesh.** Splitting the Bangladesh cost into the (1000-effective-case) case-age log-likelihood and the two PROVIDE VE terms: `vfirst` 1.22 + 0.10, `mfirst` 9.48 + 0.43, `vsteep` 31.89 + 2.49 (total 1.32 / 9.92 / 34.38). Case-age is about 93% of the cost in every variant. The VE term matters most for `vsteep`, where year-1 VE falls to 0.33-0.35 against the PROVIDE target 0.507 +/- 0.079, but the rejections stand without it. At the other sites the VE term is below 0.2 in magnitude.
2. **Hospital curves want a shallow decline of severity with age.** Cost rises monotonically with slope steepness at every site (RR 0.86 < 0.56 < 0.38).
3. **No collapse.** `base_beta` is 0.12 to 4.3 across all 32 fits, so none is a zero-transmission fit like exp161 `vellore`. The one near-threshold fit (India `vsteep` seed 1401, beta 0.12) has the same objective as seed 1402 (beta 1.23), so it reflects a flat likelihood.
4. **The fixed slope pushes first-infection protection out.** In India and Malawi `vfirst` fits, sigma after one infection is about 1.0 (no protection) and protection appears only after the second infection (0.07-0.26). In Bangladesh, sigma after one infection is 0.36 (`free`), 0.74-0.80 (`vfirst`) and about 1.0 (`mfirst`). This is the same escape seen in exp162 `gprod`: when the age shape is imposed, protection moves out of the first infection to compensate. The costs therefore include shape that sigma cannot fully absorb, and the fitted sigma values are not natural-history estimates.
5. **Levels and sigma are not identified.** p_age(<6 m) differs by up to 4x between seeds at the same objective (India `mfirst`: 0.23 vs 0.94), and sigma sits on different ridges between seeds. Only the objective and the ratios between age bins are interpretable.
6. **Bangladesh maternal duration sits at its upper bound** (243-244 days) in all 16 Bangladesh fits, so every Bangladesh result, including the cheap `vfirst`, is conditional on that bound.
7. **Third-infection multiplier is small** (0.02-0.28 at the cohort sites; `vfirst` India 0.12-0.18). Guatemala's second-infection multiplier is 0, consistent with 91 pseudo-cases being unable to separate anything.
8. **Structure cost against the exp162 free infnum reference** (same objective): free `infage` costs 4.34 (India), 3.93 (Malawi), 1.01 (Bangladesh) and is better by 0.82 at Guatemala. Part of India's and Malawi's `vfirst` cost may therefore come from `infage` being unable to represent infnum's non-monotone order weights, not from the slope. Malawi's two `free` seeds differ by 2.2 (-1458.43 vs -1456.24); `vfirst` Malawi costs 3.92 against the better seed and 1.72 against the worse, so its borderline status depends on the reference seed.

## Acceptance

Usable as a negative result for the Mexico City and steep Vellore slopes at all four Hasso sites, and as a partial positive for the shallow Vellore slope (compatible at Bangladesh and Guatemala; borderline at Malawi; rejected at India). It says nothing about severity levels or sigma, which are unidentified. Limits: point fits with two seeds; smoothed Hasso curves; Bangladesh down-weighted to 1000 effective cases; the representative ages (3 / 9 / 18 months) are assumed bin midpoints; Table 2 slopes were estimated for P(severe | infection) within cohorts, not hospital admission; `infage` cannot represent non-monotone order weights; Bangladesh maternal duration is bound-limited; Guatemala has little power; the VE take is pinned at the 0.70 cap for Bangladesh and Guatemala.

## Next

- Order-specific age slopes (option 2, Vellore 0.86 / 0.38 / 0.26 by previous infections) with free levels: does an order-dependent slope remove the sigma escape?
- Relax or justify the Bangladesh maternal upper bound (currently binding in every fit) and rerun `vfirst` there.
- Compare `vfirst` with a free `infnum` fit at the same objective for India and Malawi to separate slope cost from structure cost (observation 8).
- Obtain severe-case counts by infection order and age from the cohorts (MAL-ED too sparse alone: 7 of 161 Bangladesh, 2 of 44 India at Vesikari >= 11) so the severity layer is identified by data instead of fixed by assumption.

## Artifacts

`README.md` (design and decision rule), `run_agefix_hasso.py` (fit), `jobs.txt`, `run_queue.sh` (zebra launch), `plot_costs.py` (figure and table); `outputs/fits_<site>_<variant>.jsonl` (per-seed fits), `outputs/run_*.log`, `outputs/cost_table.csv` (total, case-age and VE-anchor costs); `figures/cost_vs_free.png`.
