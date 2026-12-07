# Exp 172 — Hasso `infnum` refit at the 0.6 pin with a wider search and a tighter VE anchor, three sites

**Date:** fits run on zebra 2026-12-04 (six fits, 5,600-6,600 s each, 26 workers each); written 2026-12-07. Design and prediction: `README.md`, committed before the run.

**Question.** The Hasso `infnum` fits are the pessimistic ones in the booster forecasts at every site ([exp167](../167_malawi_booster_take_headroom/SUMMARY.md), [exp168](../168_malawi_booster_headroom_slow_decline/SUMMARY.md), [exp170](../170_bgd_india_booster_take_decline_sweeps/SUMMARY.md)). Is that the `infnum` structure against the hospital curve plus the VE anchor, or how the fits were searched and anchored?

**Method.** `infnum` only, one seed per cell (1721; start population includes the shape-only and earlier anchored fits, so not an independent search), course take fixed at 0.6, m = 0.43, differential evolution as in exp165 (Malawi) and exp132/141 (India, Bangladesh); `base_beta` bound raised from 3 to 10. **Wide:** anchor sigmas as in the source experiment. **Tight:** every VE sigma divided by 3. Anchors: Malawi ITS <1 y 0.37 (0.25-0.47) plus Madhi 0.494; India Tamil Nadu direct VE 0.355 +/- 0.036 (6-23 m); Bangladesh PROVIDE Year 1 0.507 +/- 0.079 and Year 2 0.244 +/- 0.157 (`fit_*.py`, `seed_uk_*.py`, `run.py`, `analyze.py`).

**Result.** **Widening the search does not rescue the `infnum` fits; getting each anchor into its band costs 7 to 28 log-lik of case-age fit, well above the 1.92 per constraint rule, so the shortfall is a real tension between the hospital curve and the anchor at the 0.6 pin, not a search artefact.** Malawi's ITS VE moves from 0.205 (exp165) to 0.230 at a cost of 0.2 and reaches 0.351 only at a cost of 7.1; India's anchored fit at 0.6 costs 4.3 (wide) or 8.4 (tight) against a cost of zero when the take is free (exp132: take 0.39); Bangladesh's Year 1 target is reached only at a cost of 27.6 with a 296-day maternal duration.

![Case-age log-lik cost of the anchored fits against the shape-only fit, and the anchor VE reached, by site and variant](figures/refit_cost_and_anchor.png)

Case-age log-lik against the best shape-only fit of the same structure, and fitted values (`outputs/refit_table.csv`):

| Site, variant | Cost (log-lik) | Anchor VE reached (target) | `base_beta` (cap 10) | Maternal duration (d) | Per-dose take |
|---|---|---|---|---|---|
| Malawi, wide | 0.23 | ITS 0.230 (0.37; band 0.25-0.47), Madhi 0.58 | 10.0 (at cap) | 75 | 0.61 |
| Malawi, tight | 7.10 | ITS 0.351, Madhi 0.56 | 1.4 | 96 | 0.71 |
| India, wide | 4.34 | TN 0.425 (0.355 +/- 0.036) | 10.0 (at cap) | 103 | 0.73 |
| India, tight | 8.41 | TN 0.369 | 10.0 (at cap) | 123 | 0.78 |
| Bangladesh, wide | 0.93 | Y1 0.196 (0.507), Y2 0.448 (0.244) | 4.3 | 108 | 0.55 |
| Bangladesh, tight | 27.55 | Y1 0.489, Y2 0.426 | 10.0 (at cap) | 296 | 0.83 |

## Observations

1. **Malawi: a wider bound alone is not the limit.** Wide ITS VE is 0.230, up from 0.205 at a cost of 0.2 log-lik, still just below the band and with `base_beta` at the new cap of 10, so the bound is not what stops the fit. Pulling the anchor three times harder reaches 0.351 inside the band, but costs 7.1 log-lik (threshold 3.84 for the two anchors) and changes the structure: order multipliers 0.70 / 0.59 / 0.10 against 0.15 / 0.94 / 0.16 for the wide fit, maternal duration 96 days against 75, and `sus_after_1` at its upper bound of 1.0.
2. **India: the 0.6 pin is in tension with the Tamil Nadu anchor on the Hasso curve.** Exp132 with the take free matched the anchor at no cost (take 0.39, maternal 48 d, logL -1674.57). At the pinned 0.6 the wide fit overshoots (0.425, 1.9 sigma high) at a cost of 4.3 and the tight fit reaches 0.369 at 8.4, with the maternal duration stretched to 103-123 d (against 35-49 d in the shape-only fits) and `base_beta` at the cap. This agrees with exp132: matching this anchor wants a lower take or a much slower route to protection.
3. **Bangladesh: PROVIDE Year 1 is not reachable at 0.6 without implausible parameters.** The wide fit stays at Year 1 0.196 (target 0.507) at a cost of 0.9 and Year 2 0.448 (target 0.244), as exp141 found at 0.7 (0.24-0.26 and 0.54-0.55). The tight fit reaches Year 1 0.489 only with a maternal duration of 296 days and per-dose take 0.83, at a cost of 27.6 log-lik. Year 2 stays high (0.43) in both.
4. **Four of the six fits end at the widened `base_beta` cap.** The search pushes transmission as high as it is allowed to go, with `sus_r3` near 0. Those fits are bound-limited again, so a still-larger cap would move them further; I did not test it. The two fits not at the cap are Malawi tight (1.4) and Bangladesh wide (4.3).
5. **Prediction check.** Written beforehand: Malawi wide changes little and tight reaches 0.25 or higher at a cost of several log-lik (both confirmed: 0.230 and 0.351; 7.1). India: the take pin plus the anchor lowers VE and the cost is small (cost not small: 4.3-8.4; I did not compute the shape-only VE at 0.6, so I cannot say VE fell). Bangladesh: Year 1 stays out of reach and Year 2 overshoots (partly wrong: the tight fit does reach Year 1, at a cost of 27.6 and a 296-day maternal duration; Year 2 overshoots in both).

## Acceptance

Answers the question: the Hasso `infnum` shortfall is not a search failure. For each site, bringing the anchored VE into its band requires either losing a large amount of case-age fit or moving the maternal duration and transmission to extreme values, so the structure and the pin are in tension with the anchor. It does not yet say what that does to booster headroom. The new fits have not been run through the booster forecast; the Malawi tight fit (in the ITS band, cost 7.1) is the obvious candidate. Limits: one seed per cell and a start population containing earlier fits; point fits, no uncertainty; four of six fits at the widened cap; the Madhi anchor is a severe-disease estimate applied to symptomatic outcome; the TN anchor is an author estimate; PROVIDE anchors are severity-matched All-RVD at take 0.6 rather than the trial take; the course take is fixed, not fitted.

## Next

- Put the new fits through the exp167/170 booster forecast (Malawi tight; India and Bangladesh wide and tight) to see whether any changes the headroom conclusions. Not yet run.
- Rerun the capped fits (Malawi wide, India both, Bangladesh tight) with `base_beta` up to 30 to see whether the cap or the structure is limiting.
- For India, compute the shape-only fit's TN VE at take 0.6, to complete the exp132 comparison.

## Artifacts

`README.md` (design, prediction), `fit_malawi.py`, `fit_india.py`, `fit_bangladesh.py` (drivers), `seed_uk_malawi.py`, `seed_uk_india.py`, `seed_uk_bangladesh.py` (likelihoods), `run.py` (launcher), `analyze.py`; `outputs/fits_{malawi,india,bangladesh}_infnum_{wide,tight}.jsonl` (fits), `outputs/run_*.log`, `outputs/refit_table.csv`; `figures/refit_cost_and_anchor.png`. The three Hasso case-age CSVs were copied beside the scripts but are git-ignored.
