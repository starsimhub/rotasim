# Exp 175 — `base_beta` cap at 100 and a wider decay-constant bound: the exp174 fast-decline drops were mostly the `k` bound; Bangladesh tight still moves with the cap (87%, 80%, 74% in 2036)

**Date:** fits run 2026-12-11 (zebra, 29 and 32 min); forecasts local (2 min); written 2026-12-11.

**Question.** [Exp174](../174_hasso_infnum_beta_cap30/SUMMARY.md) left two things open: whether India tight and Bangladesh tight are still limited by the `base_beta` cap (28.3 and 30.0), and whether the fast-decline drops in their forecasts were an artefact of the decay constant `k` ending on its search bound of 0.12.

**Result.** **India tight is converged (cap 100 reproduces the cap 30 fit exactly). Bangladesh tight gains another 3.4 log-lik with `base_beta` at 90.8, anchors moving by 0.006 and 0.012. With `k` searched up to 0.5 the exp174 drops mostly disappear (India tight 69% to 75%, Bangladesh tight 69% to 80% in 2036), but Bangladesh tight's fast-decline VE keeps falling as the cap rises (87%, 80%, 74% at caps 10, 30, 100) and its `k` fit gets worse (squared error 7.6, 11.7, 15.9).** The Bangladesh tight verdict (75% reached within two years of a 2035 booster under fast decline) holds at every cap; the level and the year do not.

![Fast-decline booster VE for India tight, Bangladesh tight and Bangladesh wide by base_beta cap, with k searched up to 0.12 (dotted) and 0.5 (solid)](figures/k_bound_and_cap100.png)

Fits, cap 30 to cap 100 (`outputs/cap100_summary.txt`): India tight nh -1680.74 to -1680.74, `base_beta` 28.3 unchanged, maternal 122 d; Bangladesh tight nh -11314.28 to -11310.91 (+3.36), VE Y1 0.477 to 0.483 (target 0.507), Y2 0.432 to 0.444, `base_beta` 30.0 to 90.8, maternal 303 to 310 d.

Fast decline, booster 2035, course take 0.6, 2036 VE (`outputs/cap100_forecast_table.csv`):

| Fit | `k` up to 0.12 | `k` up to 0.5 (`k`, squared error) | First year at or above 75% (`k` up to 0.5) |
|---|---|---|---|
| India tight, cap 10 | 76% | 76% (0.114, 1.65) | 2036 |
| India tight, cap 30 and 100 (same fit) | 69% | 75% (0.136, 1.14) | 2036 |
| Bangladesh tight, cap 10 | 83% | 87% (0.131, 7.64) | 2035 |
| Bangladesh tight, cap 30 | 69% | 80% (0.164, 11.74) | 2036 |
| Bangladesh tight, cap 100 | not run | 74% (0.199, 15.91) | 2037 |
| India wide, cap 10 / 30 | 74% / 72% | 74% / 74% | 2037 |
| Malawi wide, cap 10 / 30 | 64% / 65% | 64% / 65% | 2042 / 2041 |

## Observations

1. **India tight is converged.** The cap 100 fit is identical to the cap 30 fit to the printed precision, so `base_beta` 28.3 is an interior optimum and exp174's India tight result stands.
2. **The exp174 fast-decline drops were mostly the `k` bound.** With `k` free, India tight is 75% (against 69%) and Bangladesh tight cap 30 is 80% (against 69%). The remaining 7-point gap for Bangladesh tight against cap 10 (87%) is not explained by `k` alone, since its `k` fit is worse (squared error 11.7 against 7.6).
3. **Bangladesh tight is not fully converged.** `base_beta` 90.8 is near the new cap of 100 and the likelihood is still improving with the cap (+7.0, then +3.4). Each rise gives a fit further above the transmission threshold whose unvaccinated incidence tracks the assumed -7.66%/yr decline less well (`k` 0.131, 0.164, 0.199; squared error 7.6, 11.7, 15.9). The VE it implies under fast decline therefore depends on the cap and on how well `k` can track, not on the data.
4. **The tight Bangladesh fit sits in an odd corner.** Maternal duration 296 to 310 d (earlier Bangladesh fits 26 to 34 d) and `base_beta` near 100 are both far from the other fits; I would not treat this fit as the best estimate of Bangladesh. The wide Bangladesh fit (Y1 VE 0.196, 67% in 2036) is the other end, so the Bangladesh fast-decline range across the two variants is roughly 67 to 87% in 2036.
5. **Prediction check.** Written beforehand (README): India tight gains under 1 log-lik (right, 0.00); Bangladesh tight gains 1 to 5 with `base_beta` between 30 and 100 (right, +3.4 and 90.8); anchors move under 0.03 (right); `k` interior for all fits with squared error under 3 (partly wrong: `k` is interior at all, but Bangladesh tight's error is 7.6 to 15.9); fast 2036 VE moves back toward cap 10 values, India tight 74 to 76% and Bangladesh tight 78 to 85% (right for India and Bangladesh cap 30, wrong for Bangladesh cap 100, 74%).

## Acceptance

Closes the exp174 questions for India tight and for the `k` bound, and corrects the exp173 and exp174 fast-decline numbers for the high-beta fits (use the `k` up to 0.5 column; exp173 and exp174 SUMMARYs are not edited). It does not settle Bangladesh tight: its fast-decline VE (74 to 87%) depends on the cap. Limits: point fits, one seed; Bangladesh tight still near its bound; the `k` fit is a one-parameter least squares on log unvaccinated incidence and cannot track the assumed decline for fits far above threshold; fits at cap 10 for Malawi tight and Bangladesh wide were not rerun (their `k` was already interior).

## Next

- Use the `k` up to 0.5 forecasts in the cross-site synthesis ([exp176](../176_cross_site_booster_synthesis/README.md)) and show the Bangladesh range across caps, not a single fit.

## Artifacts

`README.md`, `run.py` and `fit_*.py` (fits), `run_forecast.py` (forecast with `KMAX` and `CAPS`), `analyze.py`, `outputs/fits_{site}_infnum_tight.jsonl`, `outputs/raw_forecast.jsonl`, `outputs/cap100_summary.txt`, `outputs/cap100_forecast_table.csv`, logs, copied inputs; `figures/k_bound_and_cap100.png`.
