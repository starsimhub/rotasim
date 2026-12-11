# Exp 174 — Hasso `infnum` refits with the `base_beta` cap at 30: the cap was limiting two fits; the fast-decline forecast drops are confounded by the decay-constant bound

**Date:** fits run 2026-12-11 (zebra, about 1 h each, four fits); forecasts rerun locally the same day (12 fits, 167 s); written 2026-12-11.

**Question.** [Exp172](../172_hasso_infnum_anchor_refit/SUMMARY.md) bounded `base_beta` at 10, and four of its six fits ended on the bound. Is the cap limiting those fits, so that the exp172 costs and the [exp173](../173_hasso_refit_booster_headroom/SUMMARY.md) forecasts are partly bound artefacts?

**Method.** The four capped fits (Malawi wide, India wide, India tight, Bangladesh tight) rerun with the bound at 30, warm-started from the exp172 optimum, new seed 1741, otherwise as exp172 (`README.md`; `run.py`, `fit_*.py`). Because two fits crossed the README's 2 log-lik threshold, the exp173 forecast was rerun for all four (`run_forecast.py`: course take 0.6, fast, slow and no decline, boosters 2035 and 2040).

**Result.** **Raising the cap changes the fits by 0.05 to 0.35 log-lik for Malawi wide and India wide, which were not really bound, but by 2.3 (India tight) and 7.0 (Bangladesh tight) for the two that sat on the bound. Anchor VEs move by at most 0.017. Under slow and no decline the booster forecasts barely move (at most 3 points). Under fast decline the 2036 VE of the two bound fits falls (India tight 76% to 69%, Bangladesh tight 83% to 69%), but those forecasts are not trustworthy: the mode-B decay constant `k` ended at its upper bound of 0.12 for Bangladesh tight (and for India tight and India wide at cap 30), and the squared error of the fit to the assumed -7.66%/yr unvaccinated-incidence path rose (Bangladesh tight 11.4 to 31.5), so the unvaccinated run is not following the intended decline. The fast-decline drops are therefore at least partly a bound artefact, not a finding.**

![Booster 2035 under-2 VE with cap 10 against cap 30 refits, by decline scenario, for four fits](figures/cap30_comparison.png)

Fits (`outputs/cap30_fit_table.csv`, `outputs/cap30_summary.txt`; nh = case-age log-lik):

| Fit | nh cap 10 | nh cap 30 | Anchor VE cap 10 | Anchor VE cap 30 | `base_beta` | Maternal duration |
|---|---|---|---|---|---|---|
| Malawi wide | -1451.33 | -1451.28 (+0.06) | ITS 0.230, Madhi 0.580 | 0.234, 0.572 | 10.0 to 14.9 | 75 to 79 d |
| India wide | -1678.93 | -1678.58 (+0.35) | TN 0.425 | 0.408 | 10.0 to 21.6 | 103 to 107 d |
| India tight | -1682.99 | -1680.74 (+2.25) | TN 0.369 | 0.364 | 10.0 to 28.3 | 123 to 122 d |
| Bangladesh tight | -11321.27 | -11314.28 (+6.99) | Y1 0.489, Y2 0.426 | 0.477, 0.432 | 10.0 to **30.0** | 296 to 303 d |

Booster 2035, course take 0.6, under-2 VE, exp173 forecast (cap 10) to exp174 (cap 30), with the first year at or above 75% (`outputs/cap30_forecast_table.csv`):

| Fit | Fast, 2036 | Fast, first 75% | Slow, 2036 | Slow, first 75% | None, 2036 |
|---|---|---|---|---|---|
| Malawi wide | 64% to 65% | 2042 to 2041 | 56% to 57% | never | 46% to 46% |
| India wide | 74% to 72% | 2037 | 55% to 55% | never | 48% to 47% |
| India tight | 76% to **69%** | 2036 to 2038 | 54% to 54% | never | 46% to 46% |
| Bangladesh tight | 83% to **69%** | 2035 to **2040** | 70% to 67% | 2041 to 2042 | 57% to 55% |

## Observations

1. **The cap mattered only where the fit was on it by a margin.** Malawi wide and India wide were close to the optimum already (+0.06 and +0.35 log-lik); India tight and Bangladesh tight gained 2.3 and 7.0 and moved `base_beta` to 28.3 and 30.0. Two of the four moved past the README's 2 log-lik threshold, so the README expectation (all under 1) is wrong for them.
2. **Anchors are stable.** No anchor VE moved by more than 0.017, so the anchor-versus-case-age tension reported in exp172 (7 to 28 log-lik to reach the bands) is not a bound artefact.
3. **Slow and no decline forecasts are robust.** Changes in 2036 VE are within 0.5 points for Malawi and India, and -2.9 and -2.0 points for Bangladesh tight (slow, none). The India and Malawi misses of 75% under slow and no decline stand. Bangladesh tight under slow decline reaches 75% in 2042 instead of 2041.
4. **The fast-decline drops are confounded by `k` hitting its bound.** The per-fit decay constant `k` (saved in `outputs/raw_forecast.jsonl` as `kfit` records; I first wrote that it was not saved, which was wrong) is searched on 0 to 0.12. At cap 10 it was 0.102 (Malawi wide), 0.107 (India wide), 0.114 (India tight) and 0.120 (Bangladesh tight, on the bound, sse 11.4). At cap 30 it is 0.108 (Malawi wide, sse 0.78) and 0.1199 for India wide, India tight and Bangladesh tight (sse 1.14, 3.35 and 31.5). A higher `base_beta` puts the system further above the transmission threshold, so a larger `k` is needed to get the same decline and the search runs out of room. Where `k` is on its bound the unvaccinated incidence declines less than -7.66%/yr, the vaccinated-to-unvaccinated ratio is measured against a different path, and the fast VE is not comparable with the cap 10 value. Slow and none do not use `k` (slow reuses exp149's `k`, none has no decline), which is why they are stable.
5. **Bangladesh tight is still on the bound** (`base_beta` 30.0, and India tight is at 28.3). Going from 10 to 30 gained 7.0 log-lik, so a further raise may move it again.
6. **Correction.** The first draft of this SUMMARY (committed as b97f2b9) read the fast-decline drops as findings and said `k` was not saved; observation 4 and the Result sentence were corrected after the `kfit` records were checked.
7. **Prediction check.** Written beforehand: case-age change under 1 and anchor VE change under 0.03 (half wrong: anchors true, India tight and Bangladesh tight case-age wrong); forecast 2036 VE moves under 2 points for fast and under 3 points for slow and none (wrong: India tight -6.2 and Bangladesh tight -13.5 under fast; right for slow and none); Bangladesh tight still reaches 75% under slow decline, year may shift by one or two (right: 2041 to 2042).

## Acceptance

Usable as a check on the exp172 and exp173 numbers. It leaves the anchor-cost conclusion and the slow and no decline conclusions of exp173 standing, and it retires two exp173 fast-decline values (India tight 76% and Bangladesh tight 83% in 2036, to be replaced with 69% and 69%; the exp173 SUMMARY is not edited). Limits: point fits, one seed per cell, a single forecast per fit (no fit spread); Bangladesh tight still at its bound; fast-decline forecasts for the high-beta fits are confounded by `k` at its upper bound; Malawi tight and Bangladesh wide (not capped in exp172) not rerun, so their exp173 forecasts are unchanged.

## Next

- [Exp175](../175_beta_cap100_k_bound/README.md): raise the `k` bound (to 0.5) and rerun the fast forecasts for the exp172 and exp174 fits; raise the `base_beta` cap to 100 for Bangladesh tight and India tight.
- Cross-site write-up of the headroom arc using the exp170 to exp174 numbers, with the exp174 values for the tight refits.

## Artifacts

`README.md` (design, expectation, addendum with the forecast prediction), `run.py` and `fit_*.py` (fits), `run_forecast.py` (forecast), `analyze.py`, `outputs/fits_{site}_infnum_{variant}.jsonl` (fits), `outputs/raw_forecast.jsonl` (forecast records), `outputs/cap30_fit_table.csv`, `outputs/cap30_forecast_table.csv`, `outputs/cap30_summary.txt`, `outputs/run_*.log`, `outputs/coverage_rotac_series.csv` and `outputs/forecast_scn_smooth_vx_free_cases.csv` (inputs copied from exp173); `figures/cap30_comparison.png`.
