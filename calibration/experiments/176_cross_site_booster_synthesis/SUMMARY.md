# Exp 176 — Cross-site booster synthesis: India has the most headroom, Bangladesh the least when the decline slows, Malawi's low ceiling is the maternal-take assumption, and natural immunity does not separate the sites

**Date:** forecasts run 2026-12-11 (local: take 1 scenarios about 10 min each, swap 15 min); written 2026-12-11.

**Question.** Does a blind 9-month booster show promise, and where is it likely or unlikely to reach 75% under-2 symptomatic VE? Is the difference between sites driven by natural-immunity parameters (AK's reading), or by something else? (A) Synthesis of exp167-175 by site and decline scenario; (B) the take = 1 ceiling by site; (C) a swap of natural-immunity parameters between fits. Design and predictions are in `README.md`.

**Result.** **At the 0.6 take pin a 2035 booster reaches 75% under-2 VE in 2036 in India under every decline scenario (median 89%, 79%, 75% for fast, slow and none; the last only just), and in Malawi and Bangladesh only under fast decline (72%, 73%). When the decline slows Bangladesh falls furthest (57% slow, 55% none) and Malawi is intermediate (67%, 54%). At the take ceiling the order is India, Bangladesh, Malawi, and Malawi's shortfall disappears when maternal antibody is assumed not to reduce take (98% with no decline). Swapping natural-immunity parameters between fits moves individual fits by up to 20 points, but not in a way that follows the site gap: two seeds within India or Bangladesh differ as much as the sites do.**

![Under-2 VE in 2036 by site, primary only and with a 2035 booster, median and range over all fits, under fast, slow and no decline](figures/site_headroom.png)

Course take 0.6, 2036 VE, median [min-max] over all structures and seeds per site (`outputs/synthesis_table.csv`; exp167/168 Malawi, exp170 India and Bangladesh):

| Site | Decline | Primary only | With booster | Increment | 2045 | Fits ever at or above 75% (median first year) |
|---|---|---|---|---|---|---|
| India (10 fits) | Fast | 52% | 89% [51-93] | +36 | 100% | 10 / 10 (2036) |
| | Slow | 42% | 79% [54-86] | +37 | 77% | 8 / 10 (2036) |
| | None | 39% | 75% [53-82] | +37 | 72% | 6 / 10 (2036) |
| Malawi (10) | Fast | 44% | 72% [61-85] | +27 | 90% | 10 / 10 (2038) |
| | Slow | 41% | 67% [51-75] | +26 | 76% | 8 / 10 (2043) |
| | None | 37% | 54% [42-63] | +17 | 53% | 0 / 10 |
| Bangladesh (13-14) | Fast | 37% | 73% [60-83] | +37 | 95% | 13 / 13 (2037) |
| | Slow | 29% | 57% [42-63] | +28 | 63% | 0 / 13 |
| | None | 27% | 55% [38-78] | +28 | 57% | 1 / 14 |

![Median under-2 VE in 2036 with a 2035 booster at course take 0.6 and at per-dose take 1 with m = 0.43 and m = 1, by site and decline](figures/take1_ceiling.png)

Take ceiling (per-dose primary take 1, booster take 1, maternally immune infants at m times that; 2035 booster; 2036 VE, median; `outputs/synthesis_summary.txt`):

| Site | Decline | m = 0.43 | m = 1 | Fits ever at or above 75% (m = 0.43) |
|---|---|---|---|---|
| India | any | 100% | 100% | 10 / 10 |
| Bangladesh | Fast / slow / none | 99% / 96% / 90% | 100% / 99% / 99% | 14 / 14, 14 / 14, 12 / 14 |
| Malawi | Fast / slow / none | 86% / 81% / 66% | 100% / 100% / 98% | 10 / 10, 10 / 10, 2 / 10 |

A booster take of 0.85 instead of 1 (per-dose primary take 1, m = 0.43) lowers the median by 5 points or fewer (Malawi fast 81% against 86%, slow 77% against 81%, none 63% against 66%; Bangladesh slow 92% against 96%).

![Change in 2036 booster VE after swapping sus_after_1, sus_r2 and sus_r3 between six Hasso infnum fits, donor from the same site or another site, fast and no decline](figures/swap_effect.png)

## Observations

1. **India is the most promising site and Bangladesh the least when the decline slows.** India's lead rests on a +36 to +37 point increment at every decline. Bangladesh has the same increment under fast decline (+37) but starts from a lower primary-only VE (37% against 52% for India), so it falls below 75% as soon as the decline slows. Malawi's increment is the smallest (+17 to +27).
2. **Most of the site ordering is already there before the booster.** Primary-only VE under fast decline is 52% (India), 44% (Malawi) and 37% (Bangladesh), and the booster adds 36, 27 and 37 points. Bangladesh and Malawi end up level under fast decline (73% and 72%) because Bangladesh's larger increment cancels its lower start; under slow and no decline they separate again, because Malawi's 2045 VE (76% slow) is higher than Bangladesh's (63%).
3. **Malawi's low ceiling is the maternal assumption.** At per-dose take 1 with the model's rule (m = 0.43) Malawi under no decline stays at 66% (2 of 10 fits reach 75%), against 90% (Bangladesh) and 100% (India); with m = 1 it reaches 98%. Malawi has the longest fitted maternal durations (about 75 to 107 d), so the assumed reduced take in maternally immune infants removes the most take there. This is the largest single assumption-dependent number in the arc, and it rests on one ROTAHOST quartile ratio (exp101).
4. **Site differences persist at the ceiling, and m accounts for Malawi's.** With no decline the medians at the 0.6 pin are 75%, 55% and 54% (India, Bangladesh, Malawi), at take 1 with m = 0.43 they are 100%, 90% and 66%, and with m = 1 they are 100%, 99% and 98%. India is 100% in every take 1 scenario; Bangladesh gains 9 points from m (no decline) and Malawi 32.
5. **Natural immunity does not separate the sites.** The swap changed the 2036 booster VE of the six Hasso `infnum` fits by between -23 and +37 points under fast decline and between -19 and +7 under no decline, but not along site lines: India seeds as donors gave each other -32 and +20, Bangladesh seeds +25 and -4, and the two Malawi seeds are indistinguishable (0 points). Giving Malawi the natural-immunity parameters of another site never raised its VE under no decline (-12 to +1 points, 43% to 30-44%), so the Malawi shortfall is not a natural-immunity effect. The largest changes come from donors with extreme parameters (India seed 111: `sus_r2` 0.998 and `sus_r3` 0.97, so almost no natural immunity, with a matched `base_beta` of 0.24 against about 3 for the others).
6. **Under fast decline the swap results are noisy.** The decay constant `k` is refitted for every swapped fit and, as in exp174/175, tracks the assumed decline poorly for some fits, so the fast-decline changes (up to +37) are partly `k` artefacts. The no-decline results (mostly within 3 points, outliers -19 to +7) are cleaner.
7. **The Hasso `infnum` refits (exp173 to exp175)** sit below the all-structure medians for India under slow and none (54-55% and 46-48% in 2036) and Malawi tight does not reach 75% under slow decline (exp173); the medians above are over all structures and are not changed by the refits.
8. **Prediction check (README).** (A) Ordering under fast, slow and none (India above Malawi at or above Bangladesh; India above Malawi above Bangladesh; 75 / 54 / 55): right. The primary-only VE not ranking the sites as the booster VE does: not clearly either (Bangladesh is lowest primary-only and level with Malawi with the booster). The largest increment in India: wrong (Bangladesh's +37 equals India's +36 under fast decline). (B) All sites reach 75% with m = 1 under fast decline, India under slow: right; Malawi rising most with m: right (+32 points under no decline); Bangladesh changing little: wrong (+9 under no decline); booster take 0.85 against 1 within 5 points: right at the median. (C) Natural-immunity swaps explaining a minority of the site gap: right, in the sense that they explain none of it systematically, but the gap itself is ill-defined with two seeds per site.

## Acceptance

Usable for the directional question: a booster shows promise at all three sites under a fast decline, India is the site where it is most likely to work, Bangladesh then Malawi are weaker, and Malawi's weakness is mostly an assumption about maternal antibody that the model cannot test. Not usable for point estimates of levels or years: the medians are over fits that disagree widely (India 51 to 93% under fast decline), decline, take and m are assumptions, waning is untested, and the Bangladesh tight Hasso refits depend on the `base_beta` cap (exp175). Limits of the swap: six fits (two per site, one structure family), no refit of the case-age shape after swapping, `base_beta` matched on the unvaccinated under-2 incidence only, `k` refitted per fit; it measures the sensitivity of VE to three susceptibility parameters, not natural-history uncertainty. Limits of the take = 1 runs: a counterfactual ceiling, schedule and coverage unchanged, per-dose take 1 so maternally immune infants are at m.

## Next

- Test waning (primary and booster) directly, since it affects every years-to-75% claim.
- Vary maternal duration and force of infection separately to attribute what is left of the site gap (the Bangladesh tight fit with a 300 d maternal duration is the extreme).
- Pin down the maternal-take assumption (m) for Malawi: it moves the no-decline ceiling from 66% to 98%.

## Artifacts

`README.md` (design, predictions), `run.py` (take = 1 scenarios; env `PERDOSE`, `BT`, `MFIX`, `SCEN`), `swap.py` (natural-immunity swap), `analyze.py` (parts A and B), `analyze_swap.py` (part C), `outputs/raw_pd1_*.jsonl`, `outputs/raw_swap_sus.jsonl`, `outputs/synthesis_table.csv`, `outputs/synthesis_summary.txt`, `outputs/swap_table.csv`, `outputs/swap_summary.txt`, run logs, copied inputs; `figures/site_headroom.png`, `figures/take1_ceiling.png`, `figures/swap_effect.png`.
