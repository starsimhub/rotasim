# Exp 171 — India booster headroom: sensitivity to the maternal take factor m

**Date:** run 2026-12-04 (local, 420 fits, 2,035 s); written 2026-12-04.

**Question.** [Exp169](../169_malawi_maternal_take_sensitivity/SUMMARY.md) found Malawi booster headroom insensitive to m (fixed at 0.43, exp101) when the course take is pinned and very sensitive when the per-dose take is held. India's fitted maternal durations are short (about 26-34 d). Does the insensitivity hold there, where [exp170](../170_bgd_india_booster_take_decline_sweeps/SUMMARY.md) put the 0.6 pin on the edge under slow or no decline? Design and prediction in `README.md`, written before the run.

**Method.** Exp169's machinery for the 10 India fits (`run.py`, `analyze.py`): actual ROTAC series, 3-dose schedule, blind 9-month booster (take 0.85, coverage 0.97) from 2035 or 2040, course take 0.6 and 0.5, fast (-7.66%/yr), slow (-1.45%/yr) and no decline. Design A re-solves the per-dose take so the course take stays at the pin (m = 0.2, 0.43, 0.7, 1.0); design B holds the per-dose take at its m = 0.43 value (m = 0.2, 0.7, 1.0). Fits not refit.

**Result.** **At India the 0.6-pin headroom is only mildly sensitive to m in both designs: raising m from 0.43 to 1.0 adds about 3-5 points of VE, and lowering it to 0.2 removes about 2-3. That is small against Malawi's design-B swing of 25 points, but not negligible where the pin sits on the 75% line: with no decline the fits ever at or above 75% at 0.6 go 3 / 6 / 6 / 6 (m = 0.2, 0.43, 0.7, 1.0) and at 0.5, 0 / 0 / 1 / 2.** The fast-decline conclusion (goal reached in 2036) does not depend on m. Every fit is feasible at m = 0.2.

![India under-2 VE with a 2035 booster by maternal take factor m under fast, slow and no decline, designs A and B](figures/m_sensitivity.png)

Under-2 VE with a 2035 booster at course take 0.6, median [min-max] over the 10 fits (`outputs/m_sensitivity_table.csv`, `outputs/m_sensitivity_summary.txt`):

| Decline | Design, m | Primary-only 2036 | Booster 2036 | Booster 2045 | Fits ever at or above 75% |
|---|---|---|---|---|---|
| Fast | A, 0.2 / **0.43** / 0.7 / 1.0 | 50 / **52** / 56 / 59% | 87 / **89** / 91 / 92% | 100% in all | 10 / 10 in all |
| | B, 0.2 / 0.7 / 1.0 | 49 / 57 / 61% | 86 / 91 / 93% | 100% in all | 10 / 10 in all |
| Slow | A, 0.2 / **0.43** / 0.7 / 1.0 | 40 / **42** / 44 / 45% | 77 / **79** / 81 / 83% | 75 / **77** / 78 / 81% | 8 / 8 / 8 / 8 of 10 |
| | B, 0.2 / 0.7 / 1.0 | 38 / 45 / 48% | 77 / 81 / 84% | 74 / 81 / 83% | 6 / 8 / 8 of 10 |
| None | A, 0.2 / **0.43** / 0.7 / 1.0 | 37 / **39** / 40 / 43% | 73 / **75** / 77 / 80% | 70 / **72** / 73 / 75% | 3 / 6 / 6 / 6 of 10 |
| | B, 0.2 / 0.7 / 1.0 | 36 / 43 / 46% | 73 / 78 / 80% | 70 / 74 / 77% | 3 / 6 / 8 of 10 |

At course take 0.5 (2036 booster VE, A, m = 0.2 / 0.43 / 0.7 / 1.0): fast 80 / 82 / 84 / 85%; slow 70 / 72 / 74 / 76% (ever at or above 75%: 1 / 3 / 3 / 6 of 10); none 66 / 68 / 70 / 72% (0 / 0 / 1 / 2 of 10).

## Observations

1. **India is sensitive to m at the 3-5 point level even with the course take pinned, unlike Malawi's 1 point.** Primary-only VE in 2036 under the fast decline rises from 50% (m = 0.2) to 59% (m = 1.0) in design A. The pin fixes the average course take over each fit's maternal status, so the effect must come from how the take is split, but I have not identified the mechanism here (a possibility is the 3-dose schedule, where the pinned average is spread over three doses at different ages).
2. **Design B is not much more sensitive than design A at India.** Booster VE in 2036 (fast) at m = 1.0 is 93% in B and 92% in A, against 98% and 72% at Malawi. Few Indian infants are maternally immune at the dose ages, so holding the per-dose take changes the average course take little.
3. **The sensitivity matters only where the pin sits near the goal.** Fast decline: no change in the conclusion. Slow decline at 0.6: 8 of 10 fits ever reach 75% at every m in design A (4 of 10 in 2045 at m = 0.2, 8 of 10 at m of 0.43 or more). No decline at 0.6: 3 of 10 at m = 0.2 against 6 of 10 at m of 0.43 or more; at 0.5 the count moves from 0 to 2 of 10.
4. **The fits that fail do so at every m.** The Hasso `infnum` fits stay at 54-61% (2036, 0.6, slow, design A, any m from 0.2 to 1.0), well under the goal; the m effect that moves the counts is among the other eight fits.
5. **Prediction check.** Written beforehand: design A essentially insensitive (differences about 1 point or less; wrong: 3-5 points between 0.43 and 1.0); design B much less sensitive than at Malawi (confirmed); m = 0.2 feasible for every fit (confirmed).

## Acceptance

Usable for the question asked. The exp170 conclusions for India hold across m between 0.2 and 1.0 for the fast decline, and the slow-decline conclusion at 0.6 holds for m of 0.43 or more (at m = 0.2 only 4 of 10 fits are at or above 75% in 2045). The no-decline conclusion (about half the fits reach 75% at 0.6, none at 0.5) shifts modestly with m. Limits: fits not refit at each m; no anchor check (as exp170); m varied for India only, Bangladesh not run; booster take and coverage not varied; fitted FOI taken to represent 2022; no importation; VE includes herd effects; the 10 fits are not independent draws.

## Next

- Refit the Hasso `infnum` structures with the VE anchor weighted (started next).
- Identify why the pinned course take leaves India sensitive to m (compare the per-dose p_U and the share of infants maternally immune at each dose, by fit).
- Run the m check for Bangladesh if cross-site completeness is wanted.

## Artifacts

`README.md` (design, prediction), `run.py` (fits; `TAKES`, `WORKERS` env), `analyze.py` (tables and figure), `outputs/raw_results.jsonl`, `outputs/run_exp171.log`, `outputs/m_sensitivity_table.csv`, `outputs/m_sensitivity_summary.txt`, `outputs/coverage_rotac_series.csv` and `outputs/forecast_scn_smooth_vx_free_cases.csv` (inputs copied from exp170); `figures/m_sensitivity.png`.
