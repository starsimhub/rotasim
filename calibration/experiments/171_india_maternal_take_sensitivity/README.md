# Exp 171 — India booster headroom: sensitivity to the maternal take factor m

**Date:** 2026-12-04 (written before any run).

**Question.** [Exp169](../169_malawi_maternal_take_sensitivity/SUMMARY.md) found that, at Malawi, booster headroom is insensitive to the maternal take factor m (fixed at 0.43, exp101) when the primary course take is pinned (design A) and very sensitive when the per-dose take is held (design B). Malawi has long fitted maternal durations (69-107 d); India's are short (26-34 d, so few infants are maternally immune at vaccination). Does the insensitivity hold at India, where [exp170](../170_bgd_india_booster_take_decline_sweeps/SUMMARY.md) put the 0.6 pin on the edge under slow or no decline?

**Design.** Exp169's machinery (`run.py` adapted: India, course take as a second dimension): the 10 India fits (`cohort_tn|age_binned` x 6, `hasso_shape|agebinned` x 2, `hasso_shape|infnum` x 2), actual ROTAC series, 3-dose schedule at 42/70/98 d, blind 9-month booster (take 0.85, coverage 0.97), 2035 or 2040, 2022-2050, course take 0.6 (the pin) and 0.5, fast (-7.66%/yr, mode B, k from exp139), slow (-1.45%/yr, mode B, k from exp149) and no decline. Design A (course take re-pinned) at m in {0.2, 0.43, 0.7, 1.0}; design B (per-dose take fixed at its m = 0.43 value) at m in {0.2, 0.7, 1.0}. Booster maternal take m * 0.85. Fits not refit.

**Outputs and expectation (stated before running, to be checked).** Booster VE in the year after introduction and ten years later, fits at or above 75%, first year at or above 75%, for each design, m, take and trajectory. Expectation: design A is essentially insensitive to m (differences about 1 point or less, as at Malawi, and smaller because few infants are maternally immune); design B is much less sensitive than at Malawi (a few points, not 20-40), because few Indian infants are maternally immune at 6 weeks; m = 0.2 is feasible for every fit. If any of this is wrong, say so.

**Not done.** No under-1 anchor check (see exp170). Bangladesh not run (maternal durations also short); a follow-up if needed.

**Caveats.** Those of exp169 and exp170: fits not refit at each m; fitted FOI taken to represent 2022; no importation; VE includes herd effects; booster take and coverage not varied; India structures not separated by cohort data.
