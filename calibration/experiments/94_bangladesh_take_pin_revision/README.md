# Exp 94 — Bangladesh: revise the primary-series `take` pin against real-world seroconversion evidence

**Question.** exp67/92/93 all fixed Bangladesh's vaccine-dose success
probability (`TAKE=0.74`) by borrowing India's original Nair-matched
value — never independently justified for Bangladesh. India's own
exp81 arc found that borrowed value didn't bracket India's real-world
VE evidence and revised it down to 0.5/0.6. This experiment does the
Bangladesh-specific equivalent, using evidence that's actually a closer
mechanistic match: direct per-dose IgA seroconversion rates from
Bangladesh Rotarix trials (not VE estimates requiring back-calculation),
since `take` in this model literally represents "did this dose succeed"
— the same quantity seroconversion measures.

**Evidence (three independent Bangladesh Rotarix trials, verified via
web search 2026-10-14, not assumed):**
- Zaman et al. 2010 (original Bangladesh efficacy trial): 56.5-66.7%
  IgA seroconversion after the 2-dose series.
- A separate Bangladesh Rotarix/OPV-coadministration trial: 57-67%
  (67% no-OPV arm, 57% OPV-concomitant arm).
- A more recent head-to-head RotaTeq-vs-Rotarix Dhaka trial: 64%
  seroconversion (Rotarix arm, measured at 14 weeks).
- One outlier (Chen et al., PMC6030840, "RV-IgA responses are impaired
  and serve as a suboptimal correlate of protection"): only 27%
  seroconverted — but this paper explicitly measures a stricter
  concentration-based endpoint flagged by its own authors as a
  suboptimal correlate, not a like-for-like comparison with the other
  three. Treated as a sensitivity/lower bound, not a primary anchor.

Three independent trials converge tightly on **56-67%, centered ~60%**
— tighter agreement than India had across its three (VE-based) anchors,
and a more direct mechanistic match to `take`. This justifies revising
Bangladesh's `TAKE` from 0.74 down to **0.6**, mirroring India's
exp79-83 pivot.

**Design — repeat exp92's method, take revised:**
- Same corrected visit-binned survival likelihood (exp89), same
  severity-matched All-RVD VE target, same two windows (Year1 18wk-1y
  target 0.507, Year2 1-2y target 0.244) — only `TAKE` changes, 0.74 to
  0.6.
- Both models (age_binned, infnum), same 6 seeds, same
  `differential_evolution`/subprocess-per-seed pattern as exp89/92/93.
- Runs on zebra.

**Success criteria.** Does fixing `take=0.6` (vs. 0.74) meaningfully
shift the `sus_r2`/`sus_r3` ridge, the way India's Nair-vs-AK-TN
comparison (exp85) found a real, non-overlapping shift from a take/
VE-estimate change? Does the natural-history fit cost change? Flag
whether this changes exp90/91's downstream population-impact/booster
conclusions enough to warrant re-simulating them under the new ridge
(not done in this experiment — a likely follow-up, not yet scoped).
