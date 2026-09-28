# Exp 72 — India: is the `Q25` miss biology or detection-model misspecification?

**Question.** exp71 confirmed the `Q25`/IR tension is real and localized: the
model tracks the real Kaplan-Meier age-at-first-detection curve closely
through ~12 months, then the real data shows a sharp drop-and-plateau right
at 12 months (MAL-ED's stool-collection protocol switches monthly→quarterly
exactly there) while the model keeps declining smoothly. That switch is
already an explicit mechanism in the code (`det_asymp_of_age_months`:
asymptomatic detection probability drops from ~36% to ~12% at 12 months,
built from literature constants — shedding duration, EIA assay sensitivity,
sampling interval). This experiment asks: **can realistic uncertainty in
those detection-model constants alone (holding the transmission/immunity
structure fixed at exp71's confirmed optimum) reproduce the real data's sharp
break, without needing any change to the underlying biology?**

This matters directly for trusting vaccine-impact projections: the VE/impact
pipeline (exp60-63) is built on the transmission/immunity parameters
(`sus_after_1`/`sus_r2`/`sus_r3`/`base_beta`), validated against IR-by-age
(which already fits well) — not on the detection-model constants, which only
affect how "age at first DETECTED infection" is computed. If detection
uncertainty alone resolves the `Q25` miss, that's reassuring: the biology
driving VE projections was never the problem. If it doesn't, that's a
genuine reason to suspect the immunity/transmission structure itself, and to
prioritize a real mechanism change (e.g. the two-strain model flagged since
exp44) before trusting VE numbers built on it.

**Plan.**
- Freeze all 12 transmission/immunity parameters at exp71's best-seed fit
  (seed 1, logL=-260.43) — precompute the expensive age-structured
  equilibrium ODE ONCE from these frozen values (it doesn't depend on
  detection parameters at all), so each detection-parameter trial only needs
  the cheap cohort-model re-solve, not a full re-fit.
- Free 4 detection-model parameters, currently hardcoded constants in
  `cohort_model.py`/`run.py`:
  - `DET_SYMP` (symptomatic-infection detection probability, currently
    0.80×0.85=0.68) — bounds [0.4, 0.95].
  - `SHED_DAYS` (rotavirus fecal shedding duration, currently 13.0 days) —
    bounds [5, 21] days (literature range for immunocompetent children).
  - `EIA` (antigen-assay sensitivity, currently 0.85) — bounds [0.6, 0.95].
  - `SWITCH_AGE_MONTHS` (monthly→quarterly stool-collection switch,
    currently hardcoded at exactly 12) — bounds [9, 15] months.
- Re-optimize only these 4 parameters (`differential_evolution`, small
  search given only 4 dims) against the REAL composite likelihood (full
  IR-by-age recomputed each trial since `DET_SYMP` feeds it directly; real
  `repeat_frac`; full real survival-curve likelihood over all 243 children).
- Compare the resulting fit (especially the survival curve's shape right
  around 12 months) against exp71's frozen-detection baseline.

**Success criteria.** If the detection-only search reproduces the sharp
12-month break within plausible parameter ranges and gets `Q25` close to
15.1mo while keeping IR-by-age good, that's strong evidence the mismatch is
ascertainment, not biology — reassuring for the VE pipeline. If it can't
(hits its bounds without closing the gap, or only closes it with implausible
detection-parameter values), that points back to the immunity/transmission
structure as the real culprit, and the two-strain model becomes the next
serious candidate to build.
