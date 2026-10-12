# Exp 88 — Bangladesh: population impact vs take, across coverage and FOI scenarios (both models)

**Question.** First step in recreating India's full arc (exp62/63 onward)
for Bangladesh. India's exp62 built the age-structured population-impact
mechanism (`ode_model_age_vax.py`); exp63 ran it across a take/coverage/FOI
grid. Bangladesh has the natural-history fits (exp64 age_binned, exp65
infnum) and VE ridges (exp66/67) but no population-impact model at all yet
— everything from India's exp78 onward depends on this existing first.

**Design — reuses exp62/63's mechanism and grid UNCHANGED, changing only
the ridge source and demographics (per AK: keep India's vaccine schedule
and coverage convention, since Bangladesh has no real-world coverage data
of its own yet):**
- `ode_model_age_vax.py` copied byte-for-byte from exp62 (no site-specific
  constants inside it — birth/death/coverage are all passed in via
  `ODEParams`/`VaxParams` at call time, not hardcoded).
- Demographics: `birth_rate_per_1000=19, death_rate_per_1000=6` (Bangladesh,
  per exp64/65/66/67), replacing India's 16/7.
- **Both models carried forward, not selected** (per AK's standing
  instruction for this Bangladesh arc) — runs the full grid twice, once
  per ridge: exp64's age_binned seeds and exp65's infnum seeds. Separate
  output files per model, one combined comparison figure.
- Same grid as India's exp63: `take` ∈ {0.5,...,0.98} (11 points),
  `coverage` ∈ {0.40, 0.664, 0.85}, `FOI scale` ∈ {1.0, 0.85, 0.7} (each
  ridge draw's own fitted `base_beta` scaled), 6 seeds per model — reusing
  India's Rotavac 3-dose 6/10/14wk schedule and coverage levels (no
  Bangladesh-specific vaccine data exists to use instead).
- 75%-population-impact-VE threshold-take calculation, same as exp63,
  reported per model (age_binned vs infnum) given exp67 already found the
  two models' VE ridges diverge (infnum's median VE ~1.3x higher than
  age_binned's at matched take).

**Success criteria.** Does Bangladesh's population impact / required-take
picture look structurally similar to India's (exp63), or does the
Bangladesh-specific natural-history ridge (especially `sus_r3`, which
drives this result per exp62/63's own finding) produce a meaningfully
different required-take-for-75% answer? And do the two Bangladesh models
(age_binned/infnum) diverge here the way they diverged in exp67's VE
ridge, or does population-level averaging narrow that gap (exp62's own
open question, now asked cross-model as well as cross-seed)?
