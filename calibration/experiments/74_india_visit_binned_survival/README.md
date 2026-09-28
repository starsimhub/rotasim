# Exp 74 — India: does correcting the survival likelihood's bin width fix the `Q25` miss?

**Question.** exp72/73 ruled out two biological/observation-*level*
mechanisms (detection-rate tuning, risk heterogeneity) for the `Q25` miss —
both can only produce smooth changes to the survival curve, and the real
data's feature is a sharp kink at 12 months. Inspecting the raw MAL-ED
event ages directly (per AK's request) found real evidence consistent with
a *measurement-resolution* artifact rather than pure biology: an 81-day
dead gap (15.3-17.9mo) with zero detections, followed by evenly-spaced
singleton events (~46-54 days apart) — a pattern consistent with quarterly
visits catching different kids one at a time, though not conclusive on its
own from only 17 post-12mo events.

The current composite likelihood's survival term (`composite_logL` in
`57_india_ode_direct_fit/run.py`) scores every detected event against a
**one-month-wide bin** (`S[floor(a)] - S[floor(a)+1]`), regardless of age —
but MAL-ED's real stool-collection protocol is monthly before 12 months and
**quarterly (3-month-wide)** after. Scoring a quarterly-resolution
detection against a 1-month bin systematically over-penalizes the model:
it's being asked to precisely locate an event within a window 3x narrower
than the real data can actually resolve. This experiment corrects that
specific mismatch — a measurement-model fix, not a biology change — and
re-fits.

**Plan.**
- New survival-likelihood term: for each detected event at age `a`, use
  the *real* visit-interval bin containing `a` (1-month bins if `a<12`,
  3-month bins anchored at 12 if `a>=12`: `[12,15), [15,18), ...`) instead
  of always a 1-month bin. Evaluate `S` via direct continuous interpolation
  of the raw cohort-ODE solution (not the coarser monthly `GRID` snap used
  elsewhere) for precision at the exact bin edges. Censored observations
  use exact continuous `S(a)` (also a minor precision improvement, not the
  primary fix).
- Real IR-by-age and real `repeat_frac` terms are UNCHANGED (repeat_frac
  already interpolates continuously against the raw cohort solution, no
  bug there).
- Full 12-parameter unconstrained re-fit (not a frozen/diagnostic scope
  like exp72/73 — this changes the likelihood itself, so the right test is
  whether the TRUE best fit under the corrected likelihood looks
  different). Same 6 seeds as exp58/71, same subprocess-per-seed pattern,
  same DE settings, for direct comparability.

**Success criteria.** If the corrected likelihood's best fit reproduces
the real survival curve's shape (including the apparent plateau, since the
wider quarterly bins should let a smooth model curve emerge as
"compatible with" a plateau's worth of missing data rather than
"contradicted by" it) with a `Q25` much closer to 15.1mo, that confirms
the mismatch was substantially a likelihood-specification artifact, not
biology — genuinely reassuring for the VE-projection trust question. If it
barely moves (like exp72/73), that rules out the measurement-resolution
explanation too and argues the real data's pattern needs a genuine
mechanism after all (return to two-strain/seasonality/other, informed by
whatever AK's further strain-data check finds).
