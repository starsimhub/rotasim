# Exp 86 — India: does the booster's dose-history-independence assumption matter?

**Result.** Requiring at least 1 prior primary dose for booster eligibility
costs a modest, consistent **~1.5-2.7 percentage points** of population-
impact VE across all age bins, both timings (6mo/9mo give nearly identical
results — the restriction is about eligibility, not timing mechanics), and
both primary-take values (0.5/0.6), at realistic coverage (0.664). The
`36m+` bin loses the most (~2.1-2.7pt); `6-11m` loses the least (~1.4-1.8pt).

![Impact of requiring prior dose](figures/dose_dependence_impact.png)

**Validated before trusting this:** the new `ode_model_age_booster_dosedep.py`
module (adds dose-level tracking through to the 9mo booster boundary via a
dose-stratified `coarse[0]` sub-state) was checked to reproduce the
original `ode_model_age_booster.py` EXACTLY (0.0 diff) when
`require_prior_dose=False`, for both timings, before the `True` results
were trusted.

## Observations

1. **exp68's dose-history-independence assumption is low-to-moderate
   consequence, not large.** A ~2-point VE cost is real but doesn't change
   any of this arc's qualitative conclusions (booster still delivers large
   incremental impact; coverage still dominates). The booster's benefit
   mostly comes from reaching children the primary series DID reach but
   who didn't successfully seroconvert (take-failures), not from reaching
   children the program never touched at all.
2. 6mo and 9mo timings give nearly identical dose-dependence costs — makes
   sense, since this restriction only changes WHO is eligible, not when
   the eligible population is boosted.
3. This used exp74's unconstrained ridge (exp81's original grid), not
   exp83/85's VE-constrained ridges — a separate, orthogonal question from
   which VE estimate to trust.

## Next

This completes the planned India arc from exp81's next-steps list
(revised take pin → VE-constrained refit → dose-independence test). Per
AK: now simulating expected booster VE under BOTH exp83 (AK-TN) and exp85
(Nair) ridges at matched take, to test whether Nair's ridge predicts
higher booster VE (hypothesis: the booster acts like one more
natural-infection-equivalent step, and Nair's fit implies stronger
per-step protection generally).
