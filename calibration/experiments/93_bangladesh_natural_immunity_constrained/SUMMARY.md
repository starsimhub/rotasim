# Exp 93 — Summary

**Result.** Adding the natural-immunity term (target 0.615, from
Rogawski/PROVIDE) on top of exp92's design. All 12 fits converged.

| model | best nh_logL (this exp) | best logL (exp89, no anchor) | cost | ve_ni achieved (target 0.615) | sus_after_1 |
|---|---|---|---|---|---|
| age_binned | -186.48 | -183.50 | ~3.0 | 0.34-0.40 | 0.987-1.0 |
| infnum | -208.47 | -201.52 | ~6.9 | 0.43-0.45 | 1.0 (all seeds) |

**Observations.**
- Unlike exp92's VE-only constraint, the natural-immunity term imposes a
  **real, substantial natural-history fit cost** (3-7 log-units,
  infnum worse than age_binned) — this is a genuine trade-off, not
  negligible.
- Even paying that cost, `ve_ni` only reaches ~0.34-0.45 — nowhere near
  the 0.615 target. `sus_after_1` barely moves off its 1.0 boundary
  (down to 0.987 at best, for one age_binned seed; infnum doesn't move
  at all). The natural-history data (MAL-ED's own symptomatic-IR and
  first-infection survival curves) actively resists a strong single-
  infection protection effect — confirms this is a structural tension
  in the model/data, not a search-convergence issue.
- **This finding is independent of whether PROVIDE's 61.5% is literally
  the right number for Bangladesh** — the tension is between MAL-ED's
  own age-incidence/survival shape and ANY strong single-infection
  protection in this model structure, which is why even partial pressure
  toward 0.615 costs several log-units without getting close.

**Follow-up (2026-10-14, AK's own analysis).** AK ran a direct
Andersen-Gill/Cox recurrent-events re-analysis of MAL-ED's raw Bangladesh
data (prior infection / prior diarrhea as time-varying covariates,
`frailty(id)` to address confounding-by-vulnerability), replicating
Rogawski's method on our own data rather than relying on the published
PROVIDE estimate. Restricted to Bangladesh only (an initial all-8-country
pooled version had shown a significant risk-increasing effect for prior
diarrhea, but that was confounded by between-country FOI differences):
all four model specifications (AG and frailty-adjusted, for both prior
infection and prior diarrhea) were **non-significant** (p=0.07-0.74),
with wide CIs spanning both protective and risk-increasing directions.
An age-stratified version was attempted but is uninterpretable for
Bangladesh-only data — most age-bin interaction terms show
quasi-complete separation (`beta may be infinite` warnings) or are
inestimable (NA) from sparse within-bin events.

**Conclusion:** MAL-ED-Bangladesh's own data neither confirms nor
contradicts PROVIDE's natural-immunity estimate — it's underpowered to
speak to the question at all. The model-structural tension found in this
experiment stands on its own (MAL-ED's age-incidence shape resists strong
single-infection protection, independent of any external VE/NI number),
but we have no independent MAL-ED-internal evidence that PROVIDE's 61.5%
specifically is the right or wrong target for this population. Most
likely explanation still outstanding: our model's "first infection"
(any detected infection, symptomatic or asymptomatic) is not the same
quantity as PROVIDE's "first RVD episode" (symptomatic specifically) —
a real definitional mismatch, not yet empirically resolved.

**Framing (per conversation with AK 2026-10-14):** this experiment is a
**sensitivity analysis**, not a "corrected" fit relative to exp89.
exp89 (no external anchor) remains the primary baseline for Bangladesh's
natural-history parameters.

**Next.** Move on to Bangladesh's own primary-series `take` pin against
real-world evidence (India's exp79-83 equivalent) — the VE/NI-anchor
question is set aside as unresolved but non-blocking.
