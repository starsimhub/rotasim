# Exp 87 — India: booster/primary-series impact under exp85's Nair-constrained ridge

**Question.** exp84 forward-simulated booster/primary-series impact under
exp83's VE-constrained ridge (AK's own TN estimate). Per AK: do the same
under exp85's ridge (Nair's estimate, matched `take=0.6`/6-23m settings)
to directly test the hypothesis that Nair's ridge predicts higher booster
VE — since the booster acts through the same order-advancing mechanism as
natural infection/primary doses, and Nair's fit implies stronger
per-exposure protection (lower `sus_r2`) than AK's TN-constrained fit.

**Plan.** Byte-for-byte reuse of exp84's mechanism and grid (same
`ode_model_age_booster.py`, `take=0.6` fixed, booster take 0.75-0.95,
timing 6mo/9mo, coverage 0.40/0.664/0.85) — the ONLY change is the ridge
source: exp85's `seed_runs.jsonl` instead of exp83's.

**Success criteria.** Direct comparison against exp84: does Nair's ridge
predict higher total VE (with and without the booster), and if so, is the
gap concentrated in the booster's own incremental contribution or spread
uniformly across primary-series and booster doses alike?
