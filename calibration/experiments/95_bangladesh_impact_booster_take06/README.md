# Exp 95 — Bangladesh: re-simulate population-impact + booster under exp94's take=0.6 ridge

**Question.** exp94 revised Bangladesh's primary-series `take` pin from
the borrowed-from-India 0.74 down to 0.6 (direct Bangladesh seroconversion
evidence) and found a real but modest ridge shift (age_binned's `sus_r2`
moves down, `sus_r3` and infnum essentially unchanged, substantial
overlap with the old take=0.74 ridge either way). This experiment checks
whether that modest shift changes exp90's population-impact sweep or
exp91's booster-dose conclusions — completing the Bangladesh arc (India's
exp87 equivalent: re-simulate under the final, revised ridge).

**Plan.** Byte-for-byte reuse of exp90's `ode_model_age_vax.py` and
exp91's `ode_model_age_booster.py` mechanisms and sweep grids, only
swapping the ridge source from exp89's `seed_runs_*.jsonl` (unconstrained
natural-history-only, take=0.74-fit-agnostic) to exp94's
`seed_runs_*.jsonl` (VE-constrained, take=0.6 fixed). Both models
(age_binned, infnum), same grids: population-impact take sweep
0.40-0.98 x coverage 0.40/0.664/0.85 x FOI x1.0/0.85/0.7; booster primary
take {0.40,0.50,0.60} x booster take 0.75-0.95 x timing 6mo/9mo x
coverage 0.40/0.664/0.85.

**Success criteria.** Does exp90's "75% population-impact ceiling
essentially unreachable" finding survive under exp94's ridge (expected:
yes, given the substantial overlap in sus_r3 specifically, which is what
exp90/63 found population-impact VE actually depends on)? Does exp91's
booster increment (~22-27pt at the best-case corner) change meaningfully?
If both findings survive essentially unchanged, this closes the
Bangladesh arc with a final, internally-consistent ridge (natural
history + corrected likelihood + Bangladesh-specific take evidence) and
its downstream population-impact/booster numbers.
