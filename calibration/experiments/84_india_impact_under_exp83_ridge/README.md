# Exp 84 — India: booster/primary-series impact under exp83's VE-constrained ridge

**Question.** exp81's booster/primary-series impact projections used
exp74's raw unconstrained natural-history ridge. exp83 found a
VE-constrained ridge (AK's own tight TN estimate, take=0.6, 6-23m) that
lands in a materially different `sus_r2`/`sus_r3` region. Per AK: forward-
simulate booster and primary-series impact under exp83's fitted ridge
instead, to see how much the impact numbers move.

**Plan.** Byte-for-byte reuse of exp81a's booster mechanism
(`ode_model_age_booster.py`, unchanged) and exp78/81b's primary-series-only
mechanism, with the 6 ridge draws swapped from exp74's `seed_runs.jsonl`
to exp83's. Primary-series `take` fixed at 0.6 (matching exp83's fit
assumption) for the booster grid; booster `take` swept 0.75-0.95, timing
6mo/9mo, coverage 0.40/0.664/0.85 — same grid as exp81a.

**Success criteria.** Direct comparison against exp81's take=0.6 numbers:
does exp83's tighter, differently-located ridge meaningfully shift the
booster incremental-impact or total-VE conclusions, or do they hold up
the same way exp78/80's corrected-ridge re-verifications did?
