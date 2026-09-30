# Exp 80 — India: re-run exp68's booster-dose analysis against the corrected natural-history ridge

**Question.** exp68 (4th sequential booster dose, timing 6mo/9mo x
primary-series take 0.40/0.50/0.60 x booster take 0.75-0.95 x coverage
0.40/0.664/0.85) drew its 6 ridge draws from exp58's `seed_runs.jsonl` —
the same stale (pre-exp74-fix) ridge exp63 used. Per AK: repeat the
booster analysis on the current fitted model before using it alongside
exp79's updated-primary-series numbers.

**Plan.** Byte-for-byte reuse of exp68's mechanism
(`ode_model_age_booster.py`, unchanged), grid, and figures — the only
change is the ridge source (exp74's `seed_runs.jsonl` instead of exp58's).

**Success criteria.** Direct comparison against exp68's original
booster-incremental-impact numbers: does the corrected ridge change the
"how much does the booster add on top of the primary series" conclusion,
or does it hold up the way exp78's population-impact re-run did?
