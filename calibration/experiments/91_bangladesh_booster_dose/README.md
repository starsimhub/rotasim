# Exp 91 — Bangladesh: 4th-dose booster on top of the primary series (both models)

**Question.** Last missing foundational piece for recreating India's full
arc for Bangladesh — India's exp68 equivalent. Builds the booster
mechanism (independent of primary-series completion — exp68's one
flagged simplifying assumption, dose-history-blind by design) for
Bangladesh, using exp89's corrected natural-history ridge (not exp64/65's
original, mis-specified-likelihood fits) for both models, not selecting
one, per AK's standing instruction for this arc.

**Design — reuses exp68's mechanism and grid unchanged, changing only the
ridge source and demographics:**
- `ode_model_age_booster.py` copied byte-for-byte from India's exp68/81
  (no site-specific constants inside — birth/death/coverage/schedule all
  passed in at call time).
- Demographics: `birth_rate_per_1000=19, death_rate_per_1000=6`
  (Bangladesh), replacing India's 16/7.
- Ridge: exp89's corrected `seed_runs_age_binned.jsonl` /
  `seed_runs_infnum.jsonl` (NOT exp64/65 — those are superseded per
  exp89/90).
- Same grid as India's exp68/80/81: primary-series `take` ∈
  {0.40, 0.50, 0.60} (India's original "realistic range" convention —
  Bangladesh hasn't yet gone through its own take-pin-revision arc, so
  this is a placeholder pending that step, not a Bangladesh-specific
  estimate), booster `take` 0.75-0.95, timing 6mo/9mo, coverage
  0.40/0.664/0.85 (India's schedule/coverage, reused per AK's standing
  instruction — Bangladesh has no real-world coverage data yet).

**Success criteria.** Given exp90 found Bangladesh's population-impact
ceiling is much harder to reach than India's even with a vastly improved
primary series alone, does adding a booster meaningfully change that
picture — can the booster's incremental impact push population VE
materially closer to (or past) 75% where the primary series alone
couldn't, or does the same high-`sus_r3`-floor mechanism that caps
primary-series impact cap the booster too (since it works through the
identical order-advancing pathway, confirmed in conversation — no
separate "booster protection level" parameter exists in this model)?
