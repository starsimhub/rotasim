# Exp 71 — India: recalibrate with widened `repeat_frac` uncertainty

**Question.** exp69/70 showed a CONSTRAINED sweep can find a region where
`Q25`, `repeat_frac`, and IR-by-age are all fit well simultaneously — but
exp57's original UNCONSTRAINED MLE (same model, same real targets, 6-seed
stability check in exp58) never found it. Per AK (2026-09-28): keep
`repeat_frac` as a target (not dropped), but widen its uncertainty — both
because its real-data value (9/65=0.138) has genuine sampling noise at
n=65, and because it's plausibly ascertainment-biased (repeat infections
are milder → less likely to be symptomatically detected → the true
reinfection rate may exceed 0.138). This experiment tests whether that
alone (with NO artificial pin, a fully realistic unconstrained fit) is
enough to let the search find the good region on its own.

**Plan.**
- Widen `repeat_frac`'s effective sample size via a design-effect-style
  deflation (same convention as the UK arc's between-year deff≈2):
  `REPEAT_N_EFF = REPEAT_N / DEFF`, `REPEAT_OBS_EFF = REPEAT_OBS / DEFF`,
  keeping the point estimate (9/65) fixed but inflating its standard error.
  `DEFF=9` → SE inflates from ~0.043 to ~0.13 (roughly 3x wider) — a
  substantial loosening, chosen because exp70 showed the model needs real
  slack (achieved values 0.06-0.32 were explored) to reach the good region;
  flagged as adjustable if results still look poor.
- Everything else UNCHANGED from exp57/58: same 12-parameter ODE+cohort
  model, same real IR-by-age (3 bins) and survival-curve likelihood terms,
  same DE settings (`maxiter=60`, `popsize=15`, `tol=1e-6`), same 6 seeds
  as exp58 (`20260817, 1, 2, 3, 4, 5`) for direct comparability, same
  subprocess-per-seed pattern (exp58's documented open-file-descriptor fix).
- **Direct comparison target**: exp58's original 6-seed results (tight
  `repeat_frac`) vs. this experiment's 6-seed results (widened). Does the
  best-fit logL, achieved `Q25`, and achieved `repeat_frac` move toward
  exp70's discovered good region (`Q25`≈14-16mo, `repeat_frac`≈0.13-0.14,
  IR-by-age near-real) without needing an explicit pin?

**Success criteria.** If most/all of the 6 seeds now land near exp70's good
region unaided, that confirms the standing "Pareto tension" was
substantially a likelihood-weighting problem (fixable going forward without
further mechanism changes) — a genuinely good outcome, meaning this
becomes the new standard India ODE likelihood. If the seeds still miss it
even with this much slack, that would point back toward the search method
itself (needs multi-start/warm-start, not just a reweighted target) —
equally informative, and would mean DEFF=9 alone isn't the fix.
