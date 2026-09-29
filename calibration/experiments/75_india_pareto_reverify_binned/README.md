# Exp 75 — India: re-verify the Pareto tension findings under the corrected (visit-binned) likelihood

**Question.** exp69 ("no `<6m`/`6-11m` tension") and exp70 Sweep B ("real
`repeat_frac`/IR tension above ~0.22") were both run using the OLD,
mis-specified survival likelihood (1-month bins for every detected event,
regardless of age — the bug exp74 fixed). exp74's fix meaningfully changed
the best-fit landscape (`Q25` moved from ~20-21mo to ~17-19mo). Since AK is
treating exp74 as the final natural-history model, both Pareto-tension
findings need re-verification against the CORRECTED likelihood before being
trusted — carrying forward conclusions from a different likelihood
specification is exactly the mistake exp70 Sweep A already made once.

**Plan.** Two sweeps, same 12-parameter ODE+cohort model and DE settings as
exp69/70, but with exp74's visit-binned survival likelihood (quarterly
bins after 12mo, continuous interpolation) as the "real, kept" term
throughout — not the old 1-month-everywhere version.

- **Sweep A (`<6m`-pin, re-verifies exp69):** same 9 grid targets
  (0.10, 0.20, 0.30, 0.396, 0.50, 0.65, 0.80, 1.00, 1.30). Replace the
  `<6m` Poisson term with a pin; keep real `6-11m`/`12-23m` Poisson, real
  `repeat_frac`, and the CORRECTED survival likelihood.
- **Sweep B (`repeat_frac`-pin, re-verifies exp70 Sweep B):** same 9 grid
  targets (0.03, 0.06, 0.09, 0.138, 0.18, 0.22, 0.28, 0.35, 0.45). Replace
  the `repeat_frac` term with a pin; keep real IR-by-age (3 bins) and the
  CORRECTED survival likelihood.
- Subprocess-per-point from the start this time (exp69's file-descriptor
  bug is now a known, avoidable failure mode — no need to rediscover it).
- Same parameter-attribution tracking as exp69/70 (all 12 params vs. grid
  position), to check whether `sus_r2`/`sus_r3`'s established
  non-involvement in the `<6m` axis and involvement in the `repeat_frac`
  axis also survive the likelihood correction.

**Success criteria.** Confirms or corrects each of exp69's and exp70
Sweep B's specific conclusions under the model now being treated as final.
Either outcome is useful: confirmation means the earlier qualitative
findings can be trusted going forward without an asterisk; a change means
catching a second instance of the same likelihood-version mistake before
it propagates into decision-facing conclusions.
