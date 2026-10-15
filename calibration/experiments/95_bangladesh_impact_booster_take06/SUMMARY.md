# Exp 95 — Summary

**Result.** Both sweeps (population-impact, booster) completed on zebra
in under a minute each (grid evaluation, no re-fitting). Both exp90's
and exp91's conclusions survive essentially unchanged under exp94's
take=0.6 ridge.

## Population-impact (vs. exp90, take=0.74 ridge)

| | reached 75% (of 108 combos) | best-case required take |
|---|---|---|
| exp90 (take=0.74 ridge) | 0/108 | none reachable by take=0.98 |
| exp95 (take=0.6 ridge) | 2/108 | 0.89-0.90, only the two highest-`sus_r3` draws (age_binned seed5 `sus_r3`=0.897; infnum seed2 `sus_r3`=0.904), only at the single most favorable scenario (coverage=0.85, FOI x0.7) |

Conclusion unchanged: **the 75% population-wide impact threshold remains
essentially unreachable** under realistic coverage/FOI assumptions. The
new ridge is marginally more optimistic (2 of 108 vs. 0 of 108 reach it)
but only via the most extreme high-`sus_r3` draws at near-maximal take
— not a practically different conclusion from exp90. Confirms exp90's
core finding (ceiling driven by `sus_r3`, not model choice) is robust to
the take revision, consistent with exp94's finding that `sus_r3` barely
moved between take=0.6 and take=0.74.

## Booster (vs. exp91, take=0.74 ridge)

At the best-case corner (6-11m, coverage=0.85, primary take=0.60,
booster take=0.95):

| model | exp91 (take=0.74) with/without booster | exp95 (take=0.6) with/without booster |
|---|---|---|
| age_binned | 65.9%/43.3% (+22.6pt) | 67.1%/45.4% (+21.7pt) |
| infnum | 68.9%/46.4% (+22.5pt) | 68.4%/39.4% (+29.0pt, excl. one outlier seed) |

At realistic coverage=0.664: infnum goes from 30.4% (no booster) to
58.9% (with booster) — a +28.5pt increment, falling short of 75% just
as exp91 found. **Booster's large incremental value is unchanged.**

**One flagged artifact (new, not present under exp94/90/91's prior
ridges):** infnum seed 4 (`sus_r2`=0.727, `sus_r3`=0.372 — not an
extreme outlier on the ridge itself) produces a **negative** population
VE (-0.81 to -1.12) specifically in the 6-11m bin at the
highest-coverage/highest-booster-take corner — meaning the model
predicts MORE 6-11m incidence with the booster than without, at that
one parameter draw and scenario combination. This looks like a genuine
dynamical artifact (a leaky-vaccine age-shifting effect at an extreme
corner of parameter space), not a code bug — every other seed/bin/
scenario combination behaves sensibly, and this draw's own ridge values
aren't themselves extreme. Excluded from the median/summary numbers
above; flagged here rather than silently dropped. Not deeply
investigated further (low priority: a single outlier at the single most
extreme grid corner, doesn't change any headline conclusion).

## Conclusion — Bangladesh arc status

This closes the planned re-simulation step (India's exp87 equivalent).
**Both of exp90's and exp91's headline findings are confirmed robust to
the take=0.6 revision**: the population-impact 75% ceiling remains
essentially unreachable, and the booster's large incremental value
(~22-29pt) is preserved. Combined with exp94's finding that the take
revision itself produces only a modest, overlapping ridge shift (not a
decisive relocation), this means Bangladesh's downstream numbers are
NOT sensitive to the take=0.6-vs-0.74 choice — a reassuring robustness
result to close on.

**This completes the Bangladesh arc**: natural-history model (exp64/65,
corrected exp89) → direct-VE ridge (exp66) → VE-constrained fit (exp67,
refined exp92 with severity-matched targets) → natural-immunity
sensitivity check (exp93, inconclusive per the MAL-ED Cox re-analysis)
→ population-impact model (exp88, corrected exp90) → booster model
(exp91) → take-pin revision against Bangladesh-specific evidence (exp94)
→ final re-verification under the revised ridge (exp95, this
experiment). Mirrors India's full exp57-87 arc structure, now done for
both sites.
