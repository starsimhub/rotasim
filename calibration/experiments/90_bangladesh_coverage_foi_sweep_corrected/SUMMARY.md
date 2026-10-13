# Exp 90 — Bangladesh: population impact vs take, corrected ridge (exp88 re-verification)

**Result.** exp88's finding survives the likelihood correction — and comes
back even more decisive. Under exp89's corrected natural-history ridge,
**the 75% population-impact-VE threshold is never reached by ANY seed, in
ANY (coverage, FOI) combination, for EITHER model** — not even take=0.98
at the single most favorable scenario tested (FOI×0.7, coverage=0.85),
which under the OLD ridge (exp88) had 1 of 6 seeds just barely cross it.

| | exp88 (old ridge) | exp90 (corrected ridge) |
|---|---|---|
| Seeds reaching 75% (any scenario, either model) | 1 of 6 (FOI×0.7, coverage=0.85 only) | **0 of 6, anywhere** |
| Best-case population VE at take=0.98 (FOI×0.7, coverage=0.85) | ~75-80% (one outlier seed) | **~65-71%** (both models, tightly clustered) |

![Population-wide VE vs take, corrected ridge, both models](figures/ve_grid_coverage_foi.png)

The ridge spread is visibly much tighter than exp88's figure (no wide
outlier seed diverging from the pack) — consistent with exp89's finding
that the correction narrowed `sus_r3`'s range substantially. A tighter
ridge that still tops out below 75% is a STRONGER form of the original
finding, not a weaker one: it's no longer "mostly unreachable, with one
lucky seed crossing it" — it's "unreachable across the entire plausible
range," for both natural-history structures.

## Observations

1. **This resolves the question exp89 flagged as open**: the corrected
   likelihood narrowed the ridge but did NOT change the qualitative
   population-impact conclusion. Bangladesh's vaccine-reachable ceiling
   under India's borrowed schedule/coverage assumptions is genuinely lower
   than India's, not an artifact of the original mis-specified likelihood.
2. Both models now agree even more closely than exp88 showed (tighter
   inter-model gap, consistent with both models' ridges narrowing under
   the correction).
3. This is now the version of the Bangladesh population-impact finding to
   cite going forward — supersedes exp88's numbers (exp88 itself stays as
   a valid record of what the uncorrected likelihood implied, useful for
   the before/after comparison, but not the current best estimate).

## Next

With the foundational natural-history (exp89) and population-impact
(exp90) pieces now on solid footing, the next foundational piece before
repeating India's take-pin-revision/VE-refit/dose-independence arc is
still the Bangladesh booster model (India's exp68 equivalent) — not yet
built.
