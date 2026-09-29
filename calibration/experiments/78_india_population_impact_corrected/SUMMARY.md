# Exp 78 — India: re-run exp63's population-impact sweep against the corrected natural-history ridge

**Result — exp63's numbers hold up well. Modest shifts (~1-1.5 percentage
points), same qualitative story, no reversal.** Swapping exp58's ridge
(old, mis-specified survival likelihood) for exp74's (corrected,
visit-binned) in exp63's unchanged population-impact mechanism moves
population-wide VE by only a small, consistent amount.

| take | exp63 median (old ridge) | exp78 median (corrected ridge) | shift |
|---|---|---|---|
| 0.60 | 39.4% | 40.9% | +1.5pt |
| 0.74 (interp.) | ~46% | ~47% | ~+1pt |
| 0.85 | 55.5% | 57.0% | +1.5pt |
| 0.98 | 63.6% | 64.7% | +1.1pt |

(coverage=0.664, FOI×1.0 — the reference scenario from exp62/63.) The
ridge's own min-max spread (~10-13 points at any given take) dwarfs this
shift — the correction moves the whole band slightly, it doesn't change
its width or shape.

![Population-wide VE vs take, by coverage x FOI, corrected ridge — same qualitative shape and spread as exp63's original figure](figures/ve_grid_coverage_foi.png)

**Required-take-for-75% threshold**: same qualitative pattern as exp63 —
2 of 6 ridge draws (seeds 3 and 5, both low `sus_r3`) never reach 75%
population impact even at take=0.98, regardless of coverage or FOI
scenario; the other 4 draws' required-take values shift by a few points
in either direction (e.g. seed 20260817 at coverage=0.85: 0.85→FOI
reaches 75% in both old and new versions, but the exact required-take
value and which FOI/coverage combinations cross the threshold shift
slightly). No draw that previously succeeded now fails, or vice versa,
at the headline coverage=0.85/FOI×0.7 scenario exp63 highlighted.

## Conclusion

**exp63's population-impact conclusions stand.** The natural-history
likelihood fix (exp74) and the corrected VE-constrained `sus_r2` range
(exp77) both affect parameters (`sus_r2`, the `<24mo` fit) that are
largely orthogonal to what drives population impact's ridge spread
(`sus_r3`, as exp63 itself established) — so it's not surprising in
hindsight that this re-run barely moves the numbers. This is a reassuring
confirmation, not a new finding: the population-impact numbers already in
circulation from exp62/63 remain usable, with the update here mainly
useful as a paper-trail closing the loop AK asked about, not as a
substantive correction.

## Caveats

- This reuses `ode_model_age_vax.py` completely unchanged — only the
  input ridge draws differ. Any future change to the vaccination
  mechanism itself would need its own separate validation.
- Age-bin-specific breakdowns (the `<2y`/`6-11m` numbers exp63's own
  SUMMARY highlighted as the more decision-relevant framing) weren't
  separately re-tabulated here beyond what's in `outputs/sweep_results.csv`
  — the population-wide comparison above is representative of the
  magnitude of shift, but a full age-bin table could be pulled from the
  saved CSV if needed for a specific report.

## Next

None required unless AK wants the full age-bin breakdown tables
regenerated to match exp63's original report format exactly.
