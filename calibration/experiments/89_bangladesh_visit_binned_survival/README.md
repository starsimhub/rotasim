# Exp 89 — Bangladesh: visit-binned survival likelihood (both models) — India's exp74 equivalent

**Question.** Checking exp88's "Bangladesh's 75% population-impact
ceiling is essentially unreachable" finding, AK asked how certain we are
in the underlying natural-history fit before trusting it. Direct check of
`experiments/64_bangladesh_age_binned_ode/run_one_seed.py` and
`65_bangladesh_infnum_ode/run_one_seed.py` found both still use the OLD,
pre-correction survival likelihood — flat 1-month bins for first-infection
censoring ages all the way to 35 months (`S[floor(a)] - S[floor(a)+1]`,
`S[ceil(a)]`) — exactly the mis-specification India's exp74 found and
fixed (MAL-ED's real stool-collection protocol is monthly through 12
months, then quarterly; scoring a quarterly-resolution event against a
1-month bin over-penalizes the model). That correction was never carried
over to Bangladesh when exp64/65 were built (a straight port of exp57/58,
before exp74 existed). This experiment is that port.

**Design — reuses exp74's exact correction, applied to BOTH Bangladesh
models (not selecting one, per AK's standing instruction for this arc):**
- `bin_edges_for_age(a)`: monthly bins for `a<12`, quarterly
  (`[12,15), [15,18), ...`) for `a>=12` — identical function, copied
  verbatim from exp74.
- Survival term evaluated via continuous interpolation against the raw
  `(age_m, p0)` cohort-ODE solution (not the coarse monthly `GRID` snap
  exp64/65 currently use) — same precision fix exp74 made.
- IR-by-age and `repeat_frac` terms UNCHANGED for both models (exp74 found
  no bug there either).
- Bangladesh's two models need separate worker scripts (age_binned's
  age-keyed `p_symp`, infnum's order-keyed `p_symp`) since the symptom
  model differs — both get the identical survival-likelihood fix, nothing
  else changes from exp64/65.
- Same 6 seeds, same `differential_evolution` settings, same
  subprocess-per-seed pattern as exp64/65/exp74.
- **Runs on zebra** (per AK's standing direction for heavy compute) — a
  12-seed-fit job (6 per model) is the same class of job as India's
  exp82/83/85 (hours locally, minutes on zebra).

**Success criteria.** Does the correction narrow `sus_r3`'s range the way
it's worth checking for (even though it didn't narrow `sus_r3` much for
India specifically — exp74/77 found the correction mainly helped `Q25`/
`repeat_frac` fit and `sus_r2`, not `sus_r3`)? More importantly: does
Bangladesh's extreme `sus_r2`≈1 / high-`sus_r3` ridge persist under the
corrected likelihood, or was some of it an artifact of the
mis-specification? If it persists, that's a real update toward trusting
exp88's "ceiling is hard to reach" finding as genuine biology rather than
a fit artifact. If it moves substantially, exp88 needs to be re-run on the
corrected ridge before its finding is trusted.
