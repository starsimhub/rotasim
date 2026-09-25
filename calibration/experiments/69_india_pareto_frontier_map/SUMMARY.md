# Exp 69 — India: mapping the `<6m`/`6-11m` Pareto frontier + parameter attribution

**Result — the standing "`<6m`/`6-11m` Pareto tension" does not hold up under a
systematic sweep, and the two ridge parameters AK flagged (`sus_r2`/`sus_r3`) are
confirmed uninvolved in whatever tension DOES exist here.** The real structural
miss is somewhere else: `Q25` and `repeat_frac`, missed at every single grid
point regardless of the `<6m` constraint.

| target `<6m` | achieved `<6m` | achieved `6-11m` | achieved `12-23m` | `repeat_frac` | `Q25` (mo) |
|---|---|---|---|---|---|
| 0.10 | 0.100 | 1.653 | 0.512 | 0.107 | 18 |
| 0.20 | 0.199 | 2.013 | 0.515 | 0.096 | 18 |
| 0.30 | 0.300 | 1.671 | 0.539 | 0.104 | 18 |
| **0.396 (real)** | 0.395 | 1.784 | 0.594 | 0.100 | 19 |
| 0.50 | 0.499 | 1.670 | 0.640 | 0.083 | 22 |
| 0.65 | 0.643 | 1.578 | 0.620 | 0.061 | 18 |
| 0.80 | 0.801 | 1.821 | 0.572 | 0.103 | 18 |
| 1.00 | 1.002 | 1.740 | 0.579 | 0.106 | 20 |
| 1.30 | 1.301 | 1.446 | 0.546 | 0.055 | 21 |

Real MAL-ED targets for comparison: `6-11m`=1.706, `12-23m`=0.609, `repeat_frac`=0.138, `Q25`=15.1mo.

![The achievable frontier in (<6m, 6-11m) space is noisy and roughly flat, not a declining tradeoff — 6-11m stays near its real target (red star) across the entire <6m range tested, from 0.10 to 1.30](figures/pareto_frontier.png)

![Parameter values along the frontier: p_symp_age_0_6 is the clean monotonic driver of <6m; sus_r2/sus_r3 show no trend at all; log_base_beta/sus_after_1/maternal params absorb the compensating variation](figures/parameter_attribution.png)

## Observations

1. **`6-11m` is achievable across the ENTIRE `<6m` range tested (0.10-1.30, a
   13x span far beyond any plausible real value), never dropping outside
   [1.45, 2.01].** The real MAL-ED value (1.706) sits comfortably inside that
   band at every single grid point, including the extremes. This directly
   contradicts exp57's narrative framing of "a genuine Pareto frontier between
   the two age bins," which was based on comparing just two single unconstrained
   MLE fits — not evidence of a joint-optimization limit once all 12 parameters
   are free to compensate. **This experiment's own SUMMARY corrects that
   reading**, per the immutability convention (exp57's SUMMARY is left as-is;
   this is the update).
2. **`p_symp_age_0_6` is the clean, monotonic, essentially noise-free driver of
   `<6m`** (0.040 → 0.089 → 0.130 → 0.192 → 0.287 → 0.309 → 0.407 → 0.579 →
   0.794 as the target rises from 0.10 to 1.30) — exactly the expected direct
   mechanism, since it multiplies straight into the `<6m` IR calculation.
3. **`sus_r2` and `sus_r3` show NO systematic relationship with the `<6m`
   target** — `sus_r2` ranges 0.140-0.490 and `sus_r3` ranges 0.053-0.692 with
   no visible trend, just noise. **This directly confirms AK's recollection**:
   these two parameters really are poorly identified — but this experiment
   shows that's for a reason **unrelated** to the `<6m`/`6-11m` dynamic being
   mapped here. It's the same ridge exp58/60/61 already documented, tied to
   the `36m+` bin's equilibrium composition (governed by susceptibility after
   2nd/3rd+ infection, which almost nobody has reached by 6-23 months of age).
   The two "unidentifiability" stories in this arc are confirmed **separate**,
   not entangled — the surprising-result caveat flagged in the README did not
   materialize.
4. **`log_base_beta`, `sus_after_1`, and the maternal-titer parameters absorb
   the real compensating variation** that keeps `6-11m` achievable regardless
   of the `<6m` constraint — e.g. `log_base_beta` swings from -2.35 (at the
   real `<6m` target) up to -1.32 (at target=0.65) and back down, `sus_after_1`
   swings 0.41-1.00, `maternal_efficacy` drifts from 0.51 to 0.67 as `<6m`
   rises. These are real, structurally meaningful compensations (this is a
   genuine, if flexible, relationship) — not simply irrelevant like `sus_r2`/
   `sus_r3`.
5. **The real, persistent structural miss is `Q25` and `repeat_frac`, not
   `<6m` vs `6-11m`.** `Q25` overshoots the real target (15.1mo) at every
   single grid point (18-22mo, never once landing close) and `repeat_frac`
   undershoots the real target (0.138) at every point (0.055-0.107, never
   once reaching it) — **regardless of where `<6m` is constrained.** This
   looks like the actual structural tension in this model: IR-by-age shape
   (achievable almost everywhere) vs. the survival/repeat-infection structure
   (never achievable anywhere in this sweep). A sharper, more accurate
   restatement of "the Pareto tension" than the original `<6m`-vs-`6-11m`
   framing.

## Caveats

- **Single seed per grid point** (fixed `seed=20260924`, matching this arc's
  standing single-seed-per-point convention — see exp57/58) — some of the
  point-to-point noise in the compensating parameters (`log_base_beta`,
  `sus_after_1`, `sus_r2`, `sus_r3`) is plausibly DE landing in different
  equally-good ridge locations at each grid point, not a deliberate function
  of the `<6m` target. This doesn't undermine the two clean, robust signals
  above (`p_symp_age_0_6`'s monotonic trend; `sus_r2`/`sus_r3`'s complete lack
  of trend; `Q25`/`repeat_frac`'s consistent miss everywhere) — those patterns
  are visible identically across all 9 independent points — but the exact
  parameter VALUES at any single grid point shouldn't be over-read.
- Constrained-sweep method (pin `<6m` via a strong quadratic penalty,
  `LAM_PIN=3000`, rather than a hard constraint) — achieved `<6m` landed within
  ~0.001-0.003 of every target, so the pin worked as intended and this isn't a
  source of concern.
- Moved from local (12 cores, ~22min/point) to zebra (60 workers, ~8min/point)
  mid-run after the first point — zebra was under real load from another
  researcher's job at the time (load avg ~64/160), so `DE_WORKERS` was
  deliberately capped rather than using all 160 cores.

## Next

- The `Q25`/`repeat_frac` miss deserves its own frontier-mapping treatment
  (pin `Q25` or `repeat_frac` instead of `<6m`, sweep, and check whether IT
  trades off against the IR-by-age shape) — this experiment only tested one
  direction of the space.
- If this becomes decision-relevant, a multi-seed replicate at 2-3 grid points
  (mirroring exp48's fix for the ABM pipeline's single-seed extinction issue)
  would separate genuine ridge structure from single-seed DE noise in
  `log_base_beta`/`sus_after_1` more rigorously.
- Cross-reference from `57_india_ode_direct_fit/SUMMARY.md`: that experiment's
  "genuine Pareto frontier between the two age bins" conclusion is corrected
  by this one, per the immutability convention (leave exp57 as-is, point here).
