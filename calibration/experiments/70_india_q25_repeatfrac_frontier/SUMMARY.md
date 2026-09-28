# Exp 70 — India: does forcing `Q25`/`repeat_frac` toward real degrade IR-by-age?

**Result — the two targets behave completely differently.** `Q25` is
essentially decoupled from IR-by-age (a much bigger correction to the
standing narrative than exp69 alone suggested); `repeat_frac` is genuinely,
mechanistically coupled to IR, and that coupling is real, not an artifact.

![IR-by-age vs. pinned Q25 (top row, note the tight y-axis ranges) vs. pinned repeat_frac (bottom row, note the much wider swings)](figures/ir_vs_pinned_targets.png)

## Sweep A — `Q25`: essentially free

| target `Q25` | achieved | `<6m` | `6-11m` | `12-23m` | `repeat_frac` |
|---|---|---|---|---|---|
| 10.0 | 11.0 | 0.396 | 1.706 | 0.609 | 0.138 |
| 12.0 | 12.0 | 0.395 | 1.711 | 0.619 | 0.129 |
| 14.0 | 14.0 | 0.396 | 1.706 | 0.609 | 0.136 |
| **15.1 (real)** | 16.0 | 0.393 | 1.701 | 0.609 | 0.132 |
| 17.0 | 18.0 | 0.396 | 1.698 | 0.623 | 0.115 |
| 19.0 | 19.0 | 0.378 | 1.726 | 0.614 | 0.111 |
| 22.0 | 22.0 | 0.396 | 1.702 | 0.611 | 0.111 |
| 26.0 | 26.0 | 0.397 | 1.700 | 0.611 | 0.096 |
| 30.0 | 30.0 | 0.405 | 1.555 | 0.572 | 0.082 |

IR-by-age stays in a razor-tight band (`<6m` 0.378-0.405, `6-11m` 1.555-1.726,
`12-23m` 0.572-0.623) across the ENTIRE range from `Q25`=10 to 26 — real
degradation only appears at the extreme endpoint (30mo). Near the real value
(14-16mo) the model achieves an excellent joint fit on everything
simultaneously, including `repeat_frac` (0.132-0.138, essentially exact) —
**confirming and extending exp69's finding that the standing "Pareto tension"
narrative for `Q25` doesn't hold up**, now across a much wider range and with
the real IR-by-age likelihood active (exp69 only checked the `<6m`/`6-11m`
pair; this checks all 3 real IR bins plus the real `repeat_frac` term at once).

**Mechanism**: `log_base_beta` declines and all three `p_symp_age_*`
parameters rise together as `Q25` increases — a coherent "lower transmission,
higher per-infection symptom probability" compensation that keeps detected
IR matched while moving the first-detection age. `sus_r2`/`sus_r3` show only
weak, noisy movement here (not the clean flatness of exp69's `<6m` sweep, but
not a strong driver either) — this axis is real but doesn't need them.

## Sweep B — `repeat_frac`: real, mechanistically distinct coupling

| target `repeat_frac` | achieved | `Q25` | `<6m` | `6-11m` | `12-23m` |
|---|---|---|---|---|---|
| 0.03 | 0.027 | 19 | 0.370 | 1.726 | 0.546 |
| 0.06 | 0.059 | 20 | 0.416 | 1.837 | 0.579 |
| 0.09 | 0.088 | 20 | 0.424 | 1.831 | 0.551 |
| **0.138 (real)** | 0.124 | 16 | 0.369 | 1.859 | 0.598 |
| 0.18 | 0.139 | 13 | 0.398 | 1.861 | 0.677 |
| 0.22 | 0.177 | 11 | 0.356 | 1.812 | 0.719 |
| 0.28 | 0.224 | 9 | 0.386 | 1.709 | 0.702 |
| 0.35 | 0.321 | 12 | 0.489 | 1.623 | 0.462 |
| 0.45 | 0.401 | 11 | 0.498 | 1.738 | 0.495 |

IR-by-age swings far more here (`<6m` 0.356-0.498, `6-11m` 1.623-1.861,
`12-23m` 0.462-0.719) than in the `Q25` sweep, and the pin itself
increasingly fails to reach its target as `repeat_frac` is pushed up (gap
grows from ~0.002 at low targets to ~0.05 at high ones) — a sign of genuine
resistance, not just insufficient penalty weight. **Near/below the real
value (0.03-0.18), IR distortion is present but modest** (mainly `12-23m`
and `6-11m` running somewhat high); **above ~0.22 it becomes severe**,
including a real reversal (`12-23m` climbs to 0.72 then crashes to 0.46 by
target 0.35).

**Mechanism**: `sus_after_1` and `sus_r2` rise sharply with `repeat_frac`
(more reinfection allowed), while `p_symp_age_6_11` and `p_symp_age_12plus`
decline sharply and cleanly (0.88→0.15 and 0.37→0.05 respectively) — fewer
of those extra reinfections are symptomatic, keeping detected IR from
over-counting them. `maternal_efficacy` also rises in step, protecting
`<6m` from the higher overall susceptibility. **This is a real, coherent,
structural trade-off** — unlike `Q25`'s free ride, pushing `repeat_frac` up
requires reallocating the whole susceptibility/symptom structure, and that
reallocation has real, visible IR costs.

## Refines exp69's parameter-attribution claim

exp69 found `sus_r2`/`sus_r3` completely flat/uninvolved and concluded they
were a separate, unrelated ridge. **That conclusion was correct for the axis
exp69 tested (`<6m` vs. `6-11m`) but should not be read as universal**:
`sus_r2` (less cleanly `sus_r3`) moves substantially with `repeat_frac`
here, which makes complete mechanistic sense — these parameters directly
govern order-2/3+ susceptibility, exactly what `repeat_frac` measures. The
corrected picture: `sus_r2`/`sus_r3` are irrelevant to the young-age
IR-shape tension, but ARE part of the (separate) `repeat_frac` tension —
two different axes, each with its own real drivers, not one parameter set
that's simply "unidentified" everywhere.

## Bottom line for AK's recalibration question

`Q25` can very likely be recovered in a real recalibration without cost —
the region exists, it's wide, and it doesn't require exotic parameter
values. `repeat_frac` is the one that needs care: forcing it too hard past
the low-moderate range it wants to sit in does buy real, mechanistically
coherent damage to IR-by-age, concentrated in `12-23m`. Combined with the
standing ascertainment-bias concern (repeat infections are plausibly
under-detected because they're milder, so the real 0.138 may itself be a
downward-biased target) — the practical recommendation is to loosen
`repeat_frac`'s likelihood weight/uncertainty rather than chase the point
value 0.138 hard, and to prioritize confirming an unconstrained search can
find the good `Q25` region before trusting a full recalibration's result.

## Caveats

- Single seed per grid point throughout (matches exp57/58/69's standing
  convention) — the noisier parameters (`sus_r3`, `titer_gsd`) shouldn't be
  read at exact point values, though the two headline patterns (Q25's
  flatness; repeat_frac's clean symptom-probability mechanism) are visible
  consistently across many independent points, not one-off.
- Hit and fixed the exact open-file-descriptor bug exp58 already documented
  (looping `differential_evolution(workers=N)` calls in one long-lived
  process) — same failure threshold (4th call). Fixed via subprocess-per-
  point (`run_one_point.py`), the same pattern exp58 used. Also fixed a
  real module-name collision (`run.py` importing another file also named
  `run.py` via a bare `import run`, colliding with the outer script's own
  module identity) via `importlib` with an explicit distinct module name —
  worth remembering for any future script that both is named `run.py` and
  imports another experiment's `run.py`.
- Ran on zebra (`DE_WORKERS=140`, machine was idle both times after the
  fixes) — first `differential_evolution(workers=-1)` local test on this
  machine (before subprocess-per-point) hung identically to exp63's
  documented threaded-BLAS+fork() issue; already-set single-threaded BLAS
  env vars did not by themselves prevent the separate open-file-descriptor
  issue this experiment hit.

## Next

- Per AK: before recalibrating, test whether an UNCONSTRAINED multi-seed or
  warm-started search can find the good `Q25`≈14-16mo region unaided — if
  not, fix the search method (seeding/restarts) before trusting a real
  recalibration's result.
- Reconsider `repeat_frac`'s target uncertainty (wider sigma or an explicit
  ascertainment correction for symptom-dependent detection) rather than
  treating 0.138 as a hard point target.
- Check whether `infnum` (which has an order-dependent symptom term
  `age_binned` lacks) does better specifically on `repeat_frac` for India —
  a more surgical fix than re-running the same structure harder.
