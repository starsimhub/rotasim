# dk06 — Is an age term on symptoms needed beyond infection order? (one multiplier under 6 months)

**Parent:** `dk04_india_cohort_corrected_targets`
**Theory:** symptoms depend on age beyond infection order (T02) vs the order model suffices (T03)
**Expectation:** the multiplier settles well below 1 (about 0.3–0.5); log evidence exceeds dk04's by more than 3;
p_symp_order2 falls back below p_symp_order1; maternal duration stays short.
**Refuted if:** the multiplier's 90% interval includes 1, or log evidence gains less than 1 over dk04.

**Date:** 2026-12-16, written before any run. Runs in parallel with dk04, dk05, dk07.

**Opened before its parent closed:** by Dan Klein's choice (2026-12-16), dk04–dk07 run in parallel on the same
code base, data and prior; dk06 depends on dk04 only as the comparison, not on its result.

**Reviewed before launch:** multiplier = 0 is infeasible (no cases under 6 months), a zero-width edge under the flat
prior; above 1 / max(p_symp) the cap at 1 makes the multiplier inert, so the posterior's upper tail is flat there.

## Why

The smallest test of the question in Alicia's intake: whether an age term is needed beyond the canonical
infection-number structure. dk06 is dk04 plus one parameter, so the Bayes factor answers it directly. Chains:
`../theories/T02_symptoms_depend_on_age.md`.

## Change from dk04

`symp_mult_lt6` in [0, 2]: P(symptomatic) = p_symp_order × symp_mult_lt6 under 6 months of age (capped at 1), and
p_symp_order above. Applied in the population model's incidence by age (the <6 m bin) and in the cohort model
(symptom accumulator and detection), which gains an age switch at 6 months beside the one at 12 months.

**Neutral check:** with symp_mult_lt6 = 1 the likelihood equals dk04's to within 1e-9 at 300 random points.

## What each theory predicts

| Readout | T02 | T03 |
|---|---|---|
| symp_mult_lt6 | 0.3–0.5 | ~1 |
| log evidence vs dk04 | > +3 | < +1 |
| p_symp_order2 vs p_symp_order1 | order2 < order1 | unchanged |

## Plan

4 replicates × 20,000 particles on Coiled spot (planned as 2; raised to 4 at Dan's request before any run); posterior predictive check; Bayes factors against dk04 and dk05.

## Implementation notes

Added 2026-12-16 after implementation and before any Coiled run. The lines above are unchanged.

**What changed.** dk04's folder was copied in (code, runner, `uv.lock`), and the edits below were made. Each one is
marked `dk06:` in the code.
- `model/constants.py`: `symp_mult_lt6` in [0, 2] is appended to `PARAM_NAMES`/`BOUNDS`, just before course take, so
  the fit has 10 parameters. `T_LT6_DAYS = 6 × 30.4375 = 182.625` d. `params_from_vec` also returns
  `p_symp_order_lt6 = min(1, p_symp_order × symp_mult_lt6)`.
- `model/fast.py`, phase 1: `model_predict_fast` computes incidence with an age-bin × order symptom matrix. Row
  '<6 m' uses `p_symp_order_lt6`; the other rows use `p_symp_order`. P(symptomatic) does not enter the population
  dynamics, so the force of infection and the equilibrium state do not change. The '<6 m' bin is exactly 182.625 d
  wide (`ode_model_age`), the same boundary the cohort uses.
- `model/fast.py`, phase 2: `_Prop` takes any number of regimes, with switches `T_SWITCHES = (182.625, 365.25)`.
  `step` splits a step at every switch inside it, and `run` takes blocked matrix powers only within one regime.
  `make_prop` builds the three generators: under 6 months (`p_symp_order_lt6` in both detection `pdet` and the
  symptom accumulator `IDX_CUM`, monthly asymptomatic detection), 6–11 months (`p_symp_order`, monthly), and
  12 months on (`p_symp_order`, quarterly). A step that ends exactly at a switch belongs to the earlier regime, as in
  dk04.
- `target.py` docstring; new `check_structure.py`.

**Judgment calls.**
- `cohort_grid` and `simulate_cohort_fast` keep their logic, with comments added. The grid is the reference's
  output grid, which the likelihood interpolates on. Putting a point at 6 months would change the interpolation and
  break neutrality, so `_Prop.run` crosses the switches inside the output steps instead. The dose jumps (42/70/98 d,
  all in regime 0) apply between grid segments as before, and the last segment (98 d to 26 months) crosses both
  switches.
- At `symp_mult_lt6 = 0` exactly, '<6 m' incidence is 0. The Poisson term for its 5 cases is then −∞, and the point
  is infeasible. That boundary has measure zero under the flat prior.
- The cap at 1 makes the multiplier flat (unidentified) above 1 / max p_symp_order. Keep this in mind when reading
  its upper tail.

**Checks (2026-12-16).**
- *Neutral:* 300 uniform points of dk04's 9-parameter box (seed 20261216), with `symp_mult_lt6 = 1` inserted. dk04
  and dk06 each ran in their own process. Both had 280 feasible points, with 0 feasibility flips. On the finite
  values, median |ΔlogL| was 1.1e-13 and the maximum 3.8e-12. This meets the 1e-9 written above; the task's
  tolerance was 1e-6.
- *Structural* (`uv run python check_structure.py`, 26 s, PASS): 5 feasible random points with multipliers 0.05, 0.3,
  0.6, 1.5 and 2.0; the last two hit the cap for some orders. The reference cohort RHS (`rhs_cohort`, switched to the
  under-6-month symptom probabilities before 182.625 d) was integrated with Radau (rtol 1e-12, atol 1e-14). The
  integrator restarts at 6 and 12 months and at the doses, using the reference's own dose map. Its Jacobian is
  probed from the RHS. Against `simulate_cohort_fast` on the same grid, the maximum |Δ| over all states, grid points
  and the three cohort runs (40 m unvaccinated, 26 m unvaccinated, 26 m vaccinated) was 7.7e-13, against a tolerance
  of 1e-7. In phase 1, the 6–11 m, 12–23 m, 24–35 m and 36 m+ incidences were bit-identical to the same point with
  multiplier 1. The '<6 m' ratio equals the multiplier when uncapped.
- *Smoke fit* (laptop, 64 particles, 3 sweeps, 4 processes): 7 stages, 4,601 model runs, 21 s, log evidence −282.40
  (dk04's smoke: −284.4). At 64 particles this tests mechanics only; it is not a Bayes factor.

**Before launching.** The blob path is `<container>/<kind>/<run>`, so give `launch.py` a `--run` name that dk04 has
not used (e.g. `dk06-n20000`).
