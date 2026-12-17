# dk07 — Alicia's age-binned symptom model on the corrected targets, with comparable evidence

**Parent:** `dk04_india_cohort_corrected_targets`
**Theory:** symptoms depend on age, not infection order (T02, in Alicia's form) vs the order model suffices (T03)
**Expectation:** the age-binned model beats dk04 on log evidence, by an amount near her ~9 log-likelihood units in
India (exp59), and lands close to dk05 and dk06.
**Refuted if:** its log evidence is below dk04's.

**Date:** 2026-12-16, written before any run. Runs in parallel with dk04, dk05, dk06.

**Opened before its parent closed:** by Dan Klein's choice (2026-12-16), dk04–dk07 run in parallel on the same
code base, data and prior; dk07 depends on dk04 only as the comparison, not on its result.

## Why

Alicia's age-binned structure beat the infection-order structure by about 9 log-likelihood units in India and 18 in
Bangladesh, from point fits on ODE versions (exp59, exp89, exp122). This gives the comparison as a Bayes factor from
converged posteriors on the corrected targets, against dk04–dk06.

## Change from dk04

P(symptomatic) depends on age band only, not infection order: `p_symp_lt6`, `p_symp_6_11`, `p_symp_12plus` in [0, 1]
replace p_symp_order1–3 (same parameter count). Age bands as in Alicia's age_binned worker (check her exp57/59 code
for the exact bands and apply them identically). Applied in the population model's incidence by age and in the cohort
model (symptom accumulator and detection), with age switches at 6 and 12 months.

**Check:** at p_symp_lt6 = p_symp_6_11 = p_symp_12plus = p and p_symp_order1–3 = p in dk04, the likelihoods are equal
to within 1e-9 at 300 random points.

## Plan

4 replicates × 20,000 particles on Coiled spot (planned as 2; raised to 4 at Dan's request before results:
replicates 1–2 as run `dk07-n20k`, 3–4 as `dk07-n20k-r23`); posterior predictive check; Bayes factors against dk04–dk06.

## Implementation notes

Written 2026-12-16, after implementation and checks, before any Coiled run. The sections above are unchanged.

**Alicia's age_binned definition** (read in `../../experiments/`, not edited):
- Bands: `age_m < 6` → `<6m`, `6 <= age_m < 12` → `6-11m`, `age_m >= 12` → `12plus`, with `age_m = t / 30.4375`
  (`p_symp_of_age_months` in `57_india_ode_direct_fit/cohort_model.py`; identical in
  `89_.../cohort_model_age_binned.py`, `94_.../cohort_model_age_binned.py`,
  `102_.../cohort_india_maternal.py` and `102_.../cohort_bd_age_binned_maternal.py`). Her parameters are
  `p_symp_age_0_6`, `p_symp_age_6_11`, `p_symp_age_12plus` on [0, 1] (`57_.../run.py`, `94_.../run_one_seed_age_binned.py`).
  The bands match the pre-registered <6 m / 6–11 m / 12 m+, so no change was needed.
- Every infection, whatever its order, takes the band probability for the age at which it happens: one `ps_age`
  per time step, applied to the summed new infections of all orders (`rhs_cohort` in `102_.../cohort_india_maternal.py`).
- Population model (phase 1): each age bin's incidence, summed over orders, times its band's probability times
  `DET_SYMP`: `<6m` → `<6m`, `6-11m` → `6-11m`, `12-23m` and `24-35m` → `12plus` (`57_.../run.py`,
  `model_predict`; same in `94_.../run_one_seed_age_binned.py`).
- Cohort model (phase 2): `pdet = ps_age * DET_SYMP + (1 - ps_age) * det_asymp(age)` moves new infections into the
  detected-count layers, and the symptomatic accumulator grows at `new_inf_total * ps_age * DET_SYMP`
  (`102_.../cohort_india_maternal.py`, the India age_binned cohort with maternal-vaccination tracks; exp94's
  `cohort_model_age_binned.py` is the same without those tracks).

**What changed from dk04** (edits marked `dk07:`):
- `model/constants.py`: `p_symp_lt6`, `p_symp_6_11`, `p_symp_12plus` (each [0, 1]) replace `p_symp_order1–3`, in the
  same slots; `course_take` stays last. `params_from_vec` returns the three band probabilities.
- `model/fast.py`, phase 1: the incidence of population bin a uses band `BIN_BAND[a] = (0, 1, 2, 2, 2)`; the 36 m+ bin
  takes `12plus`, as her 12–23 m and 24–35 m do (it does not enter the likelihood).
- `model/fast.py`, phase 2: `cohort_generator` takes one band probability and applies it to every order in `pdet` and
  `IDX_CUM`. `_Prop` takes any number of generators and switch times (here three regimes, switches at 182.625 and
  365.25 days); a step that straddles a switch is split exactly there. The asymptomatic-detection step stays at
  12 months, so the 12 m+ generator is the only one with the quarterly `det_asymp`.
- Judgment call: `cohort_grid` keeps the reference's output grid unchanged. Switches are handled inside `_Prop`, as
  dk04 already handled the 12-month step, so the likelihood's `np.interp` calls see the same ages as dk04's. The doses
  (42/70/98 days) all fall before the 6-month switch; `simulate_cohort_fast` combines dose segments and switches in
  any order.
- `model/cohort_india_infnum_maternal.py` is still imported, but only for state indices, durations and constants; its
  order-keyed RHS is not used by the likelihood.
- `target.py`: docstring only. `check_structure.py`: new (below).

**Checks** (all before any fit):
- Equivalence with dk04, at 300 points drawn uniformly on the shared bounds (seed 20261216), with all three band
  probabilities equal to p and dk04's `p_symp_order1–3` equal to the same p. Each side ran in its own process
  (scripts in the session scratch folder, not kept). 280 feasible on both sides, **0 feasibility flips**, infeasible
  sentinels identical. Joint |ΔlogL|: median 1.1e-13, **max 2.8e-12**; the natural-history part: max 2.7e-12. This
  meets both the 1e-6 set for the check and the README's 1e-9.
- Structure (`uv run python check_structure.py`, PASS, about 5 s). At 5 feasible points with unequal bands (range of
  the three probabilities ≥ 0.3), the closed-form cohort was compared with a solve_ivp (DOP853, rtol 1e-12, atol 1e-14)
  integration of the 73-state RHS. The RHS was written from her age_binned `rhs_cohort`, not from `cohort_generator`.
  The integration was split at the band switches and doses, with her `_apply_vaccine_dose` for the jumps. Max
  |difference| over all states and ages: 40 m unvaccinated 4.1e-10 to 3.3e-9; 26 m unvaccinated 7.9e-13 to 3.2e-9;
  26 m vaccinated 6.1e-13 to **1.6e-8** (tolerance 1e-7). As a sensitivity test, wrong band orderings give 0.9 to 1.3.
  Phase 1: the endemic force of infection and state do not depend on the symptom probabilities (difference 0). Each
  bin's incidence equals all-infection incidence × its band probability (relative error ≤ 2.2e-16). Changing one band
  probability moves only its bins: lt6 → (<6 m), 6_11 → (6–11 m), 12plus → (12–23 m, 24–35 m, 36 m+).
- Local smoke fit (`fit.py --particles 64 --max-sweeps 3 --processes 4`): 7 stages, 4,717 model runs, 25 s, **log
  evidence −278.60** (dk04's 64-particle smoke: −284.4; at 64 particles that gap is indicative, not a result). The best
  particle (logL −265.6) has a peaked incidence profile (0.25 / 1.56 / 0.73 per 100 person-months against 0.40 / 1.71 /
  0.61); smoke posterior means p_symp_lt6 0.25, p_symp_6_11 0.66, p_symp_12plus 0.38. Outputs went to the scratch folder,
  not to `outputs/`.
