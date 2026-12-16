# dk02: a fast exp148/exp180 India cohort likelihood (feasibility study)

**Parent:** `root` (of this track; it builds on exp148 in Alicia's track)
**Uses:** `dk01_india_cohort_smc_slice`
**From Alicia's track:** `../experiments/148_india_cohort_infnum_litprior` (the reference likelihood),
`../experiments/180_india_cohort_mcmc` (bounds, 600 posterior draws), `../experiments/54_india_ode_approximation`
and `../experiments/55_india_age_structured_ode` (the phase-1 model)
**Expectation:** (not written here before the study; restated at close from Dan Klein's request of 2026-12-16,
made before the study began) a direct equilibrium solver, possibly Starsim v4's built-in one, makes the 60-year
phase-1 ODE unnecessary, and the phase-2 cohort ODE has a closed form; together much faster than the reference.
**Refuted if:** (restated at close, same source) the fast version cannot reproduce the reference likelihood where
the reference is well conditioned, or the speed-up is too small to matter for sampling.

This study asks whether the exp180 target (`B.composite_logL` from exp148, which ../dk01_india_cohort_smc_slice/target.py wraps) can be reproduced much faster.
It is a set of prototypes with measured parity, not a production rewrite. Nothing outside this folder was edited.
`ref.py` loads the reference exactly as target.py does, including the runtime `REPEAT_FRAC['india'] = 9/65` patch.

## Model structure (as read from the code)

- **Phase 1** (`55_.../ode_model_age.py`) has 5 age bins x 22 states = 110 states:
  - M0-5: a 6-stage Erlang chain for maternal protection, at rate 6/mat_mean.
  - S_j, IS_j, IA_j, R_j for j = 0..3, where 3 means "3+".
  - Ageing: each bin's whole state vector leaves at rate 1/width (0.5, 0.5, 1, 1 y). The 36m+ bin is absorbing.
  - Births: b·N into M0 of bin 0, with b = 16/1000/y. Deaths: d = 7/1000/y, uniform.
  - FOI = 7β(ΣIS + 0.1ΣIA)/N, well mixed. This term is the only nonlinearity.
  - N grows exactly as e^{(b−d)t}, so only proportions matter. For a **fixed** FOI λ the system is linear, and its stable-growth proportions solve bin by bin: (K(λ) − (e_a+b)I) y_a = −(e_{a−1}y_{a−1} + bδ_{a0}e_{M0}). The equilibrium is therefore a 1-D root in λ, bracketed in (0, 7β]. On all 1,800 draws there was exactly one sign change.
- **Phase 2** (`148_.../cohort_india_infnum_maternal.py`) has 73 states: M(6), 4 orders x 4 phases x 3 detection counts, a cum_symp accumulator, and 3 vaccinated-while-maternal tracks.
  - Given the FOI it is **linear with piecewise-constant coefficients**. The only time dependence is the asymptotic detection probability, which steps at age 12 months (t = 365.25 d).
  - Doses are linear jumps.
  - The closed form is `expm` on the reference's own output grids, followed by the same `np.interp` calls. Generator and dose matrices match the reference functions exactly (max diff 0).
- **Where the reference's time goes** (1.14 s per evaluation):
  - Phase 1: 0.57 s. BDF is bounded by max_step = 10 d, about 2,200 steps.
  - Three cohort BDF runs: 0.25 + 0.21 + 0.22 s.
  - Likelihood loops and quad: under 1 ms.

## Files

| file | what |
|---|---|
| `fast.py` | Fast `composite_logL(x, phase1=...)`. `phase1='eq'` uses the direct equilibrium. `phase1='lsoda'` reproduces the 60-year run (exact-reproduction mode), with a vectorised RHS, an analytic Jacobian, and LSODA at rtol 1e-10. A 20k-RHS-call budget falls back to the reference's own BDF settings if LSODA stalls. Phase 2 is closed form in both modes. Same sentinels and same priors as the reference. |
| `ref.py` | Loads the reference (exp180 semantics) and provides `ref_loglik`. |
| `check_pieces.py` | Checks the generators and dose map against the reference, and outputs at the 3 exp148 fits. |
| `parity.py`, `parity_mode.py`, `analyze_parity.py`, `diagnose.py` | Parity runs. Uniform draws use seed 2026, N = 1,200. Posterior draws are 600 rows of exp180 `posterior_samples_flat.npy`. Results are in `outputs/`. |
| `profile_ref.py`, `profile_fast.py` | Timing. |
| `starsim_phase1.py` | Phase 1 declared in Starsim 4.0.3, using `init='equilibrium'` / `Disease.equilibrium()`. It runs in its own env, `starsim_env/`: `VIRTUAL_ENV= uv run --project starsim_env python starsim_phase1.py <npz> [n]`. |

Run everything else with `PYTHONDONTWRITEBYTECODE=1 uv run --project <repo root> python <script>`. Setting PYTHONDONTWRITEBYTECODE stops the scripts writing `__pycache__` into other experiments.

## Results

**At the exp148 fits:**

| fit | reference logL | `eq` mode, ΔlogL |
|---|---|---|
| 1 | −278.9744 | −7.4e-7 |
| 2 | −278.7565 | −7.6e-7 |
| 3 | −278.7714 | −8.2e-7 |

- The FOI matches to 1e-12. VE matches to 8 digits.
- The 1e-6 residual is the reference's own phase-2 BDF error. The closed form is exact to rounding.

**Phase 1, direct equilibrium against the 60-year run.** The two differ wherever 60 years is not enough.

| set | N | |ΔlogL| median | p95 | p99 | max | feasibility flips |
|---|---|---|---|---|---|---|
| exp180 posterior | 600 | 1.1e-6 | 0.12 | 0.28 | 0.37 | 0 |
| uniform prior | 1200 | 2.7e-6 | 1.6 | 23 | 467 | 19 |

- 15% of posterior points differ by more than 0.01, and 32% of posterior points differ by more than 1e-4. In the posterior, the reference FOI is up to 1.9% above the equilibrium.
- The cause is a slow real mode of the adult (36m+) order composition when sus_r2/sus_r3 are small. On the prior draws, where Re(slowest mode) x 60 y > −8, the median |Δ| is 0.07–1.
- All 19 flips are reference −1e6 sentinels. In each, the 60-year trajectory ended in a deep oscillation trough with FOI < 0 (BDF atol 1e-6 on counts), even though an endemic equilibrium exists (R(λ→0) is 2.4–4.4). The fast version gives logL −435 to −577 there.

**Exact-reproduction mode (`lsoda`):**

| set | N | |ΔlogL| max | p99 | flips | time |
|---|---|---|---|---|---|
| posterior | 600 | 1.9e-6 | 1.4e-6 | 0 | 31 ms |
| prior, well-conditioned | 967 | 8.7e-5 | 5.5e-5 | 0 | 33 ms |

- **43 of 1,200 prior draws (3.6%) are ill-conditioned in the reference itself.** At these draws, two correct integrators disagree with the reference and with each other by more than 1e-4, up to 2e3, and flip feasibility. Even a replica that uses the reference's own BDF settings flipped 12 of them.
- Those values are set by solver noise, so no reimplementation can reproduce them.
- All 43 have FOI ≤ 7e-4/d and logL ≤ −335 in every version.

**Speed** (one core, numpy):

| version | time per evaluation | speedup |
|---|---|---|
| reference | 1.13 s (median) | — |
| `eq` mode | 6.1–6.6 ms (median 6.6 ms in the parity runs) | ~170x |
| `lsoda` mode | 31–33 ms | ~35x |

In `eq` mode, the equilibrium root takes 1.2 ms. The rest is mostly Python stepping of the 3 cohort grids (about 1,800 matvecs) plus about 12 expm calls of size 73. JAX was not tried: what is left is Python overhead (perhaps 1 ms in JAX), small next to sampler overhead.

**Starsim v4 (4.0.3, PyPI, separate env), phase 1 only.** The declaration is about 30 lines.

- Its RHS matches `rhs_age` to 9e-19, once two adjustments are made:
  - Starsim's year is 365 days, so rates are given per day, and ageing is given as `ss.transfer`s at 1/width with `aging=False`.
  - Groups are started at the stable age fractions. `equilibrium()` rescales each group to its given size afterwards.
- Accuracy: its equilibrium matches the custom root to ≤7e-15 on the posterior and ≤4.5e-12 on the prior.
- Time: 9–19 ms per solve (restart included; `warm_start` helps), against 1.2 ms for the custom root.
- Failures: none in the posterior. 2 of 1,200 prior draws failed, both near extinction (FOI ~1e-4, logL < −470).
- Starsim cannot replace phase 2 exactly: its ODE solver is fixed-step, and the cohort's doses, detection switch and output grid would all need custom code.
- Estimated full likelihood with Starsim phase 1 plus closed-form phase 2: about 15–25 ms.

## Recommendation

1. Build `eq` mode (direct equilibrium plus closed-form cohort) as the production likelihood. It is about 170x faster and computes the quantity the model intends: exp55's docstring says the run is "long enough... to reach their joint equilibrium".
   - It changes the target slightly. Up to 0.37 logL in the posterior, systematically lower at small sus_r2/sus_r3. It also makes 19 per 1,200 sentinel prior points finite but far below the posterior.
   - Re-fit with it rather than mixing with exp180 values.
2. Keep `lsoda` mode (about 35x) for side-by-side checks against exp180, which used the 60-year reference.
3. Starsim v4 gives the same equilibrium and is easy to declare, but it is about 10x slower than the custom root for this small model. It brings a dependency, a 365-day-year gotcha, and rare non-convergence near extinction, and it does not cover phase 2. It is worth it only if the model is going to grow inside Starsim.
