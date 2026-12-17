# dk02 — A fast India cohort likelihood: direct equilibrium plus closed-form cohort

**Date:** 2026-12-16 (study run 11:00–11:40 PST on Dan Klein's laptop; closed 2026-12-16).
**Parent:** [`148_india_cohort_infnum_litprior`](../../experiments/148_india_cohort_infnum_litprior/SUMMARY.md).
**Uses:** `180_india_cohort_mcmc` (bounds, 600 posterior draws), `54_india_ode_approximation` and
`55_india_age_structured_ode` (phase-1 model), `dk01_india_cohort_smc_slice` (`target.py`, the reference wrapper).

> **Correction (2026-12-16, after closing):** the reference this study compared against (`ref.py`, via dk01's
> `target.py`) read the incidence targets from a stale local file (person-time 1,095 / 1,305 / 1,056 person-months;
> Alicia's runs used 1,264 / 1,348 / 2,629). Every comparison here is between two codes on the same data, so the
> parity, the speed-up and the equilibrium correction stand. Absolute log-likelihoods are 3.4–3.8 lower than her
> runs' at the exp148 fits. dk04 onward use her targets.

**Requested and produced.** Dan asked whether the model behind exp180's likelihood could be made much faster
by solving the phase-1 endemic equilibrium directly (and whether Starsim v4's built-in equilibrium solver could do
it), by solving the phase-2 cohort in closed form, and by porting to numpy or JAX. Produced: `fast.py`
with two modes (`eq`: direct equilibrium; `lsoda`: the 60-year run reproduced), both with the closed-form cohort;
parity on 600 exp180 posterior draws and 1,200 uniform-prior draws; timing; and phase 1 declared in Starsim 4.0.3.
JAX was not tried: after the rewrite, what remains is Python overhead of about a millisecond.

**Question.** exp180 spends 1.1 s per likelihood evaluation, so a sampler that mixes well on its ridge is
expensive. Can the same likelihood be computed much faster without changing what it means?

**Result.** Yes. `eq` mode is **174x faster** (median 6.7 ms against 1,160 ms; figure 3) and agrees with the
reference to about 1e-6 wherever the reference's 60-year run has settled. Where it hasn't (small `sus_r2`/`sus_r3`),
the two differ by up to 0.37 logL across the exp180 posterior, and 97% of those differences are negative (`eq`
lower). Running the original ODE for 120 and 240 years moves it onto `eq`'s answer. So the reference is slightly
wrong there, and `eq` computes what the model intends (exp55's docstring: run "long enough ... to reach their joint
equilibrium"). `lsoda` mode reproduces the reference itself to 1.9e-6 across the posterior, 36x faster.

**Expectation.** Met; the expectation was Dan's request, restated in the README at close because none was written
before the study. The equilibrium solver does replace the 60-year run. The cohort has an exact closed form
(the generator and dose matrices match the reference's exactly). Starsim v4's solver gives the same equilibrium,
to 7e-15 on the posterior, but at 9–19 ms per solve it is about 10x slower than the custom 1-D root (1.2 ms) for
a model this small.

![|logL| difference from the reference per draw. eq mode (left): the exp180 posterior (blue) sits between 1e-9
and 0.37, and some prior draws (orange) differ by 0.01–467. lsoda mode (right): the posterior stays below 2e-6, and a
small group of ill-conditioned prior draws differs by up to 2e3](figures/parity.png)

![Left and middle: eq minus the 60-year run across the exp180 posterior. The differences are almost all negative and
cluster at sus_r2 below about 0.25; they are more spread out against sus_r3. Right: on the prior draws, |difference|
falls from about 1e2 to 1e-6 as the slowest mode's decay over 60 years rises from 1 to 15](figures/eq_shift.png)

![Time per evaluation on one core over 1,800 draws: eq median 6.7 ms, lsoda 32.3 ms, reference 1,160 ms](figures/speed.png)

## Observations

1. **At the three exp148 fits, `eq` matches the reference to under 8.2e-7 logL**, the FOI to 1e-12 and the VE
   to 8 digits. The 1e-6 residual is the reference's own BDF error in the cohort; the closed form is exact to rounding.
2. **The phase-1 equilibrium is a 1-D root.** For a fixed FOI the population ODE is linear, and its stable-growth
   proportions solve age bin by age bin, so the endemic state is a single root in the FOI, bracketed in (0, 7β].
   Every one of the 1,800 draws had exactly one sign change.
3. **Where the target moves.** Across the exp180 posterior, 15.5% of draws differ by more than 0.01 logL and 31.8%
   by more than 1e-4, with a p99 of 0.28 and a maximum of 0.37. Draws differing by more than 0.01 have median
   `sus_r2` 0.14 (figure 2, left).
   - Mechanism: a slow real mode of the adult (36 m+) composition by infection order, which barely decays in 60 years
     when reinfection susceptibility is low.
   - On the prior, |difference| tracks how much that mode decays over 60 years (figure 2, right). The vertical stripe at
     the right of that panel holds draws whose slowest mode is demographic, not epidemic.
4. **Feasibility.** On the prior, 19 of 1,200 draws flip. All 19 are reference −1e6 sentinels: the 60-year run ended in
   an oscillation trough with FOI < 0, although an endemic equilibrium exists (R at λ→0 of 2.4–4.4).
   - `eq` gives those draws logL −435 to −577, far below the posterior's roughly −275, so they carry no posterior weight.
   - Prior feasibility: 83.0% in the reference, 84.6% in `eq`.
5. **Part of the reference is solver noise.** 43 of 1,200 prior draws (3.6%) are ill-conditioned in the reference
   itself: two correct integrators disagree with it, and with each other, by up to 2e3 and flip feasibility. That
   group accounts for `lsoda` mode's 21 flips and its |difference| up to 2e3 (figure 1, right).
   - Even a replica using the reference's own BDF settings flipped 12 of them.
   - All 43 have FOI ≤ 7e-4/d and logL ≤ −335 in every version, so the posterior is unaffected.
6. **Starsim v4 (4.0.3).** Phase 1 takes about 30 lines and its right-hand side matches the reference's to 9e-19.
   - It needs two adjustments: Starsim's year is 365 days, and ageing is declared as transfers with `aging=False`.
   - It failed on 2 of 1,200 prior draws, both near extinction.
   - It cannot do phase 2 exactly, because its ODE solver is fixed-step.
   - It is worth adopting only if the model is going to grow inside Starsim.
7. **The time-per-evaluation figure is 174x, not 186x.** These 1,800 parity draws give a median of 1,160 ms against
   6.7 ms, which is 174x; the posterior set alone gives 178x. The 186x quoted elsewhere on 2026-12-16 (dk03's README)
   came from the separate 6 ms / 1.15 s spot check and is slightly optimistic.

## Acceptance

`eq` mode is the production likelihood for refits (dk03). It is a corrected target, not exp180's: never pool its
values, samples or log evidence with exp180's or dk01's. Use `lsoda` mode for side-by-side checks against exp180.

## Next

Does a well-mixing sampler give a reproducible, still-wide posterior on the corrected likelihood? That is dk03
(open, and already running from this result).
Alternative: a Starsim v4 version of phase 1, only if the model is going to grow inside Starsim.

**Skills used:** none shaped the study itself: it was done before this track used the plugin. The figures were
drawn at close following `dataviz`.

**Branch:** live
