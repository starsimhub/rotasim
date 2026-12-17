# dk03 — India cohort posterior on the corrected, 186x-faster likelihood (tempered SMC, ensemble slice)

> **Corrections (2026-12-16, after the run):** the speed-up over 1,800 parity draws is 174x, not 186x (dk02's
> SUMMARY, Observation 7), and this experiment's incidence targets came from a stale local file (see SUMMARY,
> Corrections). The README is otherwise the pre-registration as written.

**Parent:** `dk02_india_cohort_fast_likelihood`
**Uses:** `dk01_india_cohort_smc_slice` (sampler, runner, launcher)
**From Alicia's track:** `../experiments/180_india_cohort_mcmc` (bounds, and its samples for comparison)
**Expectation:** (header added 2026-12-16 at the track's move to the plugin; it restates the "Expectations (stated
before running)" section below) replicates agree (R-hat < 1.05, log evidence within 0.2); the posterior stays wide
in `sus_r2`, `sus_r3`, `p_symp_order3plus`; slightly less mass at small `sus_r2`/`sus_r3` than dk01;
`maternal_efficacy` and `titer_half_life_days` stay piled at their lower bounds.
**Refuted if:** (implied by the same section) replicates disagree (R-hat ≥ 1.05 or log evidence spread > 0.2), or the
ridge parameters become well determined (90% width ≤ 0.5 of the range).

**Date:** 2026-12-16 (written before any production run). Dan Klein's track, branch `smc_slice_dk`.

## Why

dk02 (`../dk02_india_cohort_fast_likelihood/`) rebuilt the exp148/exp180 model without ODE integration:
- phase 1's endemic equilibrium is solved directly (a 1-D root in the force of infection) instead of integrating the
  age-structured ODE for 60 years;
- the phase-2 cohort is solved in closed form (matrix exponentials).

It is ~186x faster (6.2 ms vs 1.15 s per evaluation; checked independently 2026-12-16). It also corrects the target:
the 60-year run has **not reached equilibrium** in part of exp180's posterior, at small `sus_r2`/`sus_r3` (the ridge).
At the worst of 40 posterior draws checked, the original ODE's force of infection goes 1.3291e-3 (60 y) ->
1.3167e-3 (120 y) -> 1.3132e-3 (240 y), converging to the direct equilibrium 1.3130e-3; dk02 found logL differences
up to 0.37 in about a third of 600 exp180 posterior draws, all in one direction. At the exp148 fits the two agree to 8e-7.

So dk03 is the posterior of the model as intended, sampled with far more effort than exp180 could afford. It is a
**different target** from exp180/dk01: compare shapes and conclusions, never pool samples or log evidence.

## Design

Sampler, runner and launcher are dk01's (`../dk01_india_cohort_smc_slice/`), with the target switched by path
(`launch.py --target eq` -> `target_eq.py`): same 13 parameters, bounds, flat prior, likelihood terms, course-take
prior and sentinel conditions as exp180, model from `fast.py` in `eq` mode.

Production: 4 independent replicates, **20,000 particles**, 30 slice sweeps per stage, one per Coiled
`Standard_F32als_v7` spot VM. Mixing over cost, per Dan.

Local check (2026-12-16): a complete 64-particle fit took 14 s on 6 laptop processes, 6 stages; a mid-stage crash
resumed bit-for-bit.

## Expectations (stated before running)

1. Replicates agree: R-hat across replicates < 1.05 for every parameter; log evidence within 0.2 across replicates.
2. The posterior is still wide in `sus_r2`, `sus_r3`, `p_symp_order3plus` (90% width > 0.5 of the range): the
   ridge is a property of the data, not of the sampler or the integration error.
3. Compared with dk01 (same sampler, exp180 target): slightly less mass at small `sus_r2`/`sus_r3`, because the
   unsettled 60-year run inflated the likelihood there (dk02: differences "systematically lower" in eq mode there).
4. `maternal_efficacy` and `titer_half_life_days` stay piled against their lower bounds (a bound question, not a
   sampler question).

## How to run

    cd ../dk01_india_cohort_smc_slice
    uv run python fit.py --out outputs/local/dk03 --particles 64 --max-sweeps 3 --processes 6 \
        --target calibration/experiments_dk/dk03_india_cohort_smc_eq/target_eq.py
    uv run python launch.py plan   --run dk03-n20k --target eq --particles 20000 --max-sweeps 30
    uv run python launch.py submit --run dk03-n20k --target eq --particles 20000 --max-sweeps 30 --container <c> --yes
