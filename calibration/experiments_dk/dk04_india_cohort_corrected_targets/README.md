# dk04 — The India cohort posterior on Alicia's incidence targets, with one maternal parameter

**Parent:** `dk03_india_cohort_smc_eq`
**Uses:** `dk02_india_cohort_fast_likelihood` (the fast model, copied into the model folder), `dk01_india_cohort_smc_slice`
(the sampler and runner, copied here)
**Theory:** once the incidence targets are corrected, the infection-order model is adequate (T03)
**Expectation:** the model's incidence by age stays flat and now overshoots at 12–23 months as well as under 6 months;
p_symp_order2 stays above p_symp_order1; replicates agree (R-hat < 1.05, log evidence within 0.2).
**Refuted if:** the flat profile fits the peaked data (posterior predictive p > 0.1 for the incidence shape).

**Date:** 2026-12-16, written before any run. The shared base for dk05–dk07.

## Why

dk03's incidence targets came from a stale local file (person-time 1,095 / 1,305 / 1,056 person-months). All of
Alicia's India runs used 1,264 / 1,348 / 2,629; with hers, this code reproduces her exp148 log-likelihoods to 0.002.
dk03 also labelled incidence "per 100 child-years"; the unit is per 100 person-months. This experiment refits on her
targets and is the baseline that dk05–dk07 are compared with by Bayes factor.

## The theory tested

**The infection-order model is adequate once the incidence targets are corrected (T03).**
1. dk01–dk03 used a local incidence file whose 12–23-month person-time (1,056) is half what about 200 children
   contribute; Alicia's runs used 2,629, and her exp148 log-likelihoods reproduce with hers to 0.002.
2. With her targets the observed shape is a peak (0.40 / 1.71 / 0.61 per 100 person-months), not a plateau.
3. The order model's incidence is nearly flat by age (dk03), so it should now miss at 12–23 months as well.
4. **Prediction:** the posterior predictive check still rejects the shape (p < 0.05), with incidence too high under
   6 months and at 12–23 months; p_symp_order2 stays above p_symp_order1. This theory is then refuted, and dk04 is
   the baseline for dk05–dk07.

## Changes from dk03

1. **Incidence targets:** Alicia's logged values, (cases, person-months) = (5, 1264), (23, 1348), (16, 2629), set in
   `model/constants.py`. Pending her confirmation (2026-12-17); if she corrects them, this experiment is rerun.
2. **One maternal parameter.** The model reads the five titer parameters only through
   `maternal_mean_duration_days` (exp54), and `titer_gsd` not at all. They are replaced by `log_maternal_mean_days`,
   uniform on log 7 to log 400 days. The old box could not go below about 25 days, the floor dk03's posterior pressed on.
   The fit has 9 parameters: log_base_beta, sus_after_1, sus_r2, sus_r3, log_maternal_mean_days, p_symp_order1–3,
   course_take. Other bounds as exp180.
3. **Own code:** the model modules (exp54 `ode_model.py`, exp55 `ode_model_age.py`, exp148
   `cohort_india_infnum_maternal.py`, exp102 `maternal_common.py`, dk02 `fast.py`) are copied into `model/`, and the
   runner (dk01) into this folder. Nothing is imported from `../../experiments/`.
4. **An epoch boundary (data revision):** log evidences from here on are not comparable with dk01–dk03's.

## Plan

- Check: at 300 random points of the old box, this likelihood (mapped to the new parameters) equals dk02's `eq`
  likelihood with Alicia's targets. **Done 2026-12-16 before any run:** 254 feasible points, no feasibility flips,
  median |ΔlogL| 1.4e-12, max 9.5e-8. The 1e-9 written first was tighter than the code allows: a 1e-15 relative
  change in the maternal duration moves this likelihood by about 2e-7 (root-solver tolerances), and the mapping's
  log/exp round trip is that size. Local smoke fit (64 particles): 6 stages, log evidence −284.4.
- 4 replicates × 20,000 particles, max 30 sweeps, tempered SMC with ensemble slice moves, on Coiled spot (F32als_v7).
- Close with replicate agreement, Learning, posterior predictive check (incidence by age, first infection, repeat, VE),
  and the log evidence as the reference for dk05–dk07.
