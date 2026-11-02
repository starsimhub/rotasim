# Exp 112 — Converged comparison of the four Malawi symptom structures (m = 0.43)

**Date:** run 2026-10-30; written 2026-11-02.

**Question.** [Exp110](../110_malawi_order2_profile_converged/SUMMARY.md) showed the infnum+age fits in exp101 were unconverged (5 log-units short). The exp101 ranking of symptom structures (infnum+age ahead of monotone infnum and age_binned by 9–12 log-units; non-monotone infnum 15 ahead of infnum+age) was
therefore not safe. With the exp110 search effort, does the ranking survive?

**Method.** Free fits of the four structures at `m = 0.43`, `ve` and `shape` modes, 3 new seeds each (24 fits on zebra, 23–65 min each; `run.py`, `run_one_fit.py`). Same objective, bounds and priors as exp101; search as in exp110 (popsize 25, up to 150 generations, tol 1e-8, initial population = Latin hypercube plus the
8 best known solutions for that structure and mode; for infnum+age also the exp110 profile fits with `symp_r2` left free). Structures: **infnum** (non-monotone per-order symptom probabilities, 12 params), **infnum+age** (age curve × order multipliers, 14), **monotone infnum** (12), **age_binned** (12); see the diagram.

**Vaccine parameters.** `p_U` is the per-dose probability that a dose takes in an unprotected infant; `m` is the relative take, so a dose given to a maternally protected infant takes with probability `p_M = m·p_U` (`m` is fixed at 0.43 here). A take advances the infection-order counter; the protection it confers comes from the fitted susceptibilities, not from `p_U`. `p_U` is not fitted freely: for each candidate fit `solve_p_U` (`102_.../maternal_common.py`; exp101 two-dose version) sets it so that the course take `T = 1 − E[∏(1 − p_dose)]` equals the fixed pin 0.6, for doses at 42 and 70 d, with the expectation taken over maternal status at each dose age under that fit's maternal duration. The pin is on the course take of a vaccinated cohort, not on a <2 y quantity, and the same `p_U` is then applied in the cohort simulation. Because the maternal duration is fitted, `p_U` varies by fit (0.387 in the infnum fit with 30 d maternal duration).

**Result.** The ranking is unchanged and now stable: infnum (−4133.2 `ve`, −4131.7 `shape`) > infnum+age (−4143.8, −4143.1) > monotone infnum (−4158.3, −4157.3) > age_binned (−4161.3, −4160.5). The 3 seeds agree to within 0.08 log-units. Only infnum+age moved (+5.1 over its exp101 best); the other three were already at their optimum (gains 0.0–0.13). The
infnum+age lead over monotone infnum is 14.5 (`ve`) / 14.2 (`shape`) and over age_binned 17.5 / 17.3. Non-monotone infnum is ahead of infnum+age by 10.6 / 11.4 despite two fewer parameters, but with a very different solution (below).

![Model structure and parameters tested](figures/model_diagram.png)

![Converged logL by structure (dots) against the exp101 fits (x); fitted cohort VE with the Madhi 95% CI band; fitted maternal duration](figures/model_comparison.png)

## Observations

1. **Search converged.** Spread across seeds ≤ 0.08 log-units in every structure and mode (≤ 0.01 in seven of eight). The exp101 fits for monotone infnum, age_binned and infnum were already at these optima; the infnum+age exp101 fits were 5.1 (`ve`) / 5.1 (`shape`) short, consistent with exp110.
2. **AIC agrees with the logL ordering.** `ve` mode AIC (2k − 2 logL): infnum 8290.4, infnum+age 8315.6, monotone 8340.6, age_binned 8346.5. The 2-parameter penalty on infnum+age does not close the 10.6 gap.
3. **Non-monotone infnum fits best with a very different story** (`ve` mode best fit): per-order symptom probabilities 0.05 / 0.98 / 0.05 (symptoms almost only on second infection), mean maternal duration 30 d (others 90–115 d), per-dose take p_U 0.39 (others 0.69–0.77), fitted cohort VE 0.288 (infnum+age 0.366, monotone 0.317, age_binned 0.334), `sus_r3` = 0.0.
   This is the non-monotone pattern flagged in exp98 (a vaccine advancing children past the only highly symptomatic infection order raises or distorts symptom burden). All four fitted VEs are below the Madhi point estimate (0.494) and inside its 95% CI (0.25–0.74); infnum is closest to the lower edge (0.288).
4. **`base_beta` is at or near its upper bound in every structure** (1.45–1.50 of the 1.50 bound; infnum 1.500, age_binned 1.500, infnum+age 1.483, monotone 1.450). None of these optima is an interior optimum in `base_beta`; the ranking was not checked with the bound widened.
5. **infnum+age is the best of the structures with a monotone or age-driven symptom pattern.** Its fitted symptom curve rises with age (0.24, 0.39, 0.61 for <6, 6–11, 12+ months) and the order multipliers are [1, 1, 0.04] at the best fit (multiplier at 1.0, the upper bound; exp110).
6. **Non-monotone infnum's lead is real in the likelihood but rests on features without independent support.** Nothing in the data we hold tells the symptom probability of second infections (exp101 Next); the 30 d maternal duration is outside the 90–115 d the other three structures agree on.

## Acceptance

The structural ranking is converged and stable: infnum+age > monotone infnum > age_binned, with non-monotone infnum ahead of all by logL. Using infnum+age (as in exp101–111) over non-monotone infnum is a judgement about plausibility of the infnum solution (items 3 and 6), not a likelihood result; the likelihood prefers infnum by about 11 log-units.
Conditional on `m = 0.43` and `base_beta` ≤ 1.5. Not run: the same comparison at `m = 0.70`, or with `base_beta` widened.

## Next

- Widen the `base_beta` bound (all four optima sit at or near 1.5) and rerun the four fits to see whether the ranking or the infnum solution moves.
- Decide how to treat non-monotone infnum: either find independent data on the second-infection symptom probability (and the 30 d maternal duration), or report impact under both infnum and infnum+age as a bracket (exp98 gave 26% for infnum without the maternal-track mechanism; not redone on the new mechanism).
- Population impact on the infnum ridge under the new mechanism, for that bracket.

## Artifacts

- `run_one_fit.py` — one converged free fit (warm-started); `run.py` — shard runner; `analyze.py` — tables and figure; `make_diagram.py` — model diagram.
- `outputs/fits_{infage,mono,agebinned,infnum}_{ve,shape}.jsonl` — 3 fits each (parameters, logL, VE, wall time); `outputs/analysis.txt` — all numbers quoted above; `outputs/run_shard{0..3}.log`.
- `figures/model_comparison.png`, `figures/model_diagram.png`.
