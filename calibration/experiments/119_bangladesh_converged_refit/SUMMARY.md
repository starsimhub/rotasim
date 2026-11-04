# Exp 119 — Converged refit of the Bangladesh maternal-mechanism fits (age_binned and infnum, pinned and free take)

**Date:** run 2026-11-03/04; written 2026-11-04.

**Question.** [Exp102](../102_india_bangladesh_maternal_vaccine_interaction/SUMMARY.md) fitted Bangladesh under the maternal-track mechanism (m = 0.43, PROVIDE two-dose schedule 70/119 d, Year-1 and Year-2 VE anchors) with popsize 15 and 60 generations, and every fit stopped at the generation cap. Do the fits move, and does Year-1 VE reach the 0.507 target, once the search is converged (the Malawi fits gained 2–10 logL this way)?

**Method.** Exp102's workers unchanged (`run_one_fit.py` loads them), search effort as in exp110: popsize 25, up to 150 generations, tol 1e-8, initial population = Latin hypercube plus the best exp102 solutions. Models age_binned and infnum × course take pinned at 0.6 (`pin`) or fitted (`free`, bounds 0.353–0.99, prior N(0.5, 0.25)) × 3 new seeds (61–63) = 12 fits on zebra, 61–75 min each, all 150 generations (`run.py`, 4 shards).

**Result.** Nothing moved. Exp102's fits were already at the optimum: gains over the exp102 best are +0.00 (age_binned pin), +0.01 (age_binned free), +0.46 (infnum pin) and +0.00 (infnum free). Year-1 VE stays below the 0.507 target (pinned 0.27–0.29; free 0.43–0.46), and infnum still sits at the take bound of 0.99.

![Joint logL, Year-1 VE and Year-2 VE by model and take variant, exp102 and exp119 fits](figures/bd_converged_refit.png)

## Observations

1. **Joint logL, exp119 best / exp102 best:** age_binned pin −190.10 / −190.10; age_binned free −186.98 / −186.99; infnum pin −209.82 / −210.29; infnum free −205.38 / −205.39. Seed spread 0.00 in three cells and 0.11 in infnum pin.
2. **Seeds agree to three decimals in the other three cells** (all three seeds give the same logL, Year-1 VE and take), so the optimum is reproduced from different Latin hypercube draws. The initial population also included the exp102 solutions, so I cannot say the same optimum is the only one, but nothing found in 150 generations beat it.
3. **Year-1 VE (target 0.507, SE 0.079):** pin 0.290 (age_binned), 0.268–0.280 (infnum); free 0.429 (age_binned), 0.459 (infnum). Free fits are within about one SE of the target; pinned fits are 2.8–3.0 SE below it. Year-2 VE (target 0.244, SE 0.157): 0.365 / 0.403 pinned; 0.440 / 0.437 free, i.e. free take overshoots Year 2 by about 1.2 SE, as in exp102.
4. **Free take.** age_binned 0.898 (interior), infnum 0.990 (the upper bound, all three seeds). Freeing the take gains 3.1 logL (age_binned) and 4.4–4.5 (infnum) over the pinned fit. Infnum's best take is the bound, so its optimum is a bound-limited value, not an estimate. I would not read the take of 0.9–0.99 as a measurement; it is the amount the VE anchor needs when the shape fit leaves little other way to reach it, against the Rotarix trials' 0.56–0.67 (exp94).
5. **age_binned stays ahead of infnum by 18.4–19.7 logL** (joint; 18.1–18.7 of that is in the natural-history term). This gap is already in exp102 (−190 against −210) and is unchanged by the converged search. It is conditional on the maternal-mechanism parameterisation; earlier work found the two structures non-identifiable under the old mechanism, which I have not rechecked here.
6. **Fitted parameters differ widely in the two structures** (infnum pin has `sus_r2` 0.96 and `p_symp_order2` 0.71 against order-1 0.69, free has `sus_r3` 1.0 at its bound), another sign these fits are not clean estimates; `outputs/analysis.txt` has all values.

## Acceptance

Usable as confirmation that exp102's Bangladesh results (ranking, VE gap at take 0.6, free-take results) do not depend on search effort. Not a new fit to build on: the reasonable next lever is the anchor or the take pin, not more search. Conditional on `m = 0.43` and the exp102 workers (schedule 70/119 d, two-window anchor).

## Next

- Resolve the Year-1 / Year-2 anchor conflict (the two windows pull the take in opposite directions); consider a one-window anchor or a waning term.
- Decide whether to carry the pinned (0.6) or free fits into later Bangladesh impact work; the pinned fits miss Year 1 by about 3 SE, the free fits overshoot Year 2 by 1.2 SE.
- Exp118 and [exp120](../120_uk_ode_shape_ve/SUMMARY.md) are the other two arms of this round.

## Artifacts

- `run_one_fit.py` — one fit; `run.py` — shard runner; `launch_after_118.sh` — queue script; `analyze.py` — tables and figure.
- `outputs/fits_{age_binned,infnum}_{pin,free}.jsonl` — 3 fits each; `outputs/analysis.txt` — all numbers quoted; `outputs/run_shard{0..3}.log` — shard logs.
- `figures/bd_converged_refit.png` — left: joint logL; middle: Year-1 VE with the target band; right: Year-2 VE with the target band; exp102 fits grey crosses, exp119 blue.
