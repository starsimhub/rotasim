# Exp 120 — UK pre-vaccine symptom-structure comparison in the ODE pipeline, with and without the VE anchor

**Date:** run 2026-11-04; written 2026-11-04.

**Question.** The UK fit so far came from the old agent-based pipeline (infnum selected; exp30 model 2-dose direct VE 0.74). Ported to the ODE cohort pipeline used for Malawi, Bangladesh and India, which of the four symptom structures (infnum+age `infage`, monotone infnum `mono`, `agebinned`, `infnum`) fits the England and Wales pre-vaccine case-age distribution, and which can also reach the UK test-negative 2-dose VE for infants under 12 months?

**Method.** [Exp101](../101_malawi_symptom_structure_vaccine_ve/SUMMARY.md)'s worker ported to the UK (`run_one_seed_uk.py`): birth and death rates 12 and 9 per 1,000, doses at 61 and 91 d (2 and 3 months, PMC6668223), course take pinned at 0.9, `m = 0.43`, `base_beta` bound [0.02, 3.0]. Data: England and Wales 2008–2012, six age bins to under 5 years, 3,498 cases (`make_data.py`, `uk_prevax_case_age_dist.csv`). Likelihood: multinomial over case-age bins from the cohort cumulative symptomatic curve. Two modes: `shape` (shape only) and `ve` (shape plus a Gaussian anchor on 4–12 month VE, 0.85 ± 0.0434). Four structures × 2 modes × 3 seeds (71–73) = 24 fits on zebra, 20–89 min each, all 150 generations (`run_one_fit.py`, `run.py`, 4 shards; popsize 25, tol 1e-8, Latin hypercube initial population).

**Result.** Shape alone does not separate the top three structures, but the VE anchor does: only `infage` reaches the target. Best-of-3 logL, `shape`: `infage` −5220.64, `agebinned` −5220.86, `infnum` −5223.03, `mono` −5237.63. With the VE anchor: `infage` −5220.80 (VE 0.87 against 0.85), `agebinned` −5225.72 (VE 0.71), `infnum` −5246.33 (VE 0.70), `mono` −5292.40 (VE 0.61).

![Structure comparison (logL deficit by mode), fitted 4–12 month VE against the target band, and fitted maternal protection duration](figures/uk_structure_comparison.png)

## Observations

1. **Shape mode: three structures tie.** Deficits against `infage`: `agebinned` −0.21, `infnum` −2.38, `mono` −16.98. With 2 extra parameters `infage` is not preferred: AIC 10469.3 (`infage`), 10465.7 (`agebinned`), 10470.1 (`infnum`), 10499.3 (`mono`); BIC 10555.5, 10539.6, 10544.0, 10573.2. The UK shape does not choose among the first three.
2. **VE mode: only `infage` meets the anchor.** VE per seed: `infage` 0.856 / 0.866 / 0.866 (z against 0.85: 0.1–0.4); `agebinned` 0.711–0.713 (z −3.2); `infnum` 0.696 (z −3.5); `mono` 0.611 (z −5.5). `infage` pays 0.15 logL for the anchor, `agebinned` 4.9, `infnum` 23.3, `mono` 54.8. In `ve` mode AIC is 10469.6 (`infage`), 10475.4, 10516.7, 10608.8.
3. **Infnum is worse than in the old pipeline.** Infnum, which the old ABM pipeline selected, is 2.4 behind on shape here and unable to reach the VE target (0.70). The two pipelines differ in more than the structure (ODE versus ABM, the maternal-track vaccine mechanism, the 2+3 month schedule), so I would not read this as a contradiction of the old selection; I have not checked which difference matters.
4. **The VE anchor works by shortening maternal protection.** Fitted mean maternal duration falls from 172 d (`infage` shape) to 69–74 d (`ve`), 215 d to 25–27 d (`agebinned`), and 54 d to 26 d (`infnum`). Course take 0.9 at `m = 0.43` is only reachable when maternal protection is short, so the pin forces this; maternal duration is not identified by the shape (172 d and 69 d give the same `infage` shape logL to 0.1), and the anchor result depends on the 0.9 pin and `m`. `agebinned` and `infnum` both end with `p_U` 0.685, which follows from their shared 25–26 d duration (T = 0.9 fixes `p_U` given the duration and `m`), not from a separate fit.
5. **Parameters differ strongly between modes at equal shape fit.** `infage` `ve` has `sus_r2` 0.03, age symptom probabilities 0.17 / 0.35 / 0.72 and order multipliers 1.0 / 0.12 / 0.11; `shape` has 0.36, 0.60 / 0.44 / 0.81 and 1.0 / 0.89 / 0.24. So the symptom parameters are not identified by the UK shape either, as for Malawi. `agebinned` runs `base_beta` to the new upper bound (3.0, both modes), so its optimum is bound-limited.
6. **Seeds are not independent.** `run_one_fit.py` seeds the initial population with this experiment's earlier fits of the same model and mode, and seeds 72 and 73 of each cell ran after seed 71 in the same shard. Seed agreement to two decimals therefore partly reflects the warm start. Seed 71 alone used a Latin hypercube only, and it already agrees to within 0.2 of the others except for `agebinned ve` (−5225.94 against −5225.72) and `mono ve` (−5292.86 against −5292.40).

## Acceptance

Usable as evidence that, in the ODE pipeline, the UK shape cannot separate `infage`, `agebinned` and `infnum`, and that only `infage` can reach the 85% under-12-month VE at a 0.9 take pin. Not usable as a model selection (the shape tie, bound-limited `agebinned`, the VE result resting on the 0.9 pin and `m = 0.43`, a single anchor value, non-independent seeds). Conditional on `m = 0.43`, T = 0.9, the 2+3 month schedule, and VE anchored on 4–12 months only (the 12-months-and-older VE of 54% is not used).

## Next

- Run `m = 0.70` (a larger fraction of infants unprotected would relax the short-duration requirement) to see whether the `agebinned` / `infnum` VE shortfall is an `m` effect.
- Add the 12 months-and-older VE (54%, 15–75) and the post-vaccine age shift (waning) as further anchors; both would test `infage` further.
- Widen the `agebinned` `base_beta` bound and refit, as exp114 did for Malawi.
- Compare against the old-pipeline UK selection under identical settings to find which difference drives the infnum result.

## Artifacts

- `make_data.py` and `uk_prevax_case_age_dist.csv` — the data; `run_one_seed_uk.py` — objective (exp101 port); `run_one_fit.py` — one fit; `run.py` — shard runner; `launch_after_119.sh` — queue script; `analyze.py` — tables and figure.
- `outputs/fits_{infage,mono,agebinned,infnum}_{shape,ve}.jsonl` — 3 fits each; `outputs/analysis.txt` — all numbers quoted; `outputs/run_shard{0..3}.log` — shard logs.
- `figures/uk_structure_comparison.png` — left: joint logL minus the best structure in each mode; middle: fitted 4–12 month VE with the 0.85 target band; right: mean maternal protection duration.
