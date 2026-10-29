# Exp 109 — Malawi refit at m = 0.70

**Date:** 2026-10-29 (fits run 2026-10-28 to 2026-10-29 on zebra).

**Question.** [Exp104](../104_m_sensitivity_population_impact/SUMMARY.md) varied `m` downstream of fixed ridges and found the Malawi course-take cap, and so the 75% question, depends strongly on `m`. What happens to the exp101 fits themselves
when `m` (take in maternally-immune infants relative to unprotected infants) is 0.70 instead of 0.43? Same four models (infnum+age, unconstrained infnum, monotone infnum, age_binned), both modes, 6 seeds, exp101 settings with only `m` changed (`../101_malawi_maternal_vaccine_interaction/run.py <model> 0.70`).

**Result.** Little changes except the per-dose take: `p_U` falls from 0.67–0.77 to about 0.49–0.50 for the age and monotone models (0.38–0.41 for unconstrained infnum), as expected since maternally-immune infants now take at 0.70 × `p_U`, and joint logL and VE are close to the `m = 0.43` fits.
The one structural change is infnum+age: the VE ≈ 0.38 seeds disappear (VE 0.49–0.60 in all six seeds, joint −4150.9 to −4156.8 vs −4148.9 to −4152.1 at `m = 0.43`). Unconstrained infnum still wins on joint fit (−4133.2 to −4136.6) with VE 0.26–0.36 (inside the 95% band, below the central value).

![Joint logL, VE and p_U by model, m = 0.43 vs m = 0.70](figures/refit_m070_vs_m043.png)

## Observations

1. **All 48 fits completed** (4 models × 2 modes × 6 seeds, rc=0).
2. **infnum+age:** `m = 0.70` VE 0.59, 0.58, 0.60, 0.49, 0.59, 0.59; order-2/3+ multipliers ≈ 0 in five seeds and 0.27/0.0 in one (seed 4). `p_U` 0.49–0.50, maternal duration 97–109 d (was 90–100). Joint logL is 2–5 units lower than at `m = 0.43`
   (best −4150.9 vs −4148.9).
3. **Caution on the vanished lower cluster.** [Exp108](../108_malawi_order2_symptom_profile/SUMMARY.md) shows the optimiser does not reliably find the better high-multiplier solutions even at `m = 0.43`; the absence of VE ≈ 0.38 fits here is therefore not evidence that they do not exist at `m = 0.70`.
   A constrained profile at `m = 0.70` was not run.
4. **Unconstrained infnum:** joint −4133.2 (four seeds), −4136.6, −4136.0 (was −4133.2 to −4133.7, −4148.6); VE 0.26–0.29 (four seeds), 0.36, 0.36; `p_U` 0.38–0.41, maternal duration 30–49 d. Same structure as at `m = 0.43` (order-2 symptom multiplier above order 1), same preference over the monotone models.
5. **Monotone infnum** and **age_binned:** essentially unchanged (mono best −4158.3 and the two 0.60-VE optima at −4169.0; age_binned −4161.6 to −4163.3, VE 0.32–0.34). Shape-only fits are identical at both `m` (the shape likelihood does not involve the vaccine; best −4148.2 / −4131.7 / −4157.3 / −4160.5).
6. **Fitted maternal duration** stays 86–118 d for infnum+age/mono/age_binned, still below what ROTAHOST IgG decay suggests (exp101).

## Acceptance

At `m = 0.70` the fits meet the VE anchor to the same degree as at 0.43, and model ranking is unchanged, so conclusions from exp101 about the model comparison do not depend on `m` within 0.43–0.70. The ridges for population analyses at `m = 0.70` (exp103/104-style grids) are available in `outputs/seed_runs_infage_ve_m070.jsonl`,
but the lack of a VE ≈ 0.38 cluster here should not be read as identification (obs. 3).

## Next

- Rerun the exp103/105 Malawi population grids on these ridges if `m = 0.70` is adopted (p_U ≈ 0.5; the course-take cap rises to ≈ 0.90 per exp104).
- Anchor `m` externally (ROTAHOST IgG response by maternal-antibody level).
- See exp108 Next for the optimiser-convergence question.

## Artifacts

- `outputs/seed_runs_<model>_<shape|ve>_m070.jsonl` — per-seed best parameters, logL, VE, `p_U`, maternal duration, symptom parameters; `outputs/run_exp101_<model>_m070.log` — orchestrator logs; `outputs/analysis.txt` — table behind the figure; `analyze.py` — comparison against `../101_malawi_maternal_vaccine_interaction/outputs/*_m043.jsonl` and figure.
- `figures/refit_m070_vs_m043.png` — left, joint logL; middle, cohort VE with the anchor's 95% band; right, `p_U`; grey = `m = 0.43`, red = `m = 0.70`.
