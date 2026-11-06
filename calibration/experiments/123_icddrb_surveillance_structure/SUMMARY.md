# Exp 123 — Structure comparison on icddr,b hospital surveillance (Bangladesh demography)

**Date:** run 2026-11-06; written 2026-11-06.

**Question.** The surveillance sites favour infnum and the cohort sites age_binned, with data type aligned to site. icddr,b is a Bangladesh surveillance dataset: with the cohort-site demography but a surveillance data type, which structure fits?

**Method.** Case-age multinomial on four bins (0–6, 6–12, 12–24, 24–60 m; 84 / 322 / 463 / 24 cases; `icddrb_case_age_dist.csv`, from `process_surveillance_icddrb.py`), Bangladesh demography (19 births, 6 deaths per 1,000), the exp120 ODE pipeline in shape mode. Four structures × 3 seeds (91–93) = 12 fits on zebra, 71–95 min each, 150 generations, no warm starts. Saturated multinomial logL −917.93.

**Result.** The two structures with an age term reach the saturated logL (infage and agebinned, −917.93 in all 3 seeds each). Infnum is 7.33 below (−925.26, all 3 seeds) and monotone infnum 9.54 below (−927.47, all 3 seeds). On a surveillance dataset the age-term structures win, so data type alone does not explain the earlier split.

![logL minus saturated by structure (left), fitted maternal duration (right)](figures/structure_comparison.png)

## Observations

1. **Seeds agree exactly within infnum and mono** (identical to two decimals), so these look like converged optima, not search failures. Infnum's search was unconverged in other settings, so this should be confirmed with a warm start from the agebinned solution.
2. **Degrees of freedom.** Four bins give three free proportions; infage (14 parameters) and agebinned (12) saturate them, so the comparison is "reaches saturation or not", not a graded one. Infnum and agebinned have the same parameter count (12), so the 7.33 logL deficit (14.7 in 2×logL) is not a parameter-penalty effect.
3. **Fitted maternal duration differs by structure:** agebinned 46–61 d, infnum 182 d, infage 231–308 d, mono 311 d. Maternal duration is not shared across structures, so VE and impact numbers from these fits are not comparable without a constraint.
4. **What is and is not shown.** This is evidence against "surveillance data prefer infnum" as a general rule. It does not show the age shape is the cause: icddr,b is a Bangladesh hospital population (severe cases, with an age peak at 12–24 m), and severity selection remains a candidate explanation. Malawi and the UK still favour infnum with surveillance data.

## Acceptance

Usable as one data point that data type does not decide the structure (a surveillance dataset favouring an age term). Not usable as a structure choice for Bangladesh (the cohort fits and exp20/28/29 stand), and conditional on the saturation caveat and 3 identical-seed optima for infnum and mono.

## Next

- [Exp124](../124_hasso_hospital_age_by_site/SUMMARY.md) (running): the same four structures on pooled Hasso hospital curves for Bangladesh, India and Malawi.
- Warm-start infnum from the agebinned solution to confirm the 7.33 deficit.
- Simulate-and-recover at these bin counts.

## Artifacts

- `icddrb_case_age_dist.csv`, `run_one_seed_uk.py`, `run_one_fit.py`, `run.py`, `launch.sh` — fits; `analyze.py` — table and figure.
- `outputs/fits_{infage,agebinned,infnum,mono}_shape.jsonl` (3 fits each), `outputs/analysis.txt`, `outputs/run_shard{0..3}.log`.
- `figures/structure_comparison.png`.
