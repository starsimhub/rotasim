# Exp 122 — Cohort log-likelihood term decomposition (Bangladesh) and the UK <24 m window test

**Date:** run 2026-11-06; written 2026-11-06.

**Question.** The cohort sites (India, Bangladesh) favour age_binned and the surveillance sites (UK ABM, Malawi shape) favour infnum, with site, transmission and data type all aligned. Is the split driven by the shape of the case-age distribution, or by the data type? Two tests: (a) decompose the Bangladesh exp89 log-likelihood by term to see what gives age_binned its lead; (b) refit the four UK structures to the UK surveillance data cut to the first 24 months (the window a cohort would see), so the UK is compared on cohort-like age coverage.

**Method.** (a) `decompose.py` splits the exp89 Bangladesh fits into their terms (`outputs/bangladesh_term_decomposition.json`). (b) UK ODE pipeline of [exp120](../120_uk_ode_shape_ve/SUMMARY.md), shape mode, case-age multinomial on three bins (0–6, 6–12, 12–24 m; 427 / 858 / 1,454 cases; `uk_lt24m_case_age_dist.csv`). Four structures (infage k=14, agebinned, infnum, mono k=12) × 3 seeds (101–103) = 12 fits on zebra, 71–95 min each, all 150 generations, no warm starts. The saturated multinomial logL is −2710.31.

**Result.** (a) age_binned's lead in Bangladesh comes from the 6–11 m incidence peak and first-infection timing, not from the repeat-fraction term. (b) All four structures reach the saturated logL (−2710.31) in all 12 fits, so the UK <24 m window cannot discriminate between them.

![logL minus saturated by structure (left), fitted maternal duration (right)](figures/structure_comparison.png)

## Observations

1. **Exact tie.** Every fit is within 0.01 of −2710.31. With three bins there are two free proportions, so any structure with this many parameters can fit them; the test has no power to separate structures, in either direction.
2. **The fits are not the same model.** Mean maternal protection ranges 68–164 d across seeds within a structure (infnum 102 / 144 / 164 d; agebinned 81 / 157 / 68 d); only mono is stable (100–101 d). The data do not pin the maternal duration in this window.
3. **Consequence for the confound.** The window test says nothing about data type: infnum does not lose here, but no structure could have lost. The informative tests are exp123 and a simulate-and-recover run.

## Acceptance

Usable as the Bangladesh term decomposition (a). Not usable as evidence for or against the data-type confound (b): the window leaves too few degrees of freedom. The informative version is exp123 (a surveillance site with four bins to 60 m) and a simulate-and-recover test.

## Next

- [Exp123](../123_icddrb_surveillance_structure/SUMMARY.md) (done): a surveillance dataset with an age shape closer to the cohort sites.
- Simulate-and-recover: generate case-age data from each structure and test whether the likelihood picks the generating structure at these bin counts.

## Artifacts

- `decompose.py`, `outputs/bangladesh_term_decomposition.json` — term decomposition (a).
- `uk_lt24m_case_age_dist.csv`, `run_one_seed_uk.py`, `run_one_fit.py`, `run.py`, `launch.sh` — the window fits; `analyze.py` — table and figure.
- `outputs/fits_{infage,agebinned,infnum,mono}_shape.jsonl` (3 fits each), `outputs/analysis.txt`, `outputs/run_shard{0..3}.log`.
- `figures/structure_comparison.png`.
