# Exp 124 — Symptom-structure comparison on pooled Hasso 2019 hospital case-age curves (Bangladesh, India, Malawi)

**Date:** run 2026-11-06 to 2026-11-09; written 2026-11-09.

**Question.** The cohort sites favour age_binned and the surveillance sites infnum, with site, transmission and data type aligned ([exp122](../122_cohort_loglik_term_decomposition/SUMMARY.md), [exp123](../123_icddrb_surveillance_structure/SUMMARY.md) did not settle it). Hasso-Agopsowicz et al. 2019 (PMC6736387, Table S2) gives hospital case-age curves for many sites on one method. Fitted to the same type of data for all three countries, which structure wins at each?

**Method.** `make_data.py` pools the Table S2 hospital datasets by country (n-weighted cumulative proportions), takes nine bins to 60 months, and renormalises within 0–60 m (`hasso_{country}_case_age.csv`). Pseudo-case totals: Bangladesh 7,296, India 930, Malawi 806. Four structures (infage k=14, agebinned, infnum, mono k=12) × 3 countries × 2 seeds (111, 112) = 24 fits, shape mode (multinomial on the case-age bins), exp120 ODE pipeline with each country's demography (Bangladesh 19/6, India 16/7, Malawi 35/8 per 1,000), on zebra, 26–60 min per fit, all 150 generations, no warm starts.

**Result.** Infnum is best in all three countries. In India and Malawi it sits within 0.1–0.8 logL of the saturated multinomial; the age-term structures are 4–7 below and mono is 8–12 below. In Bangladesh the infnum seeds disagree by 36 logL (−11,293.7 and −11,329.9), so its lead there is not reliable. India is the notable case: the cohort data favoured age_binned there, and the hospital curve favours infnum.

![logL minus saturated by structure, one panel per country, two seeds each](figures/hasso_structure_by_country.png)

## Observations

1. **India (N 930):** infnum −0.82 / −0.06 from saturated; agebinned −4.19 / −4.21; infage −4.23 / −4.82; mono −11.68 / −11.94. Seed spreads 0.02–0.77.
2. **Malawi (N 806):** infnum −0.09 / −0.11; infage −3.90 / −3.90; agebinned −6.39 / −6.66; mono −7.59 / −7.59. Seed spreads ≤ 0.27. Malawi agrees with the earlier exp96 selection of infnum on the QEH data.
3. **Bangladesh (N 7,296):** best seeds infnum −18.44, agebinned −40.22, infage −42.13, mono −54.36; but the second infnum seed is −54.58, which equals mono (−54.36 / −54.58) and mean maternal duration 212 d vs 108 d. The search for infnum is not converged here, so the 22-logL lead of the best seed over agebinned depends on one seed. Nothing in the Bangladesh panel reaches saturation (−18 to −55), which probably reflects heterogeneity across the pooled datasets, not a structure failing.
4. **Maternal duration differs by structure and country** (India infnum 35–49 d against agebinned 75 d; Malawi infnum 54–57 d against agebinned 89–100 d), so structures are not interchangeable for VE work without a constraint.
5. **Precision is overstated.** Table S2 is a smoothed log-logistic cumulative curve per dataset, about 2 degrees of freedom each, and the counts here are pseudo-counts built from sample sizes. Nine bins and 12–14 parameters mean near-saturation is easy, and logL differences of 4–7 at N ≈ 900 should not be read as likelihood-ratio evidence. Only the ordering (infnum best, mono worst in India and Malawi) is informative.
6. **Against the data-type confound.** The cohort sites favoured age_binned and these hospital curves favour infnum for the same countries, which fits data type or severity selection as the driver, and not site. It conflicts with exp123, where icddr,b hospital surveillance favoured the age terms (infnum −7.3). Those two surveillance datasets, both Bangladesh hospital data, disagree, and I cannot say which reflects the age shape and which the dataset construction.

## Acceptance

Usable as evidence that, with cohort-free data of one type, infnum is the best-supported structure in India and Malawi (consistent with Malawi's earlier choice), and that the cohort-site preference for age_binned does not carry over to hospital curves. Not usable as a Bangladesh structure choice (unconverged infnum seeds, pooled heterogeneous datasets), nor as a graded measure of evidence (pseudo-counts from smoothed curves). Two seeds per cell.

## Next

- Rerun Bangladesh infnum with more seeds or warm starts from the agebinned and best-infnum solutions to see whether −11,293.7 is the optimum.
- Simulate-and-recover at 9 bins: generate data from each structure and test whether the likelihood picks the generating one; this separates "structure identified" from "near-saturated with spare parameters".
- Hasso step 2: a joint fit across datasets with site-varying transmission, tested on the median-age gradient by mortality stratum.
- Per-dataset fits instead of country pools for Bangladesh.

## Artifacts

- `make_data.py`, `hasso2019_tableS2_hospital.csv`, `hasso_{bangladesh,india,malawi}_case_age.csv`, `hasso_per_dataset_proportions.csv` — data.
- `run_one_seed_uk.py` (country via `HASSO_COUNTRY`), `run_one_fit.py`, `run.py`, `launch_after_122_123.sh` — fits; `analyze.py` — table and figure.
- `outputs/fits_{country}_{model}_shape.jsonl` (12 files, 2 fits each), `outputs/analysis.txt`, `outputs/run_shard{0..3}.log`, `outputs/launch_after_122_123.{log,out}`.
- `figures/hasso_structure_by_country.png`.
