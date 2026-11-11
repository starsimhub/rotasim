# Exp 127 — Hasso Malawi fits with a time-series population-VE anchor

**Date:** run 2026-11-09/10; written 2026-11-10.

**Question.** The unanchored Hasso Malawi fits ([exp124](../124_hasso_hospital_age_by_site/SUMMARY.md)) imply population VE far above the detailed fits for infage and mono ([exp126](../126_malawi_impact_hasso_vs_detailed/SUMMARY.md)). Can the four structures fit the same pooled curve while matching the Ndeketa et al. 2026 interrupted-time-series reduction in <1 y RVGE, 37% (95% CI 25–47; medRxiv preprint, not peer reviewed)?

**Method.** Exp124's likelihood (nine-bin multinomial on the pooled Hasso Malawi curve) plus a Gaussian term on the <12 m symptomatic population VE (2-dose Rotarix at 6/10 wk, coverage 0.89, take 0.6, FOI ×1, no booster, m = 0.43), centred on 0.37 with σ = (0.47 − 0.25)/3.92 = 0.056 (`run_one_seed_uk.py`, mode `its`; the VE is computed with exp106's population model, same weighting as exp126). Four structures × 2 seeds (211, 212) = 8 fits on zebra, 88–150 min each. Search: popsize 12, 80 generations (each evaluation runs two population simulations, about 10 s), initial population = Latin hypercube plus the two exp124 fits of the same structure, so the seeds are not independent.

**Result.** The anchor moves infage, agebinned and mono into the target band at a shape cost of 0.3–1.3 logL; infnum cannot reach it. Fitted <12 m population VE is infage 34.1 / 46.4%, agebinned 41.6 / 41.9%, mono 32.6 / 32.6% (all inside 25–47%) and infnum 20.8 / 19.9% (below it).

![Fitted <12 m population VE against the ITS band (left) and the change in the case-age logL against exp124 (right)](figures/its_anchor_fits.png)

## Observations

1. **Shape cost of the anchor** (shape logL, exp127 minus best exp124): infage −1.3 / −1.0, agebinned −0.3 / −0.3, infnum −1.3 / −0.8, mono +1.3 / +1.3. The positive mono change means the exp124 mono fit (−1458.60) was not converged.
2. **Infnum stays below the band.** Its anchor term costs 4.2 and 4.6 logL (joint minus shape), the largest in the set, and both seeds stop at about 20%.
3. **Seeds.** Mono and agebinned seeds agree (VE 32.6 / 32.6 and 41.6 / 41.9). Infage seeds differ (34.1 and 46.4% VE; maternal duration 91 and 78 d), so infage remains weakly determined.
4. **Maternal duration** 69–92 d across fits (infage 78–91, agebinned 87–88, infnum 69–76, mono 92).
5. **Search effort is lower than in exp124** (80 against 150 generations, popsize 12 against 25); all fits ran the full 80. Convergence beyond that was not tested.

## Acceptance

Usable as the ridges for exp128. Not usable as a structure comparison: the anchor term and the shape term are summed with a Gaussian that I chose from a preprint CI, the search is reduced, and seeds share warm starts. Conditional on take 0.6 and `m = 0.43`.

## Next

- Impact and booster grid on these fits: [exp128](../128_malawi_impact_hasso_its_anchor/SUMMARY.md) (done).
- Rerun with more search effort; an alternative anchor (Pitzer 2024, <1 y 52.5%); take free.

## Artifacts

- `run_one_seed_uk.py` (exp124 copy with the `its` mode), `run_one_fit.py`, `run.py`, `launch.sh`, `hasso_malawi_case_age.csv`, `analyze.py`.
- `outputs/fits_malawi_{infage,mono,agebinned,infnum}_its.jsonl` (2 fits each), `outputs/analysis.txt`, `outputs/run_shard{0..3}.log`.
- `figures/its_anchor_fits.png`.
