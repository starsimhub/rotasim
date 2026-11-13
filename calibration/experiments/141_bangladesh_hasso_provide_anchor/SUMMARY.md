# Exp 141 — Hasso Bangladesh hospital curve refit with the PROVIDE two-window anchor, course take fixed at 0.7

**Date:** launched 2026-11-11 on zebra (3,168–3,420 s per fit); written 2026-11-12.

**Question.** [Exp136](../136_bangladesh_median_age_sweep/SUMMARY.md) found that the exp124 Hasso Bangladesh fits could not take a course take of 0.7 (maternal duration 108–212 d, maximum feasible take 0.68–0.73), that two of the four infnum seeds were unconverged, and that the Hasso-versus-cohort comparison was therefore not clean. If the Hasso curve is refitted with the PROVIDE two-window VE anchor of [exp102](../102_india_bangladesh_maternal_vaccine_interaction/SUMMARY.md) and the take fixed at 0.7, are the fits feasible, converged, and consistent with the anchor?

**Method.** [Exp132](../132_india_hasso_tn_anchor/SUMMARY.md)'s fit with Bangladesh settings (`run_one_fit.py`): pooled Hasso Bangladesh case-age curve (nine bins, 7,296 pseudo-cases), infage / agebinned / infnum / mono, seeds 401–403 (12 fits, 4 shards on zebra), two doses at 70/119 d, m = 0.43, objective = case-age multinomial logL + Gaussian terms for Year 1 (18 wk–12 m, 0.507 ± 0.0788) and Year 2 (12–24 m, 0.244 ± 0.1574), course take fixed at 0.7. Popsize 25, 150 generations, tol 1e-8. Starts: Latin hypercube plus the two exp124 Bangladesh fits of the same structure.

**Result.** All 12 fits are feasible at take 0.7 and the seeds agree within each structure (case-age logL spread ≤ 0.7, VE spread ≤ 0.011), including infnum, which is now converged (−11,294.2 to −11,294.8 on all three seeds; exp124's best was −11,293.7 and its other seed −11,329.9). The anchor is not reached by any structure: Year 1 is 0.24–0.36 for infage, agebinned and infnum (0.70 for mono), against 0.507, and Year 2 is 0.54–0.56 (0.65 for mono) against 0.244.

![Year-1 and Year-2 VE against the PROVIDE targets, case-age logL change from exp124, and maternal duration, by structure](figures/provide_anchor_fits.png)

## Observations

1. **Seeds agree.** Per-structure case-age logL spreads: agebinned 0.06, infage 0.51, infnum 0.66, mono 0.06; VE1 spread ≤ 0.011 (infnum 0.244–0.255).
2. **Case-age cost of the anchor and of take 0.7** (change from the best exp124 fit of the same structure, negative = worse): infage +0.10 to +0.61, mono −0.10 to −0.16, infnum −0.46 to −1.12 (against exp124 seed 111), agebinned −3.57 to −3.63. The VE terms themselves cost 3.6–7.4 logL (`ve_ll`, both windows summed), small against the case-age term, which is why the anchor is not met.
3. **Year-1 VE is below target for three structures:** infnum 0.244–0.255 (about 3.3 SE below 0.507), agebinned 0.359–0.360 and infage 0.357–0.358 (about 1.9 SE below). Mono is above it, 0.694–0.696 (about 2.4 SE).
4. **Year-2 VE is above target for all four:** 0.54–0.56 (about 1.9–2.0 SE above 0.244), mono 0.65 (2.6 SE). All fits give VE rising or flat from Year 1 to Year 2, while PROVIDE gives it falling by half (0.507 to 0.244). The model does not reproduce a declining VE at this take with these structures; I did not test which mechanism (waning, take heterogeneity) would.
5. **Infnum converges to the seed-111 solution of exp124, not seed 112.** First-order symptom probability 0.04–0.05, second-order 0.82–0.83, maternal duration 100–104 d (exp124 seed 111: 0.05, 0.75, 108 d; seed 112: 0.98, 0.03, 212 d). So the earlier infnum disagreement was a stuck seed, and the better basin has the short maternal duration.
6. **Maternal duration:** infnum 100–104 d, agebinned 180–182, infage 191–193, mono 213 (cohort Bangladesh fits 25–39 d). The long-duration structures need per-dose take 0.92–0.97 to reach a course take of 0.7 (infnum 0.64–0.66), presumably because doses at 10 and 17 weeks fall within maternal protection under the m = 0.43 mechanism; I did not check this directly. Their VE levels carry the doubt noted in exp136 about the vaccine skipping maternally immune stages.

## Acceptance

Usable as converged Hasso Bangladesh fits at take 0.7 (all structures feasible, three agreeing seeds each, infnum no longer ambiguous), for rerunning the exp136 grid at the common take. Not usable as fits that satisfy the PROVIDE anchor (only the Year-1 window of infage and agebinned is within 2 SE; Year 2 is not met by any), and not a structure comparison: the pseudo-counts (7,296) from smoothed curves overstate precision, so the case-age term outweighs the VE terms. Conditional on `m = 0.43`, independence across doses, the pooled four-dataset Bangladesh curve, and the take fixed at 0.7 (not fitted).

## Next

- Rerun the exp136 median-age sweep and the exp137/138 site comparison with these fits in place of exp124's Bangladesh fits (take 0.7 is now feasible), to see whether the cohort-versus-Hasso increment gap in exp136 observation 4 remains.
- Reweight the VE terms (or downweight the case-age pseudo-counts) to see what the anchor costs when it is allowed to bind.
- Test what produces the Year-2 shortfall (VE decline from Year 1 to Year 2).

## Artifacts

- `run_one_seed_uk.py` (objective helpers, Bangladesh constants), `run_one_fit.py` (one fit), `run.py`, `launch.sh`, `hasso_bangladesh_case_age.csv`, `analyze.py`.
- `outputs/fits_bangladesh_{infage,mono,agebinned,infnum}_provide.jsonl` (3 fits each), `outputs/provide_anchor_fits.csv`, `outputs/analysis.txt`, `outputs/run_shard{0..3}.log`.
- `figures/provide_anchor_fits.png` — Year-1 and Year-2 VE with target bands, case-age logL change against exp124, maternal duration, by structure.
