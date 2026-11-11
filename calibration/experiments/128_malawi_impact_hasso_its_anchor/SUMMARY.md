# Exp 128 — Malawi impact and booster on the Hasso fits with the time-series population anchor

**Date:** run 2026-11-10; written 2026-11-10.

**Question.** [Exp126](../126_malawi_impact_hasso_vs_detailed/SUMMARY.md) found that Hasso-curve fits without a vaccine anchor gave about 20 points more VE than the detailed fits (infage and mono) and reached 75% in the best case. If the Hasso fits are anchored to the Ndeketa et al. 2026 interrupted-time-series population impact ([exp127](../127_malawi_hasso_its_anchor/SUMMARY.md)), do the impact and booster results agree with the detailed fits?

**Method.** Exp126's grid unchanged (`run.py` differs only in `load()`) on the 8 exp127 fits (4 structures × 2 seeds): 1,440 runs on zebra (29 s). Results are combined in `analyze.py` with exp126's detailed (`detailed_ve`, Madhi-anchored) and unanchored Hasso (`hasso_shape`) runs. The exp127 anchor is the <12 m population symptomatic VE at coverage 0.89, take 0.6, FOI ×1 against a Gaussian centred on 37% with σ = 5.6 (95% CI 25–47, preprint, not peer reviewed). Exp127 fits start from the exp124 fits plus a Latin hypercube, popsize 12, 80 generations.

**Result.** Anchoring brings the Hasso fits close to the detailed ones and removes the 75% result. No-booster <2 y symptomatic VE (coverage 0.89, take 0.6) is 38.9 / 39.5 / 22.4 / 32.6% (infage / agebinned / infnum / mono) with the anchor, against 33.9 / 34.5 / 18.0 / 34.5% for the detailed fits and 53.9 / 32.5 / 19.1 / 56.4% for the unanchored Hasso fits. The best case stays below 75% in every anchored fit (best median 57.7%, one infage seed 65.6%). Infnum does not reach the anchor band.

![<12 m symptomatic VE against the ITS band (left), best case with the 75% line (middle) and blind booster increment (right), detailed vs unanchored vs anchored Hasso fits](figures/its_anchor_impact.png)

## Observations

1. **Fits.** The anchored fits give <12 m population VE of infage 34.1 / 46.4%, agebinned 41.6 / 41.9%, mono 32.6 / 32.6%, all inside the 25–47% band, and infnum 20.8 / 19.9%, below it. The shape-term cost of the anchor is ≤ 1.3 logL against exp124 (infage −1.3 / −1.0, agebinned −0.3, infnum −1.3 / −0.8). Mono's shape logL is higher than exp124's (−1457.26 against −1458.60), so the exp124 mono fit was not fully converged.
2. **No-booster VE, coverage 0.89, take 0.6, <2 y symptomatic (anchored Hasso / detailed / unanchored Hasso):** infage 38.9 [33.4, 44.3] / 33.9 / 53.9; agebinned 39.5 [39.4, 39.6] / 34.5 / 32.5 [25.1, 39.8]; infnum 22.4 / 18.0 / 19.1; mono 32.6 / 34.5 / 56.4. The anchored values sit 5 points above the detailed ones at most (4.4 for infnum).
3. **Best case, <2 y symptomatic, coverage 0.89, FOI ×0.7 / ×1 (anchored Hasso / detailed):** infage 56.4 [47.1, 65.6] / 53.5 against 42.2 / 41.3; agebinned 57.7 / 53.9 against 48.5 / 46.6; infnum 38.8 / 37.2 against 48.3 / 47.2; mono 46.2 / 44.4 against 43.8 / 42.4. The unanchored Hasso infage and mono reached 76.1 and 74.6 (×0.7); anchored they reach 56.4 and 46.2. The 75% target is not reached.
4. **Booster.** Blind 9-month booster increment on <2 y symptomatic VE, primary 0.664: anchored Hasso +19.3 (infage), +23.5 (agebinned), +20.0 (infnum), +18.0 (mono); detailed +18.3, +19.2, +22.8, +17.7. At primary 0.89 with a blind booster, VE is 56.9 / 62.2 / 41.5 / 49.8% (anchored) against 50.8 / 52.4 / 39.5 / 51.3% (detailed). Rule order has blind first and series then none last in every cell; anydose and primcov trade places.
5. **Infage is still weakly determined.** The anchored infage seeds span 34.1–46.4% for <12 m VE and 33.4–44.3% for <2 y (no booster); the detailed infage fit has a spread of 0.2.
6. **Infnum cannot reach the band at take 0.6.** Its anchored VE is about 20% against a band of 25–47%. At the highest feasible take (0.8–0.85) its best-case VE is 37.2–38.8%, so the miss depends on the take pin at 0.6, which the anchor and the model trade off against. Whether this counts against infnum is not established here.

## Acceptance

Usable as evidence that, with a population-level anchor, the Hasso-curve fits give impact and booster results within about 5 points of the detailed fits for VE and about 5 points for booster increments, and that the 75% target is not reached either way. Not usable as a Malawi VE estimate: it relies on one external anchor (a preprint, 37% for <1 y), a take pinned at 0.6, a reduced search (popsize 12, 80 generations, warm-started, so the two seeds are not independent) and two seeds per cell. Pitzer et al. 2024 report a higher under-1-year overall effectiveness (52.5%, 50.1–54.9), which would pull these fits up; the choice of anchor affects the answer.

## Next

- Rerun with the Pitzer 2024 under-1-year figure (or both anchors) as a sensitivity check.
- Refit the detailed data with the same population anchor to see how far its VE moves.
- Repeat with take as a free parameter, since anchor and take trade off; run the India and Bangladesh equivalents.

## Artifacts

- `run.py` — exp126 grid on the exp127 ridges; `analyze.py` — tables and figure (reads exp126's `raw_results.jsonl` too).
- `outputs/raw_results.jsonl` (1,440 runs), `outputs/ve_results_all.csv` (anchored, detailed and unanchored runs together), `outputs/analysis.txt` (all numbers quoted), `outputs/run_exp128.log`.
- `figures/its_anchor_impact.png`.
