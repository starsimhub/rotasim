# Exp 103 — Population impact and booster on the maternal-track ridges (Malawi, India)

**Date:** 2026-10-27.

**Question.** [Exp101](../101_malawi_maternal_vaccine_interaction/SUMMARY.md) and
[exp102](../102_india_bangladesh_maternal_vaccine_interaction/SUMMARY.md) changed the cohort
vaccine mechanism (a dose advances the order counter in maternally-immune infants at `p_M = 0.43·p_U`;
the take is a **course** take, independence across doses) and refit Malawi and India. The earlier
population-level impact and booster results (exp98 Malawi; exp84/87 India) used the old mechanism.
What do the herd-inclusive impact and booster numbers become on the new ridges? Bangladesh is
excluded (its VE anchors still do not fit; exp102). Malawi: exp101 infnum+age ridge (6 seeds),
2-dose Rotarix at 6/10 wk, course take 0.6. India: exp102 TN, Nair and Chaudhary ridges (6 seeds
each), 3-dose at 6/10/14 wk, each seed's own fitted course take.

**Result.** Malawi population impact under the new mechanism is about double the old one: <2y symptomatic
VE 53% [34, 54] at take 0.6, coverage 0.89 (exp98 infnum: 26% [25, 32]; age_binned: 14%), with the
fits splitting into two clusters (≈53% and ≈34%). A 75% <2y target is still not reached in Malawi (max 73%),
partly because course take above ~0.78 is infeasible at `m = 0.43` with ~3 months of maternal immunity.
India's no-booster impact is close to the old numbers (6-23m, coverage 0.664: TN 41%, Nair 58%, Chaudhary
60%; old TN 45%, Nair 54%), but the 75% target now needs a course take of 0.90–0.98, above the fitted
0.67–0.89. The 6-month booster adds 18–29 points everywhere, with India TN's increment larger than before
(26 vs 21 points at booster take 0.85).

![VE vs take for Malawi and India; booster increment, new vs old mechanism](figures/impact_booster_new_vs_old.png)

## Method

One generic, vectorised population model (`pop_model.py`) replaces the per-site exp62/90/95 (3-dose),
exp98 (2-dose) and exp68/84/87 (booster) models. Same mechanics (fine <6m sub-bins at the dose ages
with a doses-received axis, coverage cascade `C_j = cov^(1/2^(n−j))`, dose-history-blind booster at 6 or
9 months, same-layout coverage-0 unvaccinated reference), plus the exp101 maternal tracks. Per-dose `p_U` is
solved per fit from its own maternal duration so the course take equals `T`. Grid (`run.py`, zebra, 4,236
runs in 226 s): coverage {0.40, 0.664, 0.85 (+0.89 Malawi)} × course take 0.40–0.98 (+ each India seed's fitted
take) × FOI {×1, ×0.85, ×0.7}; booster take 0.75–0.95, timing 6/9 mo, FOI ×1, booster coverage = primary
coverage.

**Validation** (`outputs/validate.txt`): with the maternal mechanism off and the old per-dose take, the model reproduces exp98's Malawi
infnum result (relative difference 1e-15) and exp87's India booster results at 6 and 9 mo (3e-12, 7e-12);
mass balance holds with the mechanism on (residual 6e-13); the fitted `p_U` and maternal duration match the
fit files; and a direct-VE check (1% of infants fully vaccinated, so negligible herd effect) gives 0.366 for
Malawi seed 20260817 against the cohort fit's 0.382.

## Observations

1. **Malawi impact roughly doubles** relative to exp98 (take 0.6, coverage 0.89, FOI ×1; symptomatic VE,
   median [min, max]): <6m 58 [31, 63], 6-11m 56 [35, 58], 12-23m 45 [35, 47], 24-35m 33 [26, 36],
   36m+ 16 [−8, 25], <2y 53 [34, 54]. All-infection VE is lower (<2y 31 [25, 46]) most likely because infnum+age's symptom
   structure concentrates symptoms in first infections, which the vaccine advances past (not tested separately).
2. **Two Malawi clusters, as in exp101.** The four seeds whose order-2+ symptom multipliers are ~0 (cohort VE
   0.58–0.59) give <2y 52–54%; the two seeds with order-2 multiplier ~0.9 (cohort VE 0.38) give 34–35%. The
   higher cluster reflects the first-infection-only artifact (exp101 obs. 4). The ≈34% value is the cleaner
   estimate; it is still above exp98's 26%.
3. **Malawi 75% target not reached; take is capped.** The best case (coverage 0.89, FOI ×0.7) reaches
   <2y 73%, at the highest feasible course take (0.75). Takes of 0.80+ are infeasible for every seed
   because maternal immunity (90–100 d) with `m = 0.43` limits the achievable course take to ~0.78 even if every
   unprotected infant takes. The Malawi ceiling is therefore partly a consequence of the `m` and duration assumptions.
4. **India no-booster impact is close to the old numbers, for different reasons.** Coverage 0.664, 6-23m:
   TN 41 [40, 42], Nair 58 [56, 60], Chaudhary 60 [59, 63] (symptomatic ≈ all-infection, since the India symptom
   model is age_binned). Old (exp84/87, per-dose 0.6 ×3 doses): TN 44.9, Nair 54.0. The new fits have a lower take
   (0.67–0.73 TN vs the old course ≈0.94) but stronger second-infection protection (`sus_r2` 0.06–0.21 vs
   0.69–0.96), and the two roughly offset.
5. **The 75% target needs a course take of 0.90–0.98 in India** (smallest swept take reaching 75% in 6-23m at
   coverage 0.85: 0.95 TN, 0.90–0.95 Nair and Chaudhary; at coverage 0.664: 0.95–0.98). The fitted takes
   are 0.67–0.89, so at the fitted take 75% is not reached at coverage 0.85 (6-23m: TN 46–48%, Nair 64–67%, Chaudhary 66–70%);
   it needs a take above the fitted range (<2y 86–92% at take 0.98, coverage 0.85).
6. **Booster increments are larger for India TN than before and similar elsewhere.** At 6 mo, coverage 0.664, booster take
   0.85, all-infection 6-23m VE: India TN 41% → 68% (increment 26.3 [25.8, 28.3] pts; old 20.7), Nair 58 → 80 (22.7;
   old 20.2), Chaudhary 60 → 81 (21.8), Malawi 24 → 44 (20.6 [18.4, 26.7]; at coverage 0.89 26.8). The 9 mo
   timing is ~1–2 points lower than 6 mo in every site. The increment grows with booster take by ~0.25–0.3 pts per 0.01
   (all sites). The ridge-dependence seen in exp87 (Nair 8–10 pts above TN at baseline, equal increments) is
   now reversed for the increment: TN's is larger, most likely because its lower take leaves more non-responders for the
   booster to reach (not tested separately).
7. **Dose-history blindness unchanged.** The booster still applies at the age boundary to all children
   regardless of primary doses (exp86 showed a small effect for India); not re-tested here.

## Acceptance

Usable as the updated impact and booster results for Malawi (infnum+age) and India (TN, Nair, Chaudhary),
conditional on: (a) `m = 0.43` fixed and the assumption that the VE-fitted India takes are the effective
protective response (not seroconversion); (b) Malawi's two symptom-structure clusters being reported
separately, with the ≈34% cluster the cleaner; (c) the old exp98 and exp84/87 numbers being superseded (their
SUMMARYs left unedited). Bangladesh impact and booster results (exp88-95) remain on the old mechanism and are
not updated here.

## Next

- Bangladesh impact/booster once its VE-anchor fit is resolved (exp102).
- **[Done for `m`, see [exp104](../104_m_sensitivity_population_impact/SUMMARY.md).]** Sensitivity to `m` (0.25 / 0.70 / 1.0). The booster is a single dose assumed more immunogenic than the primary doses, so its take is swept over 0.75–0.95 by design
  (increment moves ~0.25–0.3 pts per 0.01 of booster take).
- Apply the planned MMR booster-coverage proxy (memory: booster coverage via MMR proxy) instead of reusing primary
  coverage.
- Age-shift test for Malawi under the new ridge (exp98 failed it for both old structures).

## Artifacts

- `pop_model.py` — generic population model with maternal tracks, per-course take, booster; `run.py` — grid
  runner; `validate.py` / `outputs/validate.txt` — reduction and consistency checks; `analyze.py` — tables and figure.
- `outputs/raw_results.jsonl` (4,236 runs, 360 infeasible Malawi takes ≥0.80), `outputs/ve_results.csv` (VE by
  bin, take, coverage, FOI, outcome), `outputs/booster_increment.csv`, `outputs/analysis.txt` (all numbers quoted
  above), `outputs/run_exp103.log`.
- `figures/impact_booster_new_vs_old.png` — left, Malawi <2y symptomatic VE vs course take (new seeds vs old exp98
  median); middle, India 6-23m VE vs take with fitted ranges shaded; right, booster increment vs booster take, new vs
  old India.
