# Exp 102 — India and Bangladesh: maternal-track vaccine mechanism and per-course take

**Date:** 2026-10-26 (fits run 2026-10-23 to 2026-10-24 on zebra).

**Question.** [Exp101](../101_malawi_maternal_vaccine_interaction/SUMMARY.md) changed the cohort
vaccine so a dose advances the infection-order counter in maternally-immune infants (take
`p_M = m·p_U`, `m = 0.43` fixed) and read the pinned take as seroconversion after the **full
course** under independence across doses. Do India (Tamil Nadu, Nair, Chaudhary anchors) and
Bangladesh (age_binned, infnum) still meet their VE anchors once the same mechanism and reading are
applied? Both sites have short fitted maternal immunity (26–34 d), so the maternal-track change is
small there; the large change is per-dose → per-course (see below). See [README](README.md).

**Result.** India refits match their anchors (TN 0.34–0.36 vs 0.355; Nair 0.51–0.54 vs 0.54) with
fitted course takes of 0.67–0.73 (TN), 0.82–0.85 (Nair) and 0.83–0.89 (Chaudhary), all well above
the measured 3-dose IgA seroresponse of 24–35%. Chaudhary's age gradient (66% at 3.7–11 m, 35% at
12–23 m) is **not** reproduced (model 0.53–0.56 and 0.54–0.60). Bangladesh at course take 0.6 cannot
reach Year-1 VE 0.507 (0.23–0.30 age_binned, 0.26–0.27 infnum; exp94 had 0.43–0.48 / 0.42–0.45), at a
cost of ~3–6 (age_binned) and ~6 (infnum) log-units of joint fit.

![India course take vs anchors, Chaudhary VE by age, Bangladesh VE vs exp94](figures/site_refits.png)

## What changed relative to exp83/85/94

1. Maternal tracks (take `p_M = 0.43·p_U` in maternally-immune infants) — small effect here, since
   only 8–25% of infants are still maternally immune at the first dose (exp100 table).
2. **The pinned take is now a course take.** India's old 0.6 was applied to each of three doses
   (course ≈ 0.94); Bangladesh's 0.6 to three doses at 42/70/98 d. The corrected Bangladesh schedule is
   the PROVIDE one (70/119 d, two doses) with course take 0.6, and independence across doses.
   For India the course take is a free 13th parameter with prior N(0.5, 0.25) and a floor at the
   anchor's lower VE bound (0.28 TN, 0.43 Nair, 0.48 Chaudhary).
3. Items 1–2 matter for the *same fitted parameters* before refitting: with the exp94 parameters
   and course take 0.6, Bangladesh VE falls from 0.42–0.48 to 0.08–0.20 (Year 1) and
   0.39–0.60 → 0.22–0.27 (Year 2); India TN from 0.35–0.36 to 0.10–0.13
   (`outputs/sites_diagnostic.txt`).

## Observations

1. **All 30 fits completed** (India 3 anchors × 6 seeds; Bangladesh 2 models × 6 seeds, all rc=0).
2. **India: take and VE.** Fitted course take 0.67–0.73 (TN), 0.82–0.85 (Nair), 0.83–0.89
   (Chaudhary); VEs at the anchors above; joint logL −265.2 to −265.6 (TN), −265.7 to −266.2
   (Nair), −267.7 to −268.0 (Chaudhary), within ~1 log-unit of exp83/85's −264.5 to −265.2.
   The measured IgA seroresponse for these vaccines (Rotavac 24%, Rotasiil 35% after 3 doses) is far
   below the fitted course take, and the in-model VE cannot exceed the course take, so seroresponse
   is not the take the model needs. Take is therefore a nuisance parameter that VE (not
   immunogenicity) sets; it is weakly pulled by the prior (0.5) but all three anchors want more.
3. **India: susceptibility ridge moved.** `sus_r2` was 0.69–0.96 (TN, exp83) and 0.27–0.52
   (Nair, exp85); now 0.06–0.21 and 0.02–0.08. `sus_r3` 0.08–0.39 (TN) and 0.01–0.87 (Nair).
   Because a higher take now delivers more of the VE, the second-infection protection no longer
   has to be weak. The TN and Nair `sus_r2` ranges, non-overlapping in exp85–87, now nearly meet
   (~0.06–0.08). Seeds still spread across a wide `sus_r3` (non-identified).
4. **Chaudhary age gradient not captured.** Two windows (≥16 wk–12 m target 0.66, 12–24 m target
   0.35): model 0.53–0.56 and 0.54–0.60. Both are inside their 95% CIs (43–80%; −5–60%), the
   second at its upper edge. The model has no mechanism that makes VE fall with age, so the younger
   window is matched at the older window's expense; the likelihood only weakly penalises the flat
   profile because the 12–23 m CI is wide.
5. **Bangladesh Year-1 VE is out of reach at course take 0.6.** Year 1 0.23–0.30 (age_binned)
   and 0.26–0.27 (infnum) against 0.507 ± 0.079; Year 2 0.26–0.38 and 0.35–0.41 against
   0.244 ± 0.157 (fine). The fits sit at `sus_after_1 ≈ 0.98–1.00`, meaning the optimiser has
   removed all first-infection protection and is spending its freedom on `sus_r2` (age_binned
   0.12–0.26, was 0.32–0.62; `sus_r3` 0.01–0.63, was 0.00–0.90). Joint logL: age_binned −193.1 to
   −190.1 (exp94 −187.2 to −185.9); infnum −210.8 to −210.3 (−204.7 to −204.2). Natural-history
   logL alone is also lower (best −186.0 vs −184.0; −205.2 vs −201.9), so part of the cost is the
   fit, not just the VE.
6. **Why Bangladesh misses and India does not.** India's take is free (0.67–0.89); Bangladesh's is
   pinned at 0.6 by three Bangladeshi Rotarix seroconversion trials (56–67%). With the course at
   0.6 the fits could not close the Year-1 gap even with `sus_after_1` at ~1 (obs. 5). The
   reading of the pin as full-course take is what costs Bangladesh; previously each dose took
   independently at 0.6 (course ≈ 0.94–0.98).
7. **Dose-dependence check (one-dose/two-dose ratio, `outputs/one_dose_ratio.txt`).** Malawi
   0.41–0.57, Bangladesh Year 2 0.48–0.56 (Year 1 0.39–0.47 for age_binned; infnum Year 1 is
   near zero VE so the ratio is unstable: −0.05 to 0.29), against the VIMC anchor of 0.57 and Ecuador
   > 0.5. Independence is slightly low but not rejected. India (3-dose) first-dose-only gives
   0.17–0.28, not comparable to the 2-dose anchors.

## Sensitivity: Bangladesh with a free course take

Same worker as above but the course take is a 13th parameter, prior N(0.5, 0.25), floor 0.353 (lower 95% bound of the Year-1 VE target), mirroring India (`make_bd_freetake_workers.py`; 6/6 seeds per model, all rc=0; outputs `outputs/seed_runs_bd_{age_binned,infnum}_freetake.jsonl`).

| | course take | Year 1 VE (0.507) | Year 2 VE (0.244) | joint logL | nh logL |
|---|---|---|---|---|---|
| age_binned, free | 0.74–0.93 | 0.35–0.44 | 0.39–0.48 | −189.1 to −187.0 | −186.3 to −184.4 |
| age_binned, 0.6 | 0.6 | 0.23–0.30 | 0.26–0.38 | −193.1 to −190.1 | −187.1 to −186.0 |
| infnum, free | 0.95–0.99 | 0.43–0.46 | 0.44–0.56 | −206.6 to −205.4 | −202.6 to −202.2 |
| infnum, 0.6 | 0.6 | 0.26–0.27 | 0.35–0.41 | −210.8 to −210.3 | −205.8 to −205.2 |

- Freeing the take recovers most of the lost fit (about 3 log-units for age_binned, 4–5 for infnum; exp94's old-mechanism joint was about −187 and −204.5) and moves Year 1 to within ~1–2 SE of 0.507, but does not fully reach it.
- The cost is Year 2: infnum overshoots its 0.244 ± 0.157 target (0.44–0.56), and infnum sits at the 0.99 bound, so Year 1 still wants more take than the model can give.
- **Interpretation (AK):** seroconversion generally understates protective response, so the Bangladesh trial figure (56–67%) is better read as a **lower bound** on the protective take than a point value. Together with India (fitted 0.67–0.89 vs 24–47% measured) this argues for using the seroconversion figure as a floor or prior, not a pin. The vaccine effect is already leaky in this model (a taking dose advances the order counter, so responders get only the partial `sus_after_*` / order-multiplier protection of a natural infection); "take" is only the fraction of infants who respond, and VE ≤ take because non-responders get nothing. Whether Bangladesh's wanted take of 0.74–0.99 is plausible as a protective-response fraction is untested; VE cannot separate a high responder fraction from stronger per-responder protection (note the fits set `sus_after_1` ≈ 1, so all first-dose protection comes through the symptom multipliers).
- Consequence for downstream work: Bangladesh and India ridges that rest on a take pin of 0.6 (exp88–95) should be compared against these free-take ridges before reuse.

## Acceptance

India: usable as an updated ridge under the new mechanism (anchors met, ridge shifted as in obs. 3),
with the take reported as a VE-set nuisance parameter, not an immunogenicity estimate, and with the
Chaudhary age gradient flagged as unmodelled. Bangladesh: usable only with the caveat that Year-1 VE
is not met; any impact claim should be read against that miss. Downstream per-site conclusions
(exp88–95 impact/booster; exp97–99) remain conditional on the old mechanism until re-run on these
ridges.

## Next

- **Bangladesh free-take sensitivity:** done (section above). Open: reconcile take 0.74–0.99 with the
  trial seroconversion (56–67%) through the responder-fraction/per-responder-protection split (e.g. let responders' protection vary with dose, or a take that is not the same for susceptibility and symptoms).
- Sensitivity at `m` = 0.25 / 1.0 and course take 0.43 (shared with exp101 Next).
- Chaudhary partial-series VE (Tables S3/S4) to inform dose dependence; the age gradient may need
  an age-dependent take or waning of vaccine protection.
- Propagate to the population-level ODE vaccine models and rerun exp98-style impact analyses on
  the new ridges (Malawi infnum+age, India, Bangladesh).

## Artifacts

- `outputs/seed_runs_india_{tn,nair,chaud}_m043.jsonl`, `outputs/seed_runs_bd_{age_binned,infnum}_m043.jsonl`
  — per-seed best parameters, joint and natural-history logL, VE (India `ve` list per window; Bangladesh
  `ve_y1`/`ve_y2`), course take (India), wall time.
- `outputs/sites_diagnostic.{jsonl,txt}` — no-refit VE for the exp83/85/94 parameters under the new
  mechanism (obs. 3 numbers; self-tests included).
- `outputs/one_dose_ratio.{jsonl,txt}` — one-dose vs two-dose VE (obs. 7).
- `figures/site_refits.png` — `plot_results.py`; left, India fitted course take vs anchor VE and
  seroresponse; middle, Chaudhary model VE vs data by age window; right, Bangladesh Year 1/Year 2 VE
  vs exp94 and targets.
- `maternal_common.py`, `cohort_india_maternal.py`, `cohort_bd_*_maternal.py` — maternal tracks and
  course-take solver (built by `make_maternal_models.py` from the exp83/92 models; self-tests
  reproduce the source models to ~1e-9 when `take_M` is None and conserve mass).
