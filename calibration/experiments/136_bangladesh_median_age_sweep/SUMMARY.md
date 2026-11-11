# Exp 136 — Bangladesh: VE and booster increment against median age of first infection (natural history fixed)

**Date:** run and written 2026-11-11 (locally; 717 s plus a 328 s add-on for take 0.65).

**Question.** [Exp135](../135_india_median_age_sweep/SUMMARY.md) showed for India that the booster increment is mostly a function of the median age of first infection, and that the cohort and Hasso fits differ because they imply different infection ages. Does the same hold for Bangladesh, with the trial coverage convention (primary coverage 1.0, since there is no post-rollout population data)?

**Method.** Exp135's design with Bangladesh settings: 2-dose 6/10 wk, births 19 / deaths 6 per 1,000, primary coverage 1.0 (no sweep), MCV1 0.96 (WUENIC 2024–2026), booster take 0.85, blind and series rules at 6 and 9 months, `base_beta` multiplied by 0.25–4. Ridges: the exp102 Bangladesh cohort fits (`bd_age_binned_m043`, `bd_infnum_m043`, 6 seeds each, PROVIDE two-window anchor, natural immunity fitted) and the exp124 Hasso Bangladesh fits (agebinned, infnum; 2 seeds each, no VE anchor). Course take 0.7 and 0.8; take 0.65 added after the first pass (see observation 3). 3,520 runs (`run.py`). The x axis is the median age of first infection in the unvaccinated model at each FOI, as in exp135; outcome is <2 y symptomatic VE.

**Result.** The Bangladesh cohort fits sit at a much younger infection age than the India cohort fits (median first infection 6.7–6.9 months for age_binned and 7.9–8.1 for infnum at FOI ×1, against about 20 in India), and on them the booster adds +27 to +28 points (9-month blind, take 0.7, no-booster VE 36–37%) with age_binned, and +16 to +28 with infnum. The Hasso Bangladesh fits cannot be run at take 0.7 or 0.8 and give lower, widely scattered increments, so the cohort-versus-Hasso comparison is not clean.

![Bangladesh, coverage 1.0: no-booster VE, blind 9-month booster VE and increment against median age of first infection, takes 0.65, 0.7 and 0.8](figures/median_age_sweep_cov100.png)

## Observations

1. **Cohort fits, FOI ×1, take 0.7 (9-month blind increment / no-booster <2 y VE):** age_binned seeds 1, 3, 4, 5, 20260817: +27.2 to +27.8 / 36.3–37.5%; seed 2: +21.9 / 29.9%. Infnum: +28.0, +24.1, +26.1, +18.9, +26.6, +15.9 (seed 2) / 32.5–37.7% (seed 2 29.8%). At take 0.8 and 12 months median age: age_binned VE 47.9%, increment +28.8; infnum 46.1%, +25.2. The 6-month booster adds 3–5 points more than the 9-month one on the age_binned fits (+32 against +27.8 at ×1, take 0.7).
2. **Age_binned and infnum cohort fits agree on VE and differ in increment spread.** At equal median age the no-booster VE differs by 1–3 points (take 0.7, 12 months: 39.3 against 37.8). The infnum increments span 22–31 points at 12 months across seeds, against 30–31 for age_binned. Infnum seeds 2 and 5 are the low ones.
3. **Hasso Bangladesh fits cannot reach take 0.7 or 0.8.** Their fitted maternal duration is 182–186 d (agebinned) and 108 and 212 d (infnum seeds 111 and 112), against 25–39 d in the cohort fits, and the maximum feasible course take is 0.68 (agebinned, infnum 112) and 0.73 (infnum 111). All Hasso runs at 0.7 and 0.8 are infeasible except infnum seed 111 at 0.7. That is why 0.65 was added; every ridge is feasible there.
4. **Take 0.65, FOI ×1 (median first infection, no-booster VE, 9-month increment):** Hasso agebinned seeds 111 / 112: 8.2 / 9.4 months, 27.3 / 46.6%, +15.7 / +21.1; cohort age_binned: 6.7–6.9 months, 26.9–33.9%, +22.3 to +28.4. At matched median age 12 months the Hasso agebinned increment is 23.3 against 31.6 for the cohort (n = 2 seeds against 6, the two Hasso seeds differ by about 20 points in VE). Unlike India, matching on median age does not close the gap.
5. **Hasso infnum seeds are not comparable.** They are the unconverged fits of exp124 (36 logL apart) and are structurally different: seed 111 has first-infection symptom weight 0.05 and second-infection 0.75 (median first infection 5.8 months, VE 23.9%, increment +27.0); seed 112 has 0.98 and 0.03 (11.6 months, no-booster VE 69.4%, increment +16.5). They are plotted as separate lines and not averaged.
6. **Same shape as India.** Increment and VE rise steeply below a median first-infection age of about 6 months and flatten above a year in every fit; cohort age_binned at take 0.7 gives increments of 20.9 / 25.4 / 27.9 / 30.9 / 33.2 points at 4 / 6 / 8 / 12 / 20 months (`outputs/matched_age.txt`).

## Acceptance

Usable as the Bangladesh counterpart of exp135 for the cohort fits: given their fitted natural immunity, the booster increment at coverage 1.0 is about 20–34 points depending on the infection age, and about 27–28 at the fitted age. Not usable for the Hasso comparison: three of the four Hasso fits cannot take the common take, the other results are at take 0.65 with two seeds, and two of the four are unconverged. The Hasso fits' long maternal duration also puts them in the regime where the model's vaccine skips maternally immune stages (the issue noted for Malawi), so their VE levels are doubtful independently of structure; this was not tested here. The cohort ridges were fitted with take pinned and the PROVIDE anchor (Y1 0.507) at their own take, so their VE at take 0.7 (36–37%) is below that anchor. Conditional on the exp103/106 population model, `m = 0.43`, FOI changed by one multiplier with no refit, and coverage 1.0 as a trial setting (not a rollout estimate).

## Next

- Refit Hasso Bangladesh with the PROVIDE two-window anchor and a converged infnum (exp124's infnum seeds are unconverged), with the take fixed at 0.7 so the maternal duration is constrained, then rerun this grid.
- Test whether the Hasso increment gap in observation 4 comes from the long maternal duration (vary maternal duration with natural immunity fixed).
- Add an infection-timing target to the Hasso fits (MAL-ED Bangladesh first detected infection) to constrain median age of first infection.

## Artifacts

- `run.py` — runner (exp135 with Bangladesh ridges and settings); `analyze.py` — tables and figure.
- `outputs/raw_results.jsonl` (3,520 runs), `outputs/median_age_sweep_ve.csv`, `outputs/analysis.txt` (all numbers), `outputs/matched_age.txt` (interpolated at 4–20 months), `outputs/run_exp136.log`.
- `figures/median_age_sweep_cov100.png` — rows: course take 0.65, 0.7, 0.8; columns: no-booster VE, blind 9-month booster VE (same y axis as left), increment (9 months solid, 6 months dashed). Vertical dashed lines (added later) mark each fit's own median age of first infection at FOI ×1 (9-month layout, so it lands on the ×1 point of the solid curves; the 6-month layout gives values about 0.3–0.6 months older), coloured by group; the two Hasso infnum seeds sit at 5.8 and 12.3 months.
