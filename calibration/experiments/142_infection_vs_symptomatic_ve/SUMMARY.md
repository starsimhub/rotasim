# Exp 142 — Infection vs symptomatic VE after introduction, and the age distribution of infections before and 5 years after

**Date:** run and written 2026-11-11 (locally, 146 s).

**Question.** A colleague asked whether the reduction in severe disease can be explained by an infection-blocking vaccine or needs a symptom-blocking one. In this model the vaccine acts only on susceptibility (course take); P(symptomatic | infection) depends on age and infection order and has no vaccine term. So what does the model predict for the reduction in all infections against symptomatic disease, and how does the age distribution of infections change about 5 years after introduction?

**Method.** The 36 fits of [exp138](../138_site_ve_distribution/SUMMARY.md) (India 14, Bangladesh 12, Malawi 10; cohort, surveillance and Hasso-curve fits) with the site settings of exp138. Each fit starts from its unvaccinated steady state (60 y, constant FOI), the primary series is introduced at coverage 0.85 (second scenario: plus the blind 9-month booster, take 0.85, MCV1 coverage), and the ODE runs 6 y with snapshots every 0.5 y, next to the unvaccinated counterfactual. Course take 0.7 for every fit ("common") and each fit's own fitted take (Malawi pinned 0.6). VE is 1 − incidence ratio to the unvaccinated state for ages <2 y, population-weighted, for all infections and for symptomatic infections. `run.py`, `analyze.py`.

**Result.** The model's symptomatic VE is essentially its infection VE. At year 5, take 0.7, the median residual-risk ratio (1 − symptomatic VE)/(1 − infection VE) is 0.89 (Malawi), 1.03 (Bangladesh) and 0.99 (India) for the primary series, 0.91 / 1.02 / 0.98 with the booster; symptomatic VE exceeds infection VE by about 8 points at most (Malawi), and is lower than it in Bangladesh. Age distribution: with the primary series alone the share of infections in each age bin <36 m moves by at most 2 points; with the booster, the share of <6 m infections rises 5–6 points, 6–8 m 3–4 points, and 9–11 m and 12–23 m fall 3–5 points (the booster removes older infants' infections), so there is no age shift towards older children in the model.

![<2 y VE against all infections (dashed) and symptomatic disease (solid) by year since introduction](figures/ve_infection_vs_symptomatic_time.png)

![Year-5 symptomatic against all-infection VE, common and fitted take](figures/ve_infection_vs_symptomatic_year5.png)

![Age distribution of infections before and 5 years after introduction](figures/infection_age_distribution_before_after.png)

## Observations

1. **Year-5 <2 y VE, common take 0.7, median [min–max] (infection / symptomatic):** primary only: Malawi 32.6 [28.8–46.2] / 41.1 [26.6–47.3]; Bangladesh 29.3 [17.9–30.8] / 25.1 [12.1–30.5]; India 44.6 [30.0–49.8] / 45.0 [26.5–50.7]. With booster: Malawi 51.4 / 57.0, Bangladesh 55.2 / 52.2, India 70.2 / 70.7 (`outputs/analysis.txt` has ranges and the fitted-take rows).
2. **The gap is small and its sign differs by site.** Symptomatic VE is higher than infection VE only in Malawi; in Bangladesh it is 3–4 points lower; in India it is the same. I have not diagnosed why; plausible but untested explanations are that vaccination moves infections to later orders and ages, which lowers their symptomatic probability in the Malawi fits (infnum-type order effects) and raises it in the Bangladesh age-binned fits (symptom weight rising with age). Fitted-take results agree (ratios 0.91 / 1.03 / 0.99 primary).
3. **Therefore the model needs no symptom-blocking.** Every symptomatic VE here, including the 25–45% primary and 52–71% booster values, comes from infection blocking by take plus the age and order structure of symptoms. It is a statement about this model, not about the vaccine: a structure with a vaccine effect on severity would be a different model, and the data fitted (anchors are symptomatic VE) cannot distinguish them.
4. **Plateau.** With constant FOI, VE reaches its plateau after about 2 years (first-year values are 3–10 points lower), so year 5 is the plateau. No secular FOI decline is included.
5. **Age distribution.** Share of infections in <36 m children that fall under 24 m: before / year 5 primary only Malawi 88.7 / 87.3%, Bangladesh 79.3 / 78.5%, India 82.2 / 80.0%. Share of <12 m among <24 m infections with the booster: Malawi 71 → 76%, Bangladesh 61 → 67%, India 62 → 66%.
6. **Adult infections dominate in some fits.** Infections at 36 m+ are 9% (Malawi), 78% (Bangladesh) and 44% (India) of all infections, driven by `sus_r3` (reinfection susceptibility), which the age data do not constrain. The figure normalises within children <36 m for that reason.

## Acceptance

Usable as the model's answer to the infection-blocking versus symptom-blocking question: with no symptom term, symptomatic VE tracks infection VE within about 8 points. Not usable as evidence about the real vaccine mechanism, because the model has no alternative mechanism to compare against and the symptomatic anchors were fitted with this structure. The vaccine is assumed to act on susceptibility only, with the maternal-track mechanism and independence across doses. "All infection" includes asymptomatic and reinfections, whose detection in real cohorts is partial. Constant FOI, coarse age bins (adults lumped into 36 m+), no herd-effect age shifts beyond what the ODE produces, ODE fits that differ in `sus_r3`, Bangladesh Hasso fits absent at take 0.7.

## Next

- Add a direct symptom-blocking parameter (P(symptomatic | infection) multiplied for vaccinated infections) and refit with the symptomatic VE anchor, to see how well the data separate the two mechanisms (cohort all-infection VE data would be needed to constrain it).
- Compare with published all-infection VE (e.g. seroconversion-based or cohort infection VE) per site.
- Repeat the age distribution with a declining FOI (exp140 machinery) and with finer bins above 36 m.

## Artifacts

- `run.py` (runner, 180 runs), `analyze.py` (tables, figures); `outputs/raw_results.jsonl`, `outputs/infection_vs_symptomatic_ve.csv`, `outputs/analysis.txt`, `outputs/run_exp142.log`.
- `figures/ve_infection_vs_symptomatic_time.png` (rows: primary only, with booster; columns: sites; thin lines per fit coloured by family, bold = median), `figures/ve_infection_vs_symptomatic_year5.png` (scatter and residual-risk ratio, common and fitted take), `figures/infection_age_distribution_before_after.png` (share of infections in children <36 m by age bin, median and min–max over fits).
