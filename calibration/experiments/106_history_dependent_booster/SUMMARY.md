# Exp 106 — Booster coverage that depends on primary-series history (MCV1 as the conditional uptake)

**Date:** 2026-10-28.

**Question.** [Exp105](../105_booster_at_mcv_coverage/SUMMARY.md) boosted children at MCV1 coverage regardless of whether they had
any primary dose, so with India's MCV1 of 0.97 and primary coverage 0.664 the booster reached many unvaccinated children (exp105 obs. 5). If
MCV1 is read instead as the booster uptake **among children in the primary series** (80% primary, 90% MCV → 90% of those children boosted, 72%
overall), how much of the booster increment remains? Malawi and India (TN, Nair, Chaudhary), exp101/102 ridges at `m = 0.43`.

**Method.** Copy of the exp103 population model (`pop_model_hist.py`) with booster coverage indexed by doses received `d`; in the 9-month layout the 6–9 m block now
also carries `d` (the 6-month booster already sees `d` at the age boundary). Three booster rules with the same MCV1 value (Malawi 0.89, India 0.97, 2024
WUENIC), booster take 0.85, single dose: **blind** (every child, = exp105); **any primary dose** (`d ≥ 1`, else 0); **full series only** (`d = n`, else 0).
Primary coverage 0.664 / 0.89 (Malawi) and 0.664 / 0.85 (India); the share of all children boosted is MCV1 (blind), `C_1 × MCV1` (any dose; `C_1 = cov^(1/2^(n−1))`)
and `cov × MCV1` (full series). 432 runs locally (`run.py`, two processes, 41 min). Check (`run.py` scalar vs vector): the blind rule reproduces
exp105 to 2e-15 (6 mo) and 7e-12 (9 mo), and the no-booster runs match exp105 to the same precision (Malawi seed 1, coverage 0.89).

**Result.** Making the booster depend on history lowers the increment, most where primary coverage is low and MCV1 is high. With the full-series rule at
primary coverage 0.664, the 9-month 6-23m all-infection increment falls from 26.7 to 17.5 points (Malawi), 33.9 to 23.4 (India TN), 29.0 to 19.3 (Nair) and 27.8 to
18.0 (Chaudhary); at primary coverage 0.85 (India) / 0.89 (Malawi) the fall is smaller (TN 32.2 → 28.0; Malawi 26.2 → 23.2). The "any primary dose" rule sits between
(e.g. TN 31.3, Malawi 21.6 at 0.664).

![6-23m all-infection VE by booster rule (no booster, blind, any primary dose, full series only); top row 6-month booster, bottom row 9-month](figures/booster_history.png)

## Observations

1. **Boosted share drives it.** Share of all children boosted, blind / any dose / full series: Malawi at primary 0.664, 89 / 73 / 59%; Malawi 0.89, 89 / 84 / 79%; India
   0.664, 97 / 88 / 64%; India 0.85, 97 / 93 / 82%. The increments track these shares, with the smaller drops at higher primary coverage.
2. **6-23m all-infection VE with the booster (9 mo, take 0.85, full-series rule):** Malawi 41% (primary 0.664; no booster 24%) and 53% (0.89; 30%); India TN 65% (41%) and 75% (47%);
   Nair 77% (58%) and 87% (65%); Chaudhary 78% (60%) and 88% (68%). Symptomatic <2y: Malawi 54% / 69%; TN 63% / 73%; Nair 75% / 85%; Chaudhary 76% / 86%
   (Malawi values are medians over both exp101 clusters; the cluster range is wide, e.g. 37–56% at 0.664).
3. **Close to exp103 in India at primary 0.664.** The full-series rule boosts 64% of India's children, almost the same as exp103's booster at primary-equal coverage (0.664); TN 65.0%
   here vs 65.9% in exp103 (9 mo), Nair 76.9 vs 78.7, Chaudhary 77.7 vs 79.5. The small gap is the 0.97 factor. So the exp103 numbers are roughly the "nested, MCV1 ≈ 1" case.
   Malawi's full-series share (59%) is below exp103's (66%), giving 41.2% vs 43.7%.
4. **Timing is unchanged in direction.** The 6-month booster adds 1–2 points more than the 9-month one under every rule (e.g. TN full series 25.6 vs 23.4 at primary 0.664).
5. **Take and ordering unchanged.** The TN > Nair > Chaudhary ordering of increments holds under all three rules; booster take was held at 0.85 here, so the exp103/105 take slope (~0.3 pts per 0.01) was not re-run.
6. **Choice of rule matters more than I assumed.** The blind rule overstates the increment by about 9–10 points relative to the full-series rule when primary coverage is 0.664; the any-dose rule is a smaller
   correction (2–5 points). Which rule is right depends on whether children who missed the primary series are less likely to attend the booster visit; this is an assumption, not tested against data.

## Comparison of the no-booster base case with the VE data

![Symptomatic VE in the anchor window with the data point and 95% CI](figures/booster_history_vs_data.png)

Data anchors (point, 95% CI): Malawi 49.4% (24.9, 73.9; Madhi, taken as ±1.96×0.125, the sigma used in the exp101 fits); India TN 35.5% (28.1, 42.2); India Nair 54% (43.4, 64.6; ±1.96×0.054, the fit sigma);
Chaudhary 46% (22, 63; 6-23 m complete series). Model: population-level symptomatic VE, no booster, median over 6 seeds (`outputs/vs_data.txt`).

- **At primary coverage 0.664 (India) / 0.664 (Malawi) the model sits inside every CI** (all 6 seeds each): Malawi 46.6 [27.0, 49.1], TN 41.0 [40.3, 42.1], Nair 57.8 [56.4, 60.0], Chaudhary 60.5 [58.8, 62.8].
  TN is at the upper edge of its CI (42.2) and Chaudhary at the upper edge of its (63).
- **At the higher coverage the model drifts above the data** because herd protection adds VE: India 0.85 gives TN 46.8 (0/6 seeds inside the CI), Nair 65.1 (1/6), Chaudhary 68.0 (0/6); Malawi 0.89 gives 56.8 [33.6, 59.8] (inside, 6/6).
  So whether the base case "matches" depends on the coverage assumed for the data programmes, which I have not matched to the studies.
- **Caveats on comparability.** The data are direct VE from case-control/trial designs against hospitalised or severe disease; the model is symptomatic VE including herd effects. The fitted cohort (direct) VE meets these anchors by construction (exp101/102);
  the gap here is the herd contribution plus differences of outcome definition. Malawi's window (70 d–12 m) is approximated by the model's <12 m bins, which include the first 10 weeks and so dilute VE slightly. Chaudhary's fit used two age windows (3.7–11 m and 12–23 m); the 6-23 m CI is used here for a single comparable window.
  The Malawi range [27, 49] spans the two exp101 clusters.

## Acceptance

Usable as a bracket on exp105: blind is the upper bound, full-series-only the lower bound, with MCV1 as the uptake among eligible children. Conditional on: (a) national 2024 MCV1, with no
subnational TN value; (b) children with a partial series either boosted at MCV1 (any-dose rule) or not (full-series rule), the truth presumably in between; (c) `m = 0.43` ridges, with the
`m = 0.70` refits still pending; (d) booster take fixed at 0.85.

## Next

- Pick between the any-dose and full-series rules (or a graded uptake by `d`) using whatever data exist on booster/late-dose attendance among children with missed primary doses.
- Forward-in-time run on the projected MCV1 (2025–2050) in the WUENIC file.
- Rerun Malawi on the `m = 0.70` ridge when the exp101 refits finish.
- Bangladesh once its VE anchor fit is resolved (exp102).

## Artifacts

- `pop_model_hist.py` — exp103 model with per-`d` booster coverage (9 mo layout keeps `d`); `run.py` — runner (`malawi` or `india` argument); `analyze.py` — tables and figure.
- `outputs/raw_malawi.jsonl`, `outputs/raw_india.jsonl` (432 runs), `outputs/ve_results.csv`, `outputs/analysis.txt` (all numbers quoted above), `outputs/run_malawi.log`, `outputs/run_india.log`.
- `figures/booster_history_vs_data.png` — symptomatic VE in each anchor window with the data point and 95% CI (top 6 mo, bottom 9 mo); `outputs/vs_data.txt` — the numbers.
- `figures/booster_history.png` — top row 6 mo, bottom row 9 mo; 6-23m all-infection VE per site and primary coverage under no booster, blind, any-dose and full-series rules (take 0.85).
