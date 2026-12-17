# Exp 185 — Do the rural-Ecuador age data discriminate among the India profile fits?

**Date:** 2026-12-16 (written before any run).

**Question.** [Exp184](../184_india_profile_likelihood_booster_ve/README.md) showed the cohort likelihood is flat along `sus_after_1`, `sus_r2`, `sus_r3` and `p_symp_order2` while the 2036 booster VE (no decline) moves 24-33 points. A population-based case-control study in rural Ecuador (AK's data, 8 pre-vaccine cycles, all cases over 2-week windows plus community and household controls, all stools tested, sampling weights) gives symptomatic and asymptomatic rotavirus prevalence by age, including age 5+, which the cohorts do not observe. Do those data discriminate among the 28 exp184 fits, and if so, what happens to the booster VE range among the fits the data support?

**Data (`data/`).** Cases (`ecuador_cases_by_age.csv`): weighted population prevalence of all-cause diarrhea and of RV diarrhea by group (<1, 1-4 y, 5+ y), OR for RV detection against community controls. Community controls (`ecuador_community_controls_by_age.csv`): weighted RV detection among non-diarrhea community controls, 2 / 4 / 25 positives in 37 / 120 / 916. Household controls and by-cycle tables not yet supplied. Calendar months varied by village and cycle so seasons are balanced across cycles (pooled, no season term). Aggregate estimates only (AK confirmed sharing for colleague review).

Cases (population-level prevalences, %; case counts pooled across cycles without per-cycle denominators, so only used as sample sizes):

| Group | Cases tested | RV-positive | All-cause diarrhea (95% CI) | RV diarrhea (95% CI) | OR, community controls (pooled data) |
|---|---|---|---|---|---|
| <1 | 138 | 23 | 10.5 (7.1-15.4) | 3.2 (1.9-5.4) | 3.92 (0.85-18.1) |
| 1-4 y | 216 | 30 | 9.6 (7.6-12.0) | 1.3 (0.9-2.0) | 4.25 (1.29-14.0) |
| 5+ y | 75 | 33 | 0.8 (0.7-1.0) | 0.2 (0.1-0.3) | 8.33 (4.14-16.7) |

Community controls without diarrhea, all pre-vaccine cycles pooled:

| Group | Tested | RV-positive | Weighted positives | Weighted prevalence % (95% CI) | Effective n |
|---|---|---|---|---|---|
| <1 | 37 | 2 | 64 | 10.1 (2.5-32.7) | 28 |
| 1-4 y | 120 | 4 | 72 | 3.7 (1.2-10.5) | 78 |
| 5+ y | 916 | 25 | 597 | 3.6 (2.1-6.3) | 502 |

(The repository ignores `.csv`; the same tables are in `data/` locally.)


**Design (stage 1, no refits).** For each of the 28 exp184 fits (`../184_.../outputs/profile_fits.jsonl`, take 0.6) compute from the ODE at the fitted parameters, for model age groups matched to the data (<1 = the <6m and 6-11m bins weighted by population, 1-4 = the 12-23m and 24-35m bins, 5+ = the 36m+ bin): symptomatic prevalence, asymptomatic infection prevalence, and the symptomatic share of detections (symptomatic and asymptomatic prevalence from the model's own infected compartments and recovery durations). Score each fit with three log-likelihood terms: (a) symptomatic RV prevalence by group, Gaussian on the log scale with SD from the reported interval; (b) asymptomatic detection among non-diarrhea controls, weighted binomial at the effective n (2 / 4 / 25 positives); (c) none other. The Ecuador transmission level is allowed to differ: each fit's `base_beta` is rescaled by a single factor chosen to match the total RV diarrhea prevalence in the <1 group (so the age gradients, not the level, are scored). Then look at the 2036 booster VE (exp184 records) among fits within 2 and 4 log-lik of the best total (cohort plus new terms).

**Predictions (before running).**
1. The new terms discriminate: the best and worst of the 28 fits differ by more than 4 log-lik on the Ecuador terms.
2. The model overpredicts the symptomatic share of detections at 5+ in most fits: at least 20 of 28 predict above 15% (data: 4.8%, interval 1.6-12.5%), because the cohort fits give P(symptomatic) near 0.3-0.4 at later orders.
3. The fits with the lowest `p_symp_order3plus` score best on the 5+ term; the profile of `p_symp_order2` is not changed much by the data (VE range along it narrows by less than 5 points).
4. Among the fits within 2 log-lik of the best combined score, the no-decline 2036 booster VE range is narrower than 25 points (the 24-33 points along single exp184 profiles), mainly because fits with a high symptomatic share at older ages drop out.
5. The infant:5+ ratio of infection prevalence in the model (about 7.5-fold in incidence at the India draws) exceeds the data's 3.3-fold in at least 20 of 28 fits.

**Next.** If prediction 1 holds, stage 2: refit the India cohort with the Ecuador terms added (new MCMC or profile run, take 0.6) and propagate to the booster forecast; if the model cannot reproduce the 5+ gradient at any fit (prediction 2 holding in all 28), the age-structure extension beyond 3 years becomes the next experiment.

**Caveats.** Ecuador is not India: the age-gradient terms assume the natural-history parameters transfer, with transmission intensity free; symptomatic and asymptomatic prevalences come from different samples (cases against community controls) and are combined only through the model; prevalence is converted using the model's own durations; infant and toddler asymptomatic data are nearly uninformative (2 and 4 positives); the model has no age classes between 3 years and adult, so the 5+ group is matched to its 36m+ bin; the RV-positive share of cases (23/138 = 17%, 30/216 = 14%, 33/75 = 44% by count) disagrees with the ratio of the population prevalences (3.2/10.5 = 30%, 1.3/9.6 = 14%, 0.2/0.8 = 25%) for <1 and 5+, although all cases have weight 1, all were tested and all-cause diarrhea comes from the same source; AK confirmed the case counts were pooled across cycles without per-cycle denominators, while the prevalences use them, which explains the difference (cycles with different populations and RV shares are weighted differently). The model is therefore scored on the population prevalences (RV share of diarrhea 30%, 14% and 25%), and the case counts are used only as sample sizes.

**Assay (AK, 2026-12-16).** The Ecuador study used EIA, which is less sensitive than the PCR used in MAL-ED and counted by the model's infected compartments, especially for low-shedding asymptomatic infection at older ages. Asymptomatic detection among controls is therefore probably an underestimate of infection prevalence, the symptomatic share of detections an overestimate, and the infant-to-5+ gradient too steep relative to PCR. Stage 1 and stage 2 as launched assume sensitivity 1; stage 1 is rescored with the asymptomatic detection scaled by 0.5 and 0.25 (`ASYM_SENS`, `outputs/stage1_scores_sens*.csv`) to test how much the conclusions depend on it.
