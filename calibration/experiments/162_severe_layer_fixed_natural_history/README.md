# Exp 162 — Hasso fits with a severe-disease layer and published natural history fixed

**Date:** 2026-11-23 (written before any full run; smoke tests only).

**Question.** Collaborators suggested adding a severe-disease layer. The Hasso curves are hospital case ages, so the model quantity that should meet them is P(severe | infection) by order = P(symptomatic) × P(severe | symptomatic), not P(symptomatic). The two published cohorts disagree sharply on the severity layer: Gladstone (Vellore, India) severe fractions 0.17 / 0.23 / 0.24 / 0.18 are roughly flat by order, so P(severe | infection) = 0.051 / 0.064 / 0.043 is flat; Velázquez (Mexico City) severe fractions 0.56 / 0.07 / 0 / 0 concentrate severe disease in the first infection (P(severe | infection) ≈ 0.22 / 0.011 / 0). Does either severity layer, with its cohort's infection protection fixed, reproduce the Hasso curves, which exp161 showed the symptomatic-only fixed values cannot?

**Identifiability note (stated in advance).** For the Hasso curves the model only sees the product P(symptomatic) × P(severe | symptomatic). With both free, a severity layer adds no information and the fit equals exp161 `free`. The layer matters only when the published values are fixed, or when a cohort supplies both symptomatic and severe counts by order (MAL-ED / Mexico severe cases, not yet in hand; see Next).

**Design.** Same setups, bounds, seeds (1401, 1402), objective and warm starts as exp161 (Bangladesh PROVIDE, India TN, Malawi ITS, Guatemala Bolivia anchors; `base_beta` ≤ 6; Bangladesh down-weighted to 1000 effective cases). The model's order weights are set to P(severe | infection), so the case curve and the VE anchors both act on severe disease (appropriate for hospital-based anchors). Variants:
- **gsev**: sigma 0.61 / 0.48 / 0.33 and P(severe | infection) 0.051 / 0.064 / 0.043 (Gladstone; order 3 values used for order 3+) fixed; maternal free. 6 df.
- **gsev_mat**: gsev plus maternal mean duration 180 d. 7 df.
- **vsev**: sigma 0.62 / 0.40 / 0.34 (Velázquez abstract) and P(severe | infection) = observed Mexico diarrhea fraction by order 0.396 / 0.158 / 0.179 (exp156 cohort file) × severe 0.56 / 0.07 / 0 = 0.222 / 0.011 / 0; maternal free. 6 df.

**Cost and decision rule.** Cost = exp161 `free` best objective minus the variant's best objective (same objective, so it is the free reference; the free fit is unchanged because the weights are free there). Rejection thresholds (half the chi-square 95% point): 6.30 for 6 df, 7.03 for 7 df; within 1 unit is borderline. Same caveats as exp161 (point fits, smoothed Hasso curves, effective-N for Bangladesh, parameters at caps). The absolute scale of the weights may be partly unidentified (case curves are shapes), so the true df may be 1 lower and the thresholds slightly conservative.

**Caveats on inputs.** The severe-fraction definitions differ between cohorts and from hospital admission, and the Velázquez 0.56 / 0.07 / 0 values were supplied by AK from the paper and are not verified; the Velázquez symptomatic fractions by order are our observed cohort fractions, not published values; the Gladstone order 4 values (0.21, 0.18) are not used.

## Next
- Obtain severe-case counts by infection order / age from MAL-ED (Bangladesh, India) and, if available, the Mexico cohort, and add them as a cohort likelihood with a symptomatic and a severe layer (the case where the layer is identifiable and no longer fixed by assumption).
- Goodness-of-fit figures and booster projections for any variant that is not rejected.

## Correction (2026-11-23, after the first launch)
**`vsev` is withdrawn.** The Mexico City numbers 0.56 / 0.07 / – (Vesikari ≥ 11) and 0.72 / 0.31 / 0.36 (RVGE) from Lewnard et al. 2018 JID Table 2 are **rate ratios per log-month of age within each previous-infection stratum (0, 1, ≥2)**, not P(severe | symptomatic) by order. They describe how severity falls with age at a given order (Vellore: 0.86 / 0.38 / 0.26 for Vesikari ≥ 11), so the `vsev` weights (0.222 / 0.011 / 0) were built from a misreading and the vsev fits were killed. The `gsev` and `gsev_mat` variants (Gladstone severe fractions by order, which are by-order probabilities) are unaffected and keep running. A Mexico/Vellore severe layer needs an age-within-order term (slopes from Table 2, levels free); see the follow-up experiment.

## Addendum (2026-11-23): variant `gprod`
Added at AK's request: **only P(severe | infection) by order fixed to the Gladstone products (0.051 / 0.064 / 0.043); sigma and maternal duration free (3 df).** Isolates the severity layer from the infection-protection and maternal constraints in `gsev`. Fixing P(severe | symptomatic) alone (0.17/0.23/0.24) with P(symptomatic) free would constrain nothing, because the Hasso curves only see the product.
