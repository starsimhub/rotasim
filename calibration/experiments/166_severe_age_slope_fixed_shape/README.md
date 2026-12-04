# Exp 166 — Hasso fits with a fixed age shape on the symptom/severity weight (Lewnard Table 2 slope)

**Question.** exp162 showed that fixing severity by infection order (Gladstone) adds no age shape and was rejected. Hospital (Hasso) cases fall with age; does an age slope taken from Lewnard et al. 2018 (Table 2, Vesikari ≥ 11, RR per log-month of age) fit the curves at no cost compared with a freely fitted age effect?

**Design (option 1, multiplicative).** Structure `infage` (exp100): weight = p_age(3 bins: <6, 6–11, 12+ m) × order multipliers (1, r2, r2·r3; each in 0–1, so monotone by order). Sigma, maternal parameters, transmission, order multipliers and the weight level p_age(<6 m) are all free. The two other age bins are tied to p_age(<6 m) by f(a) = a^ln(RR) at representative ages 3 / 9 / 18 months (assumed bin midpoints; ratios are a mild function of that choice):
- `vfirst`: RR 0.86 (Vellore first infection) → ratios 0.85 / 0.76.
- `mfirst`: RR 0.56 (Mexico City first infection) → 0.53 / 0.35.
- `vsteep`: RR 0.38 (Vellore second-infection slope), a steep bracket → 0.34 / 0.18.
- `free`: reference, same structure with all three p_age free.
Order-specific slopes (option 2) are not used; this is the pooled/first-infection form only.

**Sites and setup.** India (exp132 host, TN anchor, course take free), Malawi (exp127, ITS anchor), Bangladesh (exp141, PROVIDE anchor, N_EFF 1000), Guatemala (exp155, Bolivia anchor); objective, bounds and DE settings as exp162 (popsize 25 / 80 for Malawi, 150 iterations, seeds 1401, 1402). Warm starts: the infnum fits of the same setup mapped to infage (p_age = order-1 weight, multipliers = order ratios, capped at 1).

**Decision rule (before the runs).** The fixed variants are nested in `free` by 2 constraints: a variant is compatible with the data if objective(free) − objective(variant) ≤ 3.00 (half the chi-square 95% point, 2 df). Also report the cost against the exp162 free infnum reference (same objective), because infage cannot represent infnum's non-monotone order weights (Malawi order 2 > order 1).

**Caveats.** Weights here are P(symptomatic) or P(severe) only through shape; levels are free, so this tests shape, not severity levels. Table 2 slopes were estimated for P(severe | infection) within cohorts (not hospital admission), and the representative ages are assumptions. Point fits, smoothed Hasso curves.
