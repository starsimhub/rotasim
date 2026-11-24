# Exp 162 — Hasso fits with a severe-disease layer (Gladstone severity fixed)

**Date:** run 2026-11-23/24 on zebra (shared; niced), written 2026-11-24.

**Question.** Does a severe-disease layer, with the Gladstone (Vellore) values fixed, let infnum reproduce the Hasso hospital curves that the symptomatic-only fixed values (exp161) could not? The model's order weights are P(severe | infection) = P(symptomatic) x P(severe | symptomatic) = 0.051 / 0.064 / 0.043 (orders 1 / 2 / 3+; Gladstone order-3 values), so the case curve and VE anchors act on severe disease. Setups, bounds, seeds (1401, 1402), objective and warm starts as exp161.

**Variants.** `gsev`: sigma 0.61/0.48/0.33 and the severity products fixed, maternal free (6 df). `gsev_mat`: plus maternal 180 d (7 df). `gprod` (India only): only the severity products fixed, sigma and maternal free (3 df). `vsev` (Mexico City) withdrawn: the Lewnard Table 2 numbers 0.56 / 0.07 are rate ratios per log-month of age, not P(severe | symptomatic) by order (README correction).

**Result.** Objective (higher is better) and cost against the exp161 free reference, same objective:

| Site | free ref | gsev | gsev_mat | exp161 vellore |
|---|---|---|---|---|
| India | -1674.67 | -2035.45 (cost 360.8) | -2043.68 (369.0) | cost 368.8 |
| Malawi | -1452.31 | -1770.96 (318.7) | -1770.96 (318.7) | cost 318.7 |
| Bangladesh | -1552.51 | -2117.85 (565.3) | -2163.68 (611.2) | cost 523.5 |
| Guatemala | -177.09 | -223.40 (46.3) | -223.48 (46.4) | cost 36.6 |

All six are far beyond the 6 / 7 df thresholds (6.30 / 7.03): **rejected at every site.** Seeds agree to 0.01 (Bangladesh seed spread in `gsev`: both -2117.85). `gprod`, India (3 df, threshold 3.91): seed 1401 -1685.07 (cost 10.4, sigma 1.0 / 1.0 / 0.01 / 0.0, maternal 93 d, beta 1.61); seed 1402 -1686.67 (cost 12.0, sigma 1.0 / 1.0 / 0.57 / 0.01, maternal 103 d): **rejected**, with the two seeds on different sigma ridges, so the cost is search-limited by about 1.6 units.

## Observations

1. **Fixing severity by order does not rescue the fit.** The Gladstone severe products are nearly flat by order, so they add no age shape; `gsev` and `gsev_mat` land on the same zero-transmission fits as exp161 `vellore` (India nh -2034.9 / -2043.4 vs -2043.4; Malawi identical at -1770.96, beta 0.02). The collapse is in sigma plus the near-flat order weights, not in the symptomatic/severe distinction.
2. **Bangladesh and Guatemala are worse than `vellore`** (565 and 46 vs 523 and 37 log-likelihood units), so the severity products are a slightly poorer fit than the symptomatic ones.
3. **Flat order weights alone cost about 10 units in India when sigma is free** (`gprod`). The fit escapes by moving sigma away from Gladstone: sigma after one infection 1.0 (no protection) and nearly full protection by the second or third infection (0.01 to 0.57). That is the same direction the free fits take, not the Vellore sigma.
4. **Gladstone's severity-by-order cannot supply the age shape** that hospital cases show; it has to come from sigma, maternal duration and FOI, which are what the Hasso curves pull away from the cohort values.

## Acceptance
Usable as a negative result for the Gladstone severe layer at the four Hasso sites. Limits: the severity products are fixed from one cohort's fractions with a different severe definition from hospital admission; absolute weight scale may be partly unidentified (true df may be one lower; conclusions unchanged given costs of 10 to 600); `gprod` was run at India only and its seeds sit on different ridges; point fits, smoothed Hasso curves, Bangladesh down-weighted to 1000 effective cases; parameters on bounds make df approximate.

## Next
- Severe layer with an age-within-order slope (Vellore Table 2: 0.86 / 0.38 / 0.26 per log-month for Vesikari >= 11; Mexico City 0.56 / 0.07 / -) and free levels, if the host model can take age-dependent weights within an order (not yet checked). This is the only version that adds shape the order weights lack.
- `gprod` at the other sites (Malawi, Bangladesh, Guatemala) to see whether the sigma escape is general.
- MAL-ED severe cases (`maled_data/severe_rota_diarrhea_all_sites.csv`; 7 of 161 Bangladesh, 2 of 44 India at Vesikari >= 11) are too few for a single-site cohort likelihood; pool sites or lower the cutoff first.

## Artifacts
`README.md` (design, `vsev` correction, `gprod` addendum), `run_severe_hasso.py`, `jobs.txt`, `run_queue.sh`, `run_gprod.sh`; `outputs/fits_<site>_<variant>.jsonl`, `outputs/run_*.log`.
