# Exp 125 — Simulate and recover: can the Malawi-shaped case-age data tell the structures apart?

**Date:** run 2026-11-09/10; written 2026-11-10.

**Question.** Exp122–124 found that which structure fits best depends on the dataset (age terms at icddr,b and the cohorts, infnum at the Hasso India and Malawi curves). With nine bins and 12–14 parameters, does a fit difference of 4–10 logL reflect the generating structure, or is it what noise and spare parameters would produce?

**Method.** For each generating structure (infage, agebinned, infnum, mono) the exp124 Malawi best fit supplies the truth (`make_data.py`). Two tables per generator, nine bins as in the Hasso Malawi curve, N = 806: an `expected` table (N × model mass, no sampling noise) and a `draw` table (one multinomial sample, rng seed 125). Each table is refitted with all four structures: 32 fits on zebra, shape mode, one seed (201), Latin hypercube start, no warm starts, popsize 25, 150 generations. `outputs/truth.json` holds the logL at the true parameters and the saturated logL.

**Result.** On noise-free tables an infnum truth is recovered clearly (the other structures sit 4.0–8.1 logL below it), while an age-structure truth is matched by infnum to within 0.1–0.7 logL. So a dataset where infnum beats the age terms by several logL is informative about infnum; a dataset where the age terms tie or lead is not informative between them. On the single noisy draws the generating structure is the best by logL in 2 of 4 cases, and logL gaps of 5–6 between structures arise from noise alone.

![Fit logL minus saturated, generating structure by fitted structure, noise-free and drawn tables](figures/recovery_matrix.png)

## Observations

1. **Noise-free, truth reached saturation in all four generators**: fitted logL minus saturated is 0.00 on the diagonal (infage, infnum, mono) and −0.01 (agebinned).
2. **Infnum is distinguishable from the age structures.** Infnum truth: infage −3.96, agebinned −6.92, mono −8.09 below saturation. That pattern (infnum 0, infage −3.9, agebinned −6.4, mono −7.6) is what the Hasso Malawi data show in exp124. Hasso India (infnum −0.06, agebinned −4.2, infage −4.2, mono −11.7) is similar.
3. **Age structures are not distinguishable from infnum.** Infage truth: infnum −0.14, agebinned −0.89. Agebinned truth: infage −0.03, infnum −0.72. Mono truth: infage 0.00, infnum −0.07, agebinned −0.92. Infnum mimics all three curves to under 1 logL; mono is the only structure that does not (−4.1 and −2.5 on the infage and agebinned curves).
4. **Nested structures cannot lose.** Agebinned and mono are special cases of infage, so infage always matches them; this is why "best by logL" on noise-free data mostly returns the generator or a tie (mono truth: infage and mono both −1432.42).
5. **Noise.** On draws, the logL at truth is 3.2 / 4.0 / 3.2 / 7.0 below saturated (infage / agebinned / infnum / mono), and wrong structures beat the truth: for the mono draw, agebinned (−1454.83) and infage (−1454.87) are 6.3 above the truth logL (−1461.19) and 4.9 above the mono refit (−1459.75). A 5-point gap between structures is therefore within what one sample of N = 806 produces.
6. **Best by logL on draws:** infage truth → infage (✓); agebinned → agebinned (✓); infnum → infage (✗); mono → agebinned (✗). By AIC: infnum (✗), agebinned (✓), infnum (✓, within 0.3 of the other three), agebinned (✗).
7. **Search failure on the infnum draw.** The infnum refit (−1459.31) is 7.7 below the logL at its own truth (−1451.57), and equals the mono refit to two decimals (−1459.31, both mat 93 d). The infnum search stopped at a mono-like solution. Exp124's Bangladesh infnum seed disagreement (36 logL) and the exp123 identical-seed infnum optima are the same kind of risk.

## Acceptance

Usable as evidence that (a) infnum's lead over the age terms in the Hasso Malawi and India curves has the signature of an infnum-like generator, (b) an age-term lead is uninformative about infnum vs age, and (c) logL gaps up to about 6 at N ≈ 800 are noise. Not usable for a power calculation: one draw per generator, one fit seed per cell, and one setting (Malawi demography, nine bins, N = 806). The generators come from the fitted family, which is optimistic (no misspecification). The four-bin icddr,b setting (exp123) was not simulated.

## Next

- Repeat the draws with several replicates per generator and a harder infnum search (warm start from the other structures' solutions), so that recovery rates can be quoted.
- Simulate the four-bin icddr,b setting to test whether exp123's infnum deficit of 7.3 is noise.
- Use observations 2 and 3 when reading structure comparisons: weigh infnum wins more than age-term wins.

## Artifacts

- `make_data.py`, `sim_{generator}_{expected,draw}.csv`, `outputs/truth.json` — the eight tables and the truth logLs.
- `run_one_seed_uk.py` (exp124 copy with `SIM_CSV`), `run_one_fit.py`, `run.py`, `launch.sh`, `analyze.py`.
- `outputs/fits_{generator}_{expected,draw}_fit-{structure}.jsonl` (32 files), `outputs/analysis.txt`, `outputs/run_shard{0..3}.log`.
- `figures/recovery_matrix.png` — left: noise-free tables; right: drawn tables; cell = fit logL minus saturated, diagonal bold.
