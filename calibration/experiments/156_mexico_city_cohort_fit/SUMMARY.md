# Exp 156 — Mexico City birth cohort fit (infnum vs age_binned, with and without literature priors)

**Date:** run 2026-11-13 on zebra; written 2026-11-16.

**Question.** Following exp154 (Latin American Hasso curves are close to India's, and a Mexican hospital curve is unavailable), can the natural-history parameters be fitted directly to a Latin American birth cohort, the Mexico City cohort of Velazquez 1996 (200 children, 314 infections in the file; Lewnard et al. 2019 reanalysis, supplied by AK)? Does age explain symptoms better than infection order here, and how much do the Vellore-derived literature priors (exp146/152) move the fit?

**Method.** `run_one_fit.py` uses an analytic gap-time likelihood (no cohort ODE): first infection = Erlang(6, maternal mean) + Exp(FOI); repeat intervals through the refractory chain with infection at FOI × sigma[min(order, 3)], left-truncated at 60 d (the data have no repeat gaps under about 60 d); diarrhea at each infection ~ Bernoulli with P by order (infnum) or by age at infection (<6, 6–11, ≥12 m; age_binned). Infection detection taken as complete (weekly stool + serology). FOI from the age-structured equilibrium at `base_beta` with Mexico birth/death 26.8 / 5.81 per 1,000. Four fits (infnum, age_binned × prior, noprior), 3 seeds (1101–1103) each, 60 iterations of differential evolution. `gof_plot.py` / `gof_one.py` use seed 1101 per fit.

**Result.** **age_binned fits the cohort better than infnum by 6.5 log-likelihood units at the same number of symptom parameters** (−2220.3 vs −2226.8 without priors; −2222.5 vs −2229.1 with priors), and the whole gap is in the diarrhea component (−169.6 vs −176.1), because the infection-timing components are identical. All seeds agree to within 0.04 log-likelihood units. The priors cost 2.2 log-likelihood units on the data and pull sigma toward the literature's stronger protection (sigma_1 1.0 → 0.885) but do not change the structure comparison. Both structures predict first infections too early.

![Goodness of fit: first and repeat infection timing, diarrhea by order and age, incidence by age](figures/gof_mexico.png)

## Observations

1. **Where the age_binned advantage comes from.** Observed diarrhea fraction by age at infection <6 / 6–11 / 12–23 m is 0.519 / 0.293 / 0.140 (events 41/79, 29/99, 19/136). age_binned reproduces it (0.519 / 0.291 / 0.141); infnum gives 0.381 / 0.293 / 0.207 (no priors), 0.374 / 0.293 / 0.214 (priors). infnum matches the by-order fractions slightly better (observed 0.396 / 0.158 / 0.179 / 0.10 vs infnum 0.398 / 0.155 / 0.163 / 0.158; age_binned 0.372 / 0.196 / 0.154 / 0.127). In this cohort, order and age are confounded because first infections are young, and the data favor the age description.
2. **Diarrhea incidence by age.** Per 100 child-months, observed [3.64, 2.93, 1.21]; infnum [3.04, 2.65, 1.70]; age_binned [4.15, 2.63, 1.15] (no priors). infnum underpredicts <6 m and overpredicts 12–23 m; age_binned slightly overpredicts <6 m (4.15 vs 3.64, inside the Poisson CI of 2.5–4.8).
3. **Infection timing is too early in the model.** First-infection CDF at 180 / 365 / 600 d: observed 0.392 / 0.728 / 0.922; with priors 0.453 / 0.779 / 0.930; without 0.447 / 0.761 / 0.918. Repeat hazard in the first 250 d after a previous infection is higher in the data than in the model (solid vs step curves, panel 2). Infections per 100 child-months: observed [7.01, 10.02, 8.63], model [8.0, 9.1, 8.0]: the data peak at 6–11 m and the model is flat. Repeat fraction is 0.478 observed vs 0.514 (priors) and 0.523 (no priors).
4. **Parameters the data prefer without priors.** `base_beta` sits at its lower bound (0.050, and FOI ≈ 0.005 per day), sigma_1 = 1.0 (no protection from one infection), sigma [1.0, 1.0, 0.71, 0.63], maternal duration 48–49 d. With priors: sigma [1.0, 0.885, 0.596, 0.467], maternal 55.6 d, `base_beta` 0.063. The 180 d maternal prior is not met by either, so the maternal prior is outweighed by the data. sigma_1 = 1.0 and `base_beta` at its bound mean these two are bound-limited, not interior optima.
5. **Seeds agree.** age_binned noprior −2220.28 (all three seeds), prior −2222.47; infnum noprior −2226.78 / −2226.78 / −2226.82, prior −2229.11 (all three). Each fit took 825–1,650 s.
6. **Data caveats from the script.** The provenance of `datM.Rdata` and of its 60-day minimum repeat gap is not verified (314 infections in the file vs 316 in Velazquez); the left-truncation at 60 d discards events and censorings under 60 d.

## Acceptance

Usable as the Mexico City natural-history fit for downstream Latin America work, with the following limits: (a) the age_binned > infnum preference is from one cohort with confounded age and order, so it is a descriptive preference, not a structure verdict, and Bangladesh remains non-identifiable between structures; (b) `base_beta` and sigma_1 are at their bounds in the no-prior fit; (c) timing is biased early (observation 3), so FOI-driven quantities such as age at first infection will be too young; (d) the repeat-gap truncation and detection-completeness assumptions are unverified. Conditional on the stated Mexico birth/death rates. The GOF figure uses seed 1101 only, which is acceptable because the seeds agree.

## Next

- Lower the `base_beta` bound (0.05) and re-fit to confirm it is bound-limited, and free sigma_1 above its current cap if the model structure allows it.
- Add an age-varying FOI or an age term for exposure to see whether the missing 6–11 m infection peak and the early first-infection CDF can be matched.
- Compare the Mexico fit with exp155 (Guatemala Hasso-only) and exp153 (India/Bangladesh joint): the same priors and structures, now with a Latin American cohort.
- Check the provenance of the 60-day gap with the Lewnard et al. reanalysis.

## Artifacts

- `run.py` / `run_one_fit.py` — orchestrator and fit; `mexico_city_gap_times.csv` — cohort gap-time data (from `datM.Rdata`); `gof_one.py` / `gof_plot.py` — goodness-of-fit calculation and plot.
- `outputs/gof_analysis.txt` — all GOF numbers quoted above; `outputs/gof_{infnum,agebinned}_{prior,noprior}.json` — per-fit GOF arrays; `figures/gof_mexico.png` — six-panel GOF figure.
- `outputs/fits_mexico_{infnum,agebinned}_{prior,noprior}.jsonl` — one record per seed; `outputs/run_*.log` — run logs.
