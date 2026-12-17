# dk03 — The India cohort posterior on the corrected likelihood: reproducible, and still wide

**Date:** 2026-12-16 (fits run 19:54–21:50 UTC on Coiled spot VMs; closed 2026-12-16).
**Parent:** [`dk02_india_cohort_fast_likelihood`](../dk02_india_cohort_fast_likelihood/SUMMARY.md).
**Uses:** `dk01_india_cohort_smc_slice` (sampler, runner, launcher), `180_india_cohort_mcmc` (bounds, and its
samples for comparison).

> **Corrections (2026-12-16, written after this SUMMARY was committed; the original text is kept, with markers).**
>
> 1. **Wrong incidence data.** This fit read a stale local file, `calibration/maled_data/ir_by_age_symp_india.csv`,
>    whose person-time is 1,095 / 1,305 / 1,056 person-months. All of Alicia's India runs, exp180 included, used
>    1,264 / 1,348 / 2,629, and her exp148 log-likelihoods reproduce with hers to 0.002 (dk04 README). The observed
>    incidence is therefore 0.40 / 1.71 / 0.61, a peak at 6–11 months, not 0.46 / 1.76 / 1.52.
>    - Everything below that depends on the incidence target is for the wrong data: the posterior, the Learning table,
>      the posterior predictive check, Observations 3–6, the log evidence and the Acceptance.
>    - What still stands is data-independent: four independent replicates agree (R-hat 1.00, log evidence within
>      0.05), the sampler recovers from spot evictions, and the cost per fit.
>    - The corrected refit is dk04.
> 2. **Observation 3 and the third Result bullet are withdrawn.** They attributed dk03's differences from exp180
>    (mass at `sus_r2` ≈ 0, `p_symp_order2` near 1) to exp180's sampler. But dk03 and exp180 also used different
>    incidence data. The stale file's 12–23-month incidence is 2.5× too high, which alone pushes `p_symp_order2` up.
>    The comparison is confounded.
> 3. **Units.** Incidence is per 100 **person-months**, not per 100 child-years (marked below, and in `figures/ppc.png`).
> 4. **Maternal floor.** The five-parameter maternal box cannot produce a mean duration below about 25 days (the
>    exp54 formula at the box's corner). That is the floor the bound-piling in Observation 4 pressed on. dk04 replaces
>    the five parameters with one duration (see dk04's README and `../theories/T01_maternal_antibody_attenuates_disease.md`).

**Requested and produced.** The README asked for four independent replicates of tempered SMC with ensemble slice
moves on dk02's corrected (`eq`) likelihood, 20,000 particles each, compared with each other and with exp180.
All four were produced, along with:
- the replicate comparison (`outputs/dk03-n20k/summary.txt`);
- a thinned posterior: `outputs/posterior_thinned.npz`, 1,000 draws per replicate;
- a posterior predictive check: `outputs/ppc_draws.npz`;
- five figures.

The full particle sets (`result.npz`, 4 MB each) stay out of git. They are in blob container
`20261216-rotasim-smc-slice` under `outputs/dk03-n20k/r00_n20000_s30_target_eq/` (and `r01`–`r03`), and locally.

**Question.** exp180's MCMC never converged, so its wide intervals could have come from the sampler or from the
data. dk02 made the likelihood 174x faster and corrected its phase-1 equilibrium. With that, does a sampler built for
a ridge give a posterior that independent runs reproduce, and is that posterior still wide?

**Result.** Yes to both.
- **Reproducible:** the four replicates agree. R-hat is 1.00 for every parameter, and log evidence is −287.61, −287.56,
  −287.60 and −287.58, a spread of 0.05.
- **Still wide:** `sus_r2`, `sus_r3`, `p_symp_order3plus`, `titer_gsd` and `hill_slope` keep 86–90% of their prior
  range at 90% width, and contract by 0.00–0.10 from the flat prior.
- **[Withdrawn: see Correction 2]** ~~**Not exp180's posterior:**~~ several marginals differ from exp180's in directions the target change cannot explain.
  `P(sus_r2 < 0.1)` is 0.23 against exp180's 0.08, and `P(p_symp_order2 > 0.8)` is 0.34 against 0.08.

So the width Alicia asked about belongs to the data. The shape of exp180's posterior also reflected where its walkers
got stuck.

**Expectation.** Met on 1, 2 and 4; 3 is tested at dk01's close.

| README expectation | Observed | Verdict |
|---|---|---|
| 1. R-hat < 1.05; log evidence within 0.2 | R-hat 1.00 everywhere; spread 0.05 | met |
| 2. 90% width > 0.5 of the range for `sus_r2`, `sus_r3`, `p_symp_order3plus` | 0.86, 0.88, 0.89 | met |
| 3. Slightly less mass at small `sus_r2`/`sus_r3` than dk01 | dk01 still running | tested at dk01's close |
| 4. `maternal_efficacy`, `titer_half_life_days` piled at their lower bounds | 9% and 16% of draws in the bottom 2% of the range | met |

Expectation 3 will be informative. dk02 found the corrected likelihood lower at small `sus_r2`, yet dk03 has *more*
mass there than exp180 (observation 3). If dk01 also has more mass there than exp180, exp180's shortfall was a
sampling failure.

**Learning** (flat prior → pooled posterior, `learning.py`):

| Parameter | Contraction | Shift (prior sds) |
|---|---|---|
| `log_base_beta` | 0.89 | −0.77 |
| `log_titer_median` | 0.86 | −1.35 |
| `titer_half_life_days` | 0.83 | −1.34 |
| `course_take` | 0.70 | +0.34 |
| `p_symp_order1` | 0.69 | +0.21 |
| `maternal_efficacy` | 0.58 | −1.04 |
| `p_symp_order2` | 0.46 | +0.62 |
| `sus_after_1` | 0.45 | +0.50 |
| `sus_r2` | 0.10 | −0.54 |
| `p_symp_order3plus` | 0.05 | −0.13 |
| `sus_r3` | 0.03 | −0.40 |
| `hill_slope` | 0.03 | +0.02 |
| `titer_gsd` | 0.00 | −0.02 |

![5/50/95% of each parameter, as a share of its bounds. dk03's four replicates (blue, upper four bars of each row)
coincide. exp180's four ensembles (orange, lower four bars) have medians spread over 0.14–0.28 of the range for
sus_after_1, sus_r2, titer_gsd, hill_slope, p_symp_order2 and p_symp_order3plus](figures/replicate_agreement.png)

![Pooled marginals across each parameter's bounds, dk03 (blue) against exp180 (orange). dk03 piles at sus_r2 = 0,
where exp180 dips. It pushes p_symp_order2 toward 1, where exp180 peaks near 0.25, and shifts p_symp_order1 up. It is
flat in titer_gsd, where exp180 favours low values. log_titer_median, titer_half_life_days and maternal_efficacy pile
at their lower bounds in both](figures/marginals.png)

![Posterior predictive check at 1,000 pooled draws against every likelihood term. The model's symptomatic incidence
is flat across the three age bins (medians 1.00, 1.16, 1.06 per 100 person-months [corrected; first written "child-years"]), while the data rise from 0.46 to
1.76 and 1.52. The repeat fraction (model median 0.10 against 9/65 = 0.14) and the VE (model median 0.34 against
0.355) sit inside the data's 95% intervals. The share with a first infection by 6, 12, 18 and 24 months (model
0.087, 0.186, 0.254, 0.314; observed Kaplan–Meier 0.071, 0.204, 0.265, 0.278, with Greenwood 95% intervals) overlaps
at every age, and the model runs slightly high by 24 months](figures/ppc.png)

The observed first-infection data appear only at those four ages, not as a full Kaplan–Meier curve. The MAL-ED
participant-level data stay out of figures in a public repo until their publication status is agreed with Alicia.

![The strongest dependencies. log_base_beta against sus_r2 is a curved ridge, densest at high beta and sus_r2 near
0. course_take trades against p_symp_order1 (−0.41) and with p_symp_order2 (+0.42). sus_r3 against
p_symp_order3plus shows no ridge (+0.02): where sus_r3 is near 0, p_symp_order3plus is unconstrained](figures/ridge.png)

![Tempering schedule and model runs per stage: the four replicates take the same seven stages, from phi = 0.005 to
1, with 0.97M rising to 1.97M runs per stage](figures/tempering.png)

## Observations

1. **Reproducible at the level of the whole posterior, not just R-hat.** Replicate medians agree within 0.006–0.053 of
   each parameter's range, against 0.14–0.28 for exp180's ensembles on the same parameters (figure 1).
   - exp180's between-ensemble R-hat on pooled samples, computed the same way as dk03's, is only 1.01–1.07, because
     each ensemble is so wide.
   - Alicia's 2.1–4.3 (`180_india_cohort_mcmc/analyze.py`) is a split R-hat on each ensemble's walker-averaged
     trajectory. Averaging over 28 walkers shrinks the within-chain spread, so her version flags the same differences
     between ensembles more sharply.
   - Both say the ensembles disagree, and figure 1 shows it directly.
2. **The width is in the data.** Five of thirteen parameters learn almost nothing from the flat prior: `titer_gsd`,
   `hill_slope`, `sus_r3`, `p_symp_order3plus` and `sus_r2` (contraction 0.00–0.10).
   - Three are well determined: `log_base_beta`, `log_titer_median` and `titer_half_life_days` (0.83–0.89).
   - Tighter intervals for the rest would need new data or informative priors, not more sampling.
3. **[Withdrawn: see Correction 2]** ~~**exp180's shape was partly where its walkers got stuck.**~~ Against exp180, dk03 moves mass toward `sus_r2` ≈ 0,
   `p_symp_order2` ≈ 1 and higher `p_symp_order1` (figure 2).
   - The target change works the other way at small `sus_r2`: dk02 found the corrected likelihood up to 0.37 lower
     there, so the correction alone would move mass away from it.
   - dk01, the same sampler on exp180's own likelihood, will confirm or refute this.
4. **Bound-piling is wider than the README expected.** `log_titer_median` (17% in the bottom 2% of its range),
   `titer_half_life_days` (16%) and `maternal_efficacy` (9%) press on their lower bounds. `sus_r2` has its mode at 0
   (5% of draws in the bottom 2%).
   - Where a bound has no biological basis, it is setting part of the answer.
5. **The symptomatic incidence by age is a misfit** (figure 3). The posterior predicts a nearly flat age profile:
   1.00, 1.16 and 1.06 per 100 person-months [corrected; first written "child-years"] at under 6, 6–11 and 12–23 months. The data rise: 0.46 (5 cases),
   1.76 (23) and 1.52 (16).
   - Posterior predictive tail probabilities are 0.057 at under 6 months (too few observed) and 0.065 at 6–11
     months (too many).
   - At the same time, age at first infection fits: 0.071 observed against 0.087 modelled by 6 months, and 0.204
     against 0.186 by 12 months.
   - This is the same symptomatic-incidence against first-infection tension recorded for Bangladesh in
     `calibration/CLAUDE.md`, now in India with a converged posterior. A sampler artifact can no longer explain it.
6. **The ridge is in three places.**
   - `log_base_beta` against `sus_r2` (−0.58): more transmission is offset by less reinfection susceptibility.
   - `course_take` against `p_symp_order1/2` (−0.41/+0.42), through the VE anchor.
   - `p_symp_order3plus` is unconstrained wherever `sus_r3` is small, because third infections then barely occur.
     So the `sus_r3`–`p_symp_order3plus` ridge expected in dk01's README is a wedge, not a line, and its correlation
     is +0.02.
7. **Cost and robustness.**
   - Each replicate took about 45 minutes and 11.2M model runs on one 32-vCPU spot VM, over 7 stages (figure 5).
   - Replicate r02 lost its VM at 20:15 UTC partway through stage 4. After the worker-pool fix (commit `22cc3b3`)
     it was resubmitted alone. It replayed all 864 cached batches of the interrupted stage and finished in a
     further 24 minutes, at log evidence −287.60, in line with the others.
   - The first submission ran from commit `35db518`, the resubmission from `22cc3b3`. The fix does not change the
     numbers: regression tests were bit-identical.

## Acceptance

**[Superseded: see Correction 1. Use dk04 instead.]**

Usable downstream as the India cohort posterior under this model structure, with two caveats:
- the bound-piling in observation 4;
- the incidence-by-age misfit in observation 5.

The posterior is reproducible; the structure is what limits it. It is a different target from exp180 (dk02), so do
not pool its samples or log evidence with exp180's or dk01's. Its log evidence (−287.6, within about 0.05) is the
first one on this likelihood that can be compared with other structures by Bayes factor.

## Next

Why does the model's symptomatic incidence by age stay flat when the data rise from 0.46 to 1.76 per 100
person-months [corrected; first written "child-years"], while the age at first infection fits? — `misfit-diagnosis`.
Alternative: refit with the lower bounds on `maternal_efficacy`, `log_titer_median` and `titer_half_life_days`
relaxed, where literature allows.

**Skills used:** `project-workflow`, `experiment-close` (at close); `bayes-decision-idm:coiled` (running on Coiled);
`dataviz` (figures). The design predates this track's use of the plugin.

**Branch:** live
