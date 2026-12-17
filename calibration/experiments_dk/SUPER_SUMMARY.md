# India cohort calibration: sampler, likelihood and symptom structure — super summary

**Date:** 2026-12-17. **Track:** `calibration/experiments_dk/` (dk01–dk07), branch `smc_slice_dk`.
**Builds on:** exp148 (the India cohort likelihood) and exp180 (its MCMC), in `../experiments/`.

## Bottom line

1. **The wide intervals in exp180 were mostly the data, with some sampler error on top.**
   - A tempered SMC sampler with ensemble slice moves gives posteriors that four independent replicates reproduce:
     R-hat 1.00, log evidence within 0.06.
   - Several parameters stay wide even then (`sus_r3`, `p_symp_order3plus`, `sus_r2`), so more sampling won't
     narrow them.
   - exp180's four ensembles had genuinely disagreed.
2. **On your incidence targets, the infection-order model can't fit the 6–11-month peak, and your age-binned symptom
   model can.**
   - The age-binned model is decisively preferred: +7.3 log evidence, a Bayes factor of about 1,500.
   - Two smaller age mechanisms reach only +2.2–2.3.
   - That reproduces your exp59 point-fit result (+9) with converged posteriors.
3. **The likelihood is now about 170x faster and slightly corrected.** The 60-year burn-in is replaced by a direct
   equilibrium solve, and the cohort is solved in closed form. A converged fit takes 40–90 minutes on one cloud VM.
4. **Two data and parameter issues surfaced along the way:**
   - Our first fits used a stale local incidence file (corrected; dk04 onward use your targets).
   - In the ODE models, the five maternal titer parameters reduce to one number (see the note in `notes/`).

## How we got here

| Exp | Question | Answer |
|---|---|---|
| [dk01](dk01_india_cohort_smc_slice/README.md) | Does SMC with slice moves mix on exp180's target? | Paused at stage 6 of 7 to free cloud quota; resumable. It turned out to use the stale incidence file, so it isn't a like-for-like comparison with exp180 |
| [dk02](dk02_india_cohort_fast_likelihood/SUMMARY.md) | Can the likelihood be computed much faster? | Yes, 174x faster: equilibrium as a 1-D root in the force of infection, cohort in closed form. The 60-year run hadn't settled at small `sus_r2`/`sus_r3`; the fix changes logL by up to 0.37 in the posterior |
| [dk03](dk03_india_cohort_smc_eq/SUMMARY.md) | Is the posterior on the corrected likelihood reproducible, and still wide? | Yes and yes. Its posterior and misfit numbers used the stale file (see its Corrections) |
| [dk04](dk04_india_cohort_corrected_targets/SUMMARY.md) | On your targets, with one maternal parameter, does the order model fit? | No: incidence stays flat, shape p = 0.004 |
| [dk05](dk05_maternal_attenuates_symptoms/SUMMARY.md) | Does maternal antibody that softens disease fix it? | Partly: +2.2. Maternal protection lengthens to about 104 days; the peak is still missed |
| [dk06](dk06_age_multiplier_lt6/SUMMARY.md) | Is an age term on symptoms needed (one multiplier under 6 months)? | Yes: multiplier 0.37, +2.3. The under-6 bin is fixed; the peak is missed |
| [dk07](dk07_age_binned_symptoms/SUMMARY.md) | Your age-binned model, converged and comparable? | Fits the peak, +7.3, shape p = 0.62 |

dk04–dk07 share one code base, your targets, one prior family and the same sampler: 4 replicates × 20,000 particles
each. So their log evidences compare directly. Each experiment carries its own copy of the code.

## How the four models differ

All four share the same transmission model, maternal-protection stages, detection model and likelihood terms. They
differ only in how the probability that an infection is symptomatic depends on age and infection order:

| Model | P(symptomatic \| infection) | Parameters for it |
|---|---|---|
| **dk04** | Depends on infection order only (1st, 2nd, 3rd+); the same at every age | 3 |
| **dk05** | As dk04, but infants can be infected during maternal protection, with symptoms reduced by a factor | 3 + 2 (infection protection, symptom reduction) |
| **dk06** | As dk04, times one multiplier under 6 months of age | 3 + 1 |
| **dk07** | Depends on age band only (<6, 6–11, 12+ months); the same for every order (your exp57/89/94/102 definition) | 3 |

![What each model says, from its own posterior: P(symptomatic | infection) by age at infection, with the median as a
line and the 90% interval as a bar or band. dk04 is three flat lines, one per infection order, with no age dependence.
dk05 adds a low dashed value (about 0.16) for first infections during maternal protection (median 104 days). dk06
drops every order to 0.37 of its value under 6 months. dk07 is a single step for every order: 0.19 under 6 months,
0.82 at 6–11 months and 0.31 from 12 months](figures/model_structures.png)

## Results

![Left: log evidence relative to dk04 for each of the four replicates; dk05 and dk06 sit at +2.2–2.3, dk07 at +7.3,
and each model's replicates overlap. Right: posterior predictive symptomatic incidence by age for dk04–dk07 (left to
right in each age group; dk07 solid) against the data. Only dk07 reaches the 6–11-month peak and the lower
12–23-month value](figures/model_comparison.png)

| | dk04 | dk05 | dk06 | **dk07** |
|---|---|---|---|---|
| Log evidence (4 replicates) | −283.19 | −281.00 | −280.89 | **−275.88** |
| vs dk04 | — | +2.2 | +2.3 | **+7.3** |
| Incidence < 6 / 6–11 / 12–23 m, per 100 person-months (data 0.40 / 1.71 / 0.61) | 0.88 / 0.88 / 0.77 | 0.71 / 0.86 / 0.79 | 0.41 / 1.03 / 0.84 | **0.42 / 1.74 / 0.59** |
| Shape test (posterior predictive p) | 0.004 | 0.004 | 0.042 | **0.62** |
| Maternal mean duration, median [90%] | 14 d [8–31] | 104 d [14–229] | 12 d [7–27] | 12 d [7–26] |

All four fit age at first infection (by 6, 12, 18 and 24 months), the repeat fraction and the Tamil Nadu VE anchor.
The difference is all in incidence by age.

**What the comparison says:**
- **The decisive part is age dependence beyond 6 months.** A 6–11-month bin mixes infection orders, so
  order-keyed probabilities can't make 6–11 months more symptomatic than 12–23 months. That's your exp64/65 point.
- **Making infants less symptomatic (dk05, dk06) fixes only the under-6 bin.** The two mechanisms tie, and these data
  can't tell them apart (5 cases under 6 months).
- **In dk07, `p_symp_6_11` presses toward 1** (median 0.82, mode about 0.9): nearly every infection at 6–11 months is
  symptomatic.

## What else the converged posteriors show

- **Well determined** (contraction ≥ 0.8): `log_base_beta`, the maternal duration, the age-band or first-order
  symptom probabilities, and `symp_mult_lt6`.
- **Barely informed** (contraction ≤ 0.2): `sus_r2`, `sus_r3`, `p_symp_order3plus`, and dk05's symptom reduction.
  These are where literature priors or new data would pay off.
- **Maternal immunity:** in every structure where it can only block infection, the duration presses on its 7-day
  lower bound. Early first infections (7% by 6 months) rule out long complete protection. Only partial protection
  (dk05) lets it be long.
- **Ridges:** `log_base_beta` against `sus_r2` (about −0.6), and course take against the symptom probabilities
  through the VE anchor.

## Corrections made along the way

All are noted in place in the affected SUMMARYs, with the original text kept visible.
- **Stale incidence targets (dk01–dk03).** A local `maled_data/ir_by_age_symp_india.csv` had person-time 1,095 /
  1,305 / 1,056 against your 1,264 / 1,348 / 2,629. With yours, our code reproduces your exp148 log-likelihoods to
  0.002. dk03's comparison with exp180 (Observation 3) is withdrawn as confounded.
- **Units:** incidence is per 100 person-months, not child-years (dk03).
- **Speed-up:** 174x over the full parity set, not the 186x first quoted.
- **Maternal parameters:** five titer parameters replaced by one duration from dk04 onward. The old box couldn't go
  below about 25 days. Details in `notes/2026-12-16_maternal_parameters_in_the_ODE.md`.

## Caveats

- **Targets:** all of dk04–dk07 use your logged incidence targets, pending your confirmation of the current file.
- **Course take:** the course-take pin ignores infants already infected while maternally protected. This matters
  for dk05 only, affects only the VE anchor, and the anchor still fits. Worth a look before the VE work.
- **Age calculation:** incidence by age comes from the population model's age bins, which children leave at a
  constant rate, so time in a bin varies. Age at first infection comes from the exact-age cohort model. A check found
  little effect at the posterior (dk03; theory card T04), but your hospital-surveillance fits use exact-age cohorts.

## Questions for you

1. Which India incidence file is current, and where does the repeat target (9 of 65) come from? The committed
   `process_incidence_maled.py` has no India entry.
2. Is `p_symp_6_11` ≈ 0.8–0.9 plausible? Could detection vary by age, or the 6–11-month cases cluster in calendar
   time?
3. Your hospital-surveillance (Hasso) fits favoured the order model (exp124/132). Could the different age
   calculation explain it?
4. For the VE work, which structure should be carried forward: age bands, or an age × order hybrid?
5. Can MAL-ED summaries be published in this public repo?
   - We kept observed first-infection data to aggregates at four ages.
   - Your Bangladesh and Pakistan participant-level CSVs, with ID, sex and exact age, are on GitHub on four branches.
     Removing them would mean rewriting history.

## Next experiment

Does maternal attenuation add anything once symptoms depend on age band? dk07 plus dk05's two maternal parameters,
nested, compared by Bayes factor. Alternatives:
- an age × order hybrid, to test whether the 6–11-month peak is a first-infection effect;
- resume dk01 as a pure sampler comparison.

## Where things are

- **This track:** `README.md` (status and experiment tree), `theories/` (cards T01–T04: T02 supported, T01 weakly
  supported, T03 refuted), `figures/` and `compare_models.py` (the two figures above), `notes/` (the maternal note).
- **Each experiment folder:** README (the pre-registration), SUMMARY, figures, `outputs/` (thinned posterior and
  predictive draws), and its own code with `run.sh`.
- **Full particle sets:** blob container `20261216-rotasim-smc-slice`, under `outputs/<run>/`.
