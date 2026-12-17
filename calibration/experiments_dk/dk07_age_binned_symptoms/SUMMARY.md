# dk07 — Alicia's age-binned symptom model fits the peak and is decisively preferred (+7.3 log evidence)

**Date:** 2026-12-17 (fits 00:17–02:00 UTC on Coiled spot; closed the same night).
**Parent:** [`dk04_india_cohort_corrected_targets`](../dk04_india_cohort_corrected_targets/SUMMARY.md). Opened before
dk04 closed, by Dan Klein's choice (all four in parallel).
**Uses:** `dk05_maternal_attenuates_symptoms`, `dk06_age_multiplier_lt6` (their outputs, for the model comparison).

**Requested and produced.**
- Requested: Alicia's age-binned structure, P(symptomatic) by age band (<6, 6–11, 12+ months) for every infection order,
  in place of dk04's order-keyed probabilities. Four replicates × 20,000 particles, the posterior predictive check, and
  Bayes factors against dk04–dk06.
- Produced:
  - all of that: runs `dk07-n20k` and `dk07-n20k-r23`, pooled in `outputs/dk07-pooled/`;
  - `posterior_thinned.npz`, `ppc_draws.npz` and `ppc_summary.json`;
  - three figures here, and the cross-model comparison at the track level (`../compare_models.py`, which draws
    `../figures/model_comparison.png` and `../figures/model_structures.png`; moved there 2026-12-17).
- The definition was taken from her code: `p_symp_of_age_months` in exp57 `cohort_model.py`, also in exp89/94/102.
- A first cluster for replicates 3–4 never started: Azure's spot quota is 600 cores in westus2, and we were at 576.
  It ran once dk01 was paused. Nothing was lost.

**Question.** On corrected targets and with converged posteriors, does Alicia's age-binned structure beat the
infection-order structure, and how does it compare with the two smaller age mechanisms (dk05, dk06)?

**Result.** Yes, decisively.

| | log evidence (4 replicates) | vs dk04 | incidence <6 / 6–11 / 12–23 m (data 0.40 / 1.71 / 0.61) | shape test p |
|---|---|---|---|---|
| dk04 infection order only | −283.19 (±0.02) | 0 | 0.88 / 0.88 / 0.77 | 0.004 |
| dk05 + maternal antibody softens disease | −281.00 (±0.03) | +2.2 | 0.71 / 0.86 / 0.79 | 0.004 |
| dk06 + symptom multiplier under 6 m | −280.89 (±0.03) | +2.3 | 0.41 / 1.03 / 0.84 | 0.042 |
| **dk07 symptoms by age band** | **−275.88 (±0.02)** | **+7.3** | **0.42 / 1.74 / 0.59** | **0.62** |

- **Bayes factors:** dk07's +7.3 over dk04 is a factor of about 1,500, and its +5.0 over dk05 and dk06 a factor of
  about 150. It has the same number of parameters as dk04.
- **It reproduces the peak:** 1.74 against 1.71 per 100 person-months. It also keeps the first-infection, repeat and
  VE fits.
- **The fitted symptom probabilities, whatever the infection order:**
  - under 6 months: **0.19** [90%: 0.08–0.38];
  - 6–11 months: **0.82** [0.56–0.98];
  - 12 months on: **0.31** [0.20–0.47].

**Expectation.** Partly met.

| README expectation | Observed | Verdict |
|---|---|---|
| Beats dk04, by an amount near Alicia's ~9 log-likelihood units (exp59) | +7.3 log evidence | met |
| Close to dk05 and dk06 | +5.0 above both | not met: decisively better |

**Refuted if** (below dk04) did not happen.

**Theories.**
- **Symptoms depend on age (T02): strongly supported.**
  - Steps 2–3 held: order-keyed probabilities can't single out an age.
  - Step 4's point-fit result reproduces with converged posteriors: +7.3 here against her ~9.
  - The prediction holds, and more strongly than predicted.
- **Maternal antibody softens disease (T01):** not needed to fit these data once symptoms depend on age; maternal
  protection again presses on its 7-day bound. Whether attenuation adds anything on top of age bands is untested
  (Next).
- **The order model suffices (T03):** refuted.

**Learning** (flat prior → pooled posterior):

| Parameter | Contraction | Shift (prior sds) |
|---|---|---|
| `p_symp_12plus` | 0.92 | −0.61 |
| `log_base_beta` | 0.90 | −0.77 |
| `log_maternal_mean_days` | 0.89 | −1.22 |
| `p_symp_lt6` | 0.89 | −1.01 |
| `p_symp_6_11` | 0.79 | +1.04 |
| `course_take` | 0.77 | +0.26 |
| `sus_after_1` | 0.50 | +0.57 |
| `sus_r2` | 0.19 | −0.61 |
| `sus_r3` | 0.04 | −0.36 |

![Model comparison. Left: log evidence relative to dk04 for each replicate. dk05 and dk06 sit about 2.2–2.3 above dk04,
dk07 about 7.3 above, and each model's four replicates overlap. Right: posterior predictive incidence by age for
dk04–dk07 against the data. Only dk07 (solid) reaches the 6–11-month peak and the lower 12–23-month value](../figures/model_comparison.png)

![Posterior predictive check for dk07. Incidence by age: model 0.42, 1.74 and 0.59 per 100 person-months against data
of 0.40, 1.71 and 0.61, all inside the model's intervals. Repeat (0.09 against 0.14), VE (0.35 against 0.355) and first
infection at 6–24 months fit](figures/ppc.png)

![Pooled marginals. p_symp_lt6 peaks near 0.17 and p_symp_12plus near 0.30. p_symp_6_11 rises toward its upper bound,
peaking near 0.9. log_maternal_mean_days piles against its 7-day lower bound](figures/marginals.png)

![Replicate agreement: the four replicates' bars coincide](figures/replicate_agreement.png)

## Observations

1. **The structure question has a clear answer on these data.** The question in Alicia's intake was whether an age
   term is needed beyond infection number. With age bands for every order, the evidence gain is +7.3. A single
   under-6 multiplier gains only +2.3. The decisive part is age dependence at 6–11 months against 12+ months, which
   order-keyed probabilities can't express (the 6–11 bin mixes orders: Alicia, exp64/65).
2. **The 6–11-month band is pushed to the edge.** `p_symp_6_11` is 0.82 with its mode near 0.9: nearly every infection
   at 6–11 months must be symptomatic, while only 19% under 6 months and 31% from 12 months are. Before taking that
   as biology, check two things in the data:
   - **Detection by age:** symptomatic detection is assumed flat at 0.68 (`DET_SYMP`).
   - **The 6–11 bin itself:** 23 cases in 1,348 person-months; whether there was any clustering or a seasonal outbreak
     in calendar time.
3. **Maternal protection presses on its 7-day bound** (13% of draws within a day), as in dk04 and dk06. In every
   structure where maternal immunity can only block infection, the data want it gone.
4. **Against hospital surveillance:** Alicia's Hasso surveillance fits favoured the order model (exp124/132). This
   cohort result points the other way. One untested reason, from our sweep of her code, not her conclusion: those
   pipelines take case ages from the exact-age cohort model, these fits from the population model's age bins. The
   difference is worth reconciling with her before the structure is fixed for the VE work.
5. **Cost:** 13.0M model runs and 86–91 minutes per replicate, 7 stages; three cohort regimes make each run about 70%
   slower than dk04. No restarts.

## Next

Does maternal attenuation add anything once symptoms depend on age band? Fit dk07 plus dk05's two maternal
parameters (nested), and compare by Bayes factor — `misfit-diagnosis`.
Alternatives:
- an age × order hybrid (bands for first infections, order decline after) to test whether the 6–11 peak is a
  first-infection effect;
- a check of the 6–11-month data and detection (Observation 2) with Alicia.

**Skills used:** `project-workflow`, `misfit-diagnosis`, `experiment-close`, `bayes-decision-idm:coiled`, `dataviz`.

**Branch:** live
