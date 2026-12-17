# dk06 — An age term on symptoms is needed: one multiplier under 6 months (0.37) fixes the young end, not the peak

**Date:** 2026-12-17 (fits 00:29–01:35 UTC on Coiled spot; closed the same night).
**Parent:** [`dk04_india_cohort_corrected_targets`](../dk04_india_cohort_corrected_targets/SUMMARY.md). Opened before
dk04 closed, by Dan Klein's choice (all four in parallel).

**Requested and produced.**
- Requested: dk04 plus one multiplier on P(symptomatic) under 6 months of age, in the population model's under-6 bin
  and a new under-6-month cohort regime. Four replicates × 20,000 particles, the posterior predictive check, and Bayes
  factors against dk04 and dk05.
- Produced:
  - all of that: run `dk06-n20k`;
  - `outputs/posterior_thinned.npz`, `ppc_draws.npz` and `ppc_summary.json`;
  - three figures.
- Full particle sets are in blob under `outputs/dk06-n20k/`.

**Question.** Is an age term on symptoms needed beyond infection order? This is the smallest version of the question
in Alicia's intake, nested in dk04.

**Result.** Yes, and the multiplier is well determined.
- **The multiplier is 0.37** [90%: 0.16–0.73; contraction 0.90]. Infants under 6 months are about a third as likely to
  be symptomatic per infection as the order model says.
- **Log evidence:** −280.89 (four replicates within 0.05), **+2.3 over dk04**, a Bayes factor of about 10.
  It is level with dk05 (+0.1).
- **The under-6 bin now fits** (0.41 against 0.40 per 100 person-months).
- **The 6–11-month peak still falls short** (1.03 against 1.71), and 12–23 months runs high (0.84 against 0.61). The
  shape test gives p = 0.042.

**Expectation.** Mostly met.

| README expectation | Observed | Verdict |
|---|---|---|
| Multiplier well below 1 (about 0.3–0.5) | 0.37 [0.16–0.73] | met |
| Log evidence beats dk04 by more than 3 | +2.3 | not met |
| p_symp_order2 falls back below p_symp_order1 | 0.36 against 0.46 | met |
| Maternal duration stays short | 12 days [7–27] | met |

**Refuted if** (multiplier interval includes 1, or gain < 1) did not happen.

**Theories.**
- **Symptoms depend on age beyond infection order (T02): supported.**
  - Steps 2 and 3 held: the order model cannot single out an age.
  - The predicted multiplier and the ordering of the symptom probabilities both came out as stated.
  - The size of the evidence gain fell short of +3; dk07's fuller age form takes it to +7.3.
- **Maternal antibody softens disease (T01):** dk06 matches dk05's evidence with one parameter instead of two, and with
  maternal protection staying short. So these data cannot tell the two mechanisms apart at the young end.
- **The order model suffices (T03):** refuted.

**Learning** (flat prior → pooled posterior):

| Parameter | Contraction | Shift (prior sds) |
|---|---|---|
| `symp_mult_lt6` | 0.90 | −1.05 |
| `log_base_beta` | 0.88 | −0.69 |
| `log_maternal_mean_days` | 0.88 | −1.21 |
| `p_symp_order1` | 0.85 | −0.09 |
| `course_take` | 0.65 | −0.16 |
| `p_symp_order2` | 0.31 | −0.38 |
| `sus_after_1` | 0.27 | +0.33 |
| `sus_r2` | 0.13 | −0.58 |
| `p_symp_order3plus` | 0.03 | −0.19 |
| `sus_r3` | 0.02 | −0.35 |

![Posterior predictive check. Incidence by age: model 0.41, 1.03 and 0.84 per 100 person-months against data of 0.40,
1.71 and 0.61. The under-6 bin now matches; the 6–11-month peak is still above the model's interval and 12–23 months
is a little high. Repeat, VE and first infection fit](figures/ppc.png)

![Pooled marginals. symp_mult_lt6 peaks near 0.35, with almost no mass above 1. log_maternal_mean_days piles against
its 7-day lower bound. p_symp_order1 centres near 0.46](figures/marginals.png)

![Replicate agreement: the four replicates' bars coincide](figures/replicate_agreement.png)

## Observations

1. **The age term at the young end is real but only half the story.** It fixes the under-6 bin exactly. But with
   order-keyed probabilities above 6 months, the model still can't make 6–11 months more symptomatic than 12–23 months.
   It moves only part of the way (1.03 against 1.71).
2. **Maternal protection presses on its lower bound** (12% of draws within a day of 7 days). With the age term carrying
   the low infant symptoms, the fit has no use for maternal blocking of infection. This mirrors dk04 and contrasts with
   dk05, where protection is partial and long.
3. **dk05 and dk06 tie** (−281.00 against −280.89): two different mechanisms for fewer symptomatic infants, equally
   supported. The data can't discriminate them; the 5 cases under 6 months carry little information.
4. **The multiplier's upper tail is inert** above 1/max(p_symp) because of the cap at 1, as noted before launch. The
   posterior has almost no mass there.
5. **Cost:** 12.7M model runs and 60–65 minutes per replicate, 7 stages; the extra regime costs about 25% per run.
   No restarts.

## Next

The peak needs symptoms to depend on age through 6–11 and 12+ months too, which Alicia's age-binned structure (dk07)
gives. See dk07 for the comparison and the next step.

**Skills used:** `project-workflow`, `misfit-diagnosis`, `experiment-close`, `bayes-decision-idm:coiled`, `dataviz`.

**Branch:** live
