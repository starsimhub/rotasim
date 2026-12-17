# dk05 — Maternal antibody that softens disease helps a little, and lengthens maternal protection to months, but misses the peak

**Date:** 2026-12-17 (fits 00:18–01:20 UTC on Coiled spot; closed the same night).
**Parent:** [`dk04_india_cohort_corrected_targets`](../dk04_india_cohort_corrected_targets/SUMMARY.md). Opened before
dk04 closed, by Dan Klein's choice (all four in parallel).

**Requested and produced.**
- Requested: dk04 plus two parameters, both in the population and cohort models:
  - protection against infection during the maternal period;
  - reduction in P(symptomatic) for infections then.
  Four replicates × 20,000 particles, the posterior predictive check, and the Bayes factor against dk04.
- Produced:
  - all of the above: runs `dk05-n20k` (replicates 1–2) and `dk05-n20k-r23` (3–4), pooled in `outputs/dk05-pooled/`;
  - `outputs/posterior_thinned.npz`, `ppc_draws.npz` and `ppc_summary.json`;
  - three figures.
- Full particle sets are in blob under `outputs/dk05-n20k/` and `outputs/dk05-n20k-r23/`.

**Question.** Can maternal antibody that softens disease, instead of only blocking infection, let infants be infected
early but rarely symptomatic, and so make the incidence profile peak?

**Result.** It helps, but only at the young end.
- **Log evidence:** −281.00 (four replicates within 0.06), **+2.2 over dk04**, a Bayes factor of about 9.
- **Maternal protection lengthens,** as predicted: the mean duration rises from dk04's 14 days to **104 days**
  [90%: 14–229].
- **Under-6 incidence falls** from 0.88 to 0.71 per 100 person-months (data 0.40).
- **The 6–11-month peak is untouched:** 0.86 against 1.71. The shape test stays at p = 0.004.
- **The two new parameters are weakly determined:**
  - protection against infection 0.50 [0.09–0.82], contraction 0.44;
  - symptom reduction 0.56 [0.06–0.96], contraction 0.03: the data barely inform it.

**Expectation.** Partly met.

| README expectation | Observed | Verdict |
|---|---|---|
| Maternal duration lengthens to several months | 14 → 104 days | met |
| Share of incidence under 6 m falls toward the data | share of cases 26% → 22%, data 11% (the README's 15% is the same data as a share of the incidence rate) | direction met, size not |
| p_symp_order2 falls below p_symp_order1 | 0.41 against 0.38 | not met (gap narrows from 0.07 to 0.03) |
| First-infection fit holds | 0.088 / 0.192 / 0.253 / 0.306 against 0.071 / 0.204 / 0.265 / 0.278 | met |
| Log evidence beats dk04 by more than 3 | +2.2 | not met |

**Refuted if** (within 1 of dk04, or symptom reduction including 0 with the shape unchanged) did not happen: +2.2 is
outside 1, and the shape did change at the young end.

**Theories.**
- **Maternal antibody softens disease (T01): weakly supported, belief to be set by Dan.**
  - Step 3 held: with partial protection allowed, the fit lengthens maternal protection instead of collapsing it.
  - The prediction holds in direction but not size: under-6 incidence falls, but not to the data.
  - The theory cannot reach the peak, which carries most of the misfit (dk04, Observation 1).
- **The age-effect rival (T02)** fits at least as well (dk06, +2.3), and dk07's form far better (+7.3).
- **The order model suffices (T03):** refuted further.

**Learning** (flat prior → pooled posterior):

| Parameter | Contraction | Shift (prior sds) |
|---|---|---|
| `log_base_beta` | 0.86 | −0.61 |
| `p_symp_order1` | 0.85 | −0.36 |
| `course_take` | 0.65 | +0.02 |
| `log_maternal_mean_days` | 0.53 | +0.42 |
| `mat_inf_protect` | 0.44 | −0.07 |
| `p_symp_order2` | 0.25 | −0.18 |
| `sus_after_1` | 0.18 | +0.20 |
| `sus_r2` | 0.15 | −0.62 |
| `p_symp_order3plus` | 0.07 | −0.26 |
| `mat_symp_reduce` | 0.03 | +0.15 |
| `sus_r3` | 0.01 | −0.36 |

![Posterior predictive check. Incidence by age: model 0.71, 0.86 and 0.79 per 100 person-months against data of 0.40,
1.71 and 0.61. The under-6 bin moves toward the data compared with dk04, while the 6–11-month peak stays far above the
model's interval. Repeat, VE and first infection fit](figures/ppc.png)

![Pooled marginals. log_maternal_mean_days now peaks near 4.8 (about 120 days) with a long left tail. mat_inf_protect
peaks near 0.55; mat_symp_reduce rises gently toward 1 but is close to flat](figures/marginals.png)

![Replicate agreement: the four replicates' bars coincide for every parameter](figures/replicate_agreement.png)

## Observations

1. **The mechanism is coherent but weak in these data.** When infants can be infected while protected, the fit makes
   maternal protection long (about 3.5 months) and partial (about 50%). That is the only way to have early infections
   (7% by 6 months) with fewer symptomatic ones. `mat_symp_reduce` itself is barely informed: there are only 5
   symptomatic cases under 6 months.
2. **The peak is beyond this mechanism.** dk05 changes only the under-6 months, so it cannot raise 6–11-month
   incidence relative to 12–23 months. That relative rise is what the data mainly ask for.
3. **Known limitation (recorded before launch):** the course-take pin ignores infants already infected while maternal.
   This affects the VE anchor only; the anchor still fits (0.347 against 0.355).
4. **Cost:** 10.2M model runs and 39–43 minutes per replicate, 6 stages. No restarts.

## Next

Does maternal attenuation add anything once symptoms depend on age? Fit Alicia's age-binned model (dk07, the best so
far) with dk05's maternal parameters added, and compare by Bayes factor — `misfit-diagnosis`, from dk07.

**Skills used:** `project-workflow`, `misfit-diagnosis`, `experiment-close`, `bayes-decision-idm:coiled`, `dataviz`.

**Branch:** live
