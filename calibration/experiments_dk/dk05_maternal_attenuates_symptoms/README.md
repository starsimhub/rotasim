# dk05 — Does maternal antibody soften disease rather than only block infection?

**Parent:** `dk04_india_cohort_corrected_targets`
**Theory:** maternal antibody softens disease (T01) vs symptoms depend on age, not antibody (T02) vs the order model
suffices (T03)
**Expectation:** the maternal mean duration lengthens from about a month to several months; the share of incidence
under 6 months falls toward the data (15%); p_symp_order2 falls below p_symp_order1; the first-infection fit holds;
log evidence exceeds dk04's by more than 3.
**Refuted if:** log evidence within 1 of dk04's, or the symptom-reduction parameter's posterior includes 0 with the
incidence shape unchanged.

**Date:** 2026-12-16, written before any run. Runs in parallel with dk04, dk06, dk07 (same code base, data, prior).

**Opened before its parent closed:** by Dan Klein's choice (2026-12-16), dk04–dk07 run in parallel on the same
code base, data and prior; dk05 depends on dk04 only as the comparison, not on its result.

## The misfit and why the fit reaches for its parameters

The model's symptomatic incidence is nearly flat by age (dk03: 31% of the incidence rate under 6 months; data 15%),
while age at first infection fits. Maternal protection is the main lever that steepens the profile, but in this
model it blocks infection completely, so lengthening it delays first infection, which the data rule out; the fit
shortens it to the minimum. It then makes second infections more symptomatic than first ones (p_symp_order2 near 1),
because second infections are older on average. Full chains: `../theories/T01_maternal_antibody_attenuates_disease.md`.

## Change from dk04

Two parameters, in both the population (phase 1) and cohort (phase 2) models, including the vaccinated maternal
tracks:
- `mat_inf_protect` in [0, 1]: protection against infection during the maternal period (infection at
  (1 − mat_inf_protect) × λ × σ0). 1 = dk04 (complete block).
- `mat_symp_reduce` in [0, 1]: an infection during the maternal period is symptomatic with probability
  p_symp_order1 × (1 − mat_symp_reduce), and is detected accordingly.
An infected infant leaves the maternal stages into the first-infection course (order 0 → order 1), as after a
first infection.

**Neutral check:** with mat_inf_protect = 1 the likelihood equals dk04's to within 1e-9 at 300 random points.

## What each theory predicts

| Readout | T01 | T02 | T03 |
|---|---|---|---|
| maternal mean duration | lengthens to months | stays ~1 month | stays ~1 month |
| mat_symp_reduce | well above 0 | ~0 or unidentified | ~0 |
| share of incidence < 6 m | falls toward 15% | unchanged here | unchanged |
| p_symp_order2 vs p_symp_order1 | order2 < order1 | order2 > order1 | order2 > order1 |
| log evidence vs dk04 | > +3 | < +1 | < +1 |

## Plan

4 replicates × 20,000 particles on Coiled spot (planned as 2; raised to 4 at Dan's request before results:
replicates 1–2 as run `dk05-n20k`, 3–4 as `dk05-n20k-r23`); posterior predictive check as dk04; Bayes factor against dk04.

## Implementation notes

Added 2026-12-16, after implementation and before any Coiled run. The sections above are unchanged.

**What changed from dk04** (everything else is a byte copy of dk04 at 3497677; edits in code are marked `dk05:`):
- `model/constants.py`: `mat_inf_protect` and `mat_symp_reduce`, both uniform on [0, 1], appended to `PARAM_NAMES`
  and `BOUNDS` after `p_symp_order3plus`; `course_take` stays last. The fit has 11 parameters. `Params` carries both.
- `model/fast.py`:
  - Phase 1, `_K_parts`: the flow M_i → IS_0 at rate λ (1 − mat_inf_protect) σ0 is in K1, so the direct equilibrium
    root and `integrate_age` both include it.
  - Phase 1, `model_predict_fast`: incidence by age also counts these infections, symptomatic with probability
    p_symp_order1 (1 − mat_symp_reduce).
  - Phase 2, `cohort_generator`: maternal stages lose mass at the same rate. Every maternal state has det = 0, so
    the infection goes to IS of its order at det 1 with probability pdet = ps·DET_SYMP + (1 − ps)·det_asymp(age),
    otherwise at det 0, and ps·DET_SYMP of it goes to `IDX_CUM`. This is exactly what an ordinary det-0 infection
    does, with ps = p_symp_order[order] (1 − mat_symp_reduce).
- `target.py`: docstring only. `check_structure.py`: new (below).

**Choices made.**
1. *Vaccinated-while-maternal tracks.* Track k exits into S of order k+1: the model counts a vaccine take as one
   more prior infection, which sets both susceptibility and symptom probability. So infection on track k enters
   the order-(k+1) course with ps = p_symp_order[min(k+1, 2)] (1 − mat_symp_reduce). For the same reason its rate
   is λ (1 − mat_inf_protect) σ_{k+1}, not σ0. With σ0, a vaccine take would lower symptoms but not infection
   during the maternal period, which the dose map (S_j → S_{j+1}) does not do anywhere else.
   This only affects the VE run. At one check point, using σ0 instead moves the VE-run cohort state by up to
   6e-3, so the choice is visible but small.
2. *Course-take pin unchanged.* `MC.solve_p_U` still takes the share of infants who are maternal at each dose from
   the Erlang survival curve alone. It ignores infants who have already left the maternal stages through infection.
   Course take stays a pin defined by the maternal duration, as in dk04. The gap is not always small. Among infants
   the Erlang curve counts as maternal at the 6/10/14-week doses, the share already infected is:
   - 2–7% at the check points with FOI about 1e-3/day;
   - 10–21% at FOI 5e-3;
   - over 90% at the high-FOI corners (FOI ≥ 0.1).

   Where the gap is large, the achieved course take is above the pinned value. Making the pin follow the actual
   maternal survival is a possible follow-up. It is not part of this pre-registration.
3. *Phase-1 maternal infection uses σ0 = 1.* Nobody in the population model is vaccinated.

**Checks** (scripts for the neutral check: scratch, not committed; `check_structure.py` here):
- **Neutral check:** 300 uniform points of dk04's box, with mat_inf_protect = 1 and mat_symp_reduce uniform. Each
  side ran in its own process. 280 points are feasible on both sides, with **0 feasibility flips**, and
  **max |ΔlogL| = 0**: all 280 are bit-identical. The changes add exact zeros at mat_inf_protect = 1, so this meets
  the 1e-9 written above.
- **Structural checks** (`uv run python check_structure.py`, about 15 s). 5 feasible points, mat_inf_protect in
  [0, 0.6], maternal mean 70–189 days.
  - (a) Phase 1: a loop-written population RHS with the new flows, independent of `_K_parts`, integrated with Radau
    (rtol 1e-10) from exp55's seeded state.
    - Relative FOI error against the direct equilibrium is at most 2.5e-8. It is 1e-15 at the 3 points that settle
      within 300 years; the 2 low-FOI points needed 600 years for their damped oscillation to settle.
    - Age-bin proportions agree to 1.3e-6 or better. Symptomatic incidence by age, computed from the integrated
      state, agrees to 2.3e-8 relative.
    - In the population, 0.5–3.8% of all infections occur in maternal stages at these points.
  - (b) Phase 2: the reference `rhs_cohort` plus the new flows, independent of `cohort_generator`, integrated with
    DOP853 (rtol 1e-12). The integration is split at 12 months, and the reference `_apply_vaccine_dose` is applied
    between segments.
    - Max abs difference from `simulate_cohort_fast` over all 73 states: **2.2e-9** unvaccinated (40 months) and
      **1.1e-9** in the VE run (26 months). Up to 45% of the cohort's mass sits on the vaccinated-while-maternal
      tracks at its peak.
  - A mutation test (scratch) confirms that check (b) would catch errors in the new flows. Ignoring
    mat_symp_reduce in the integrator gives a difference of 4e-2; using σ0 on the vaccinated tracks gives 6e-3.
  - Result: **PASS**.
- **Smoke fit:** `fit.py`, 64 particles, max 3 sweeps, 4 processes. It took 6 stages and 3,644 model runs and gave
  **log evidence −281.45**; dk04's smoke gave −284.4. At 64 particles this is only a test that the pipeline runs,
  not a comparison. `test_smc_slice.py` passes.

**Reviewed before launch (2026-12-16):**
- Infection on vaccinated-while-maternal track k uses σ for order k+1, not σ0, so a vaccine take counts as one more
  prior infection, as at every other dose step. Accepted.
- **Known limitation:** the course-take pin (`solve_p_U`) still counts infants as maternal from the duration curve
  alone, ignoring those already infected during the maternal period. The share is 2–7% at FOI about 1e-3/day and much
  larger at high FOI, so the achieved course take can exceed the pin there. This affects the VE anchor only. It is
  left as is because changing the pin's definition is not part of this pre-registration; it is a question for Alicia.
