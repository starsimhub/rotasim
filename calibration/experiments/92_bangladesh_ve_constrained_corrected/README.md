# Exp 92 — Bangladesh: joint natural-history + two-window VE refit, corrected likelihood + severity-matched target

**Question.** exp67 (Bangladesh's VE-constrained fit) has two issues,
both caught in conversation, not assumed: (1) its natural-history
component used the OLD, pre-correction survival likelihood (exp89 fixed
this for the plain natural-history fits, but exp67 was never redone on
top of it); (2) it targeted PROVIDE's **Severe RVD** VE (63.1%), but our
model's symptomatic-detection parameterization (`DET_SYMP`, mirroring
MAL-ED's community-surveillance case definition) matches PROVIDE's **All
RVD** category far better than its severity-scored Severe RVD category —
MAL-ED isn't designed to replicate a clinical severity threshold.

**Design — both fixes applied together, plus a refinement:**
- Natural-history component: exp89's corrected visit-binned survival
  likelihood (monthly bins <12mo, quarterly 12mo+), not exp64/65's
  original.
- VE target: PROVIDE's **All RVD, traditional (unadjusted)** per-protocol
  estimates — but split into TWO separate age windows instead of one
  lumped 18wk-2y window, per AK (more resolving power for the immunity
  parameters, since the two windows should weight `sus_r2` vs `sus_r3`
  differently):
  - **Year 1 (18wk-1y): VE_TARGET=0.507, VE_SIGMA=0.0788** (from 95% CI
    32.9-63.8%, same CI-to-sigma convention as exp61/67/77:
    `(0.638-0.329)/(2*1.96)`).
  - **Year 2 (1-2y): VE_TARGET=0.244, VE_SIGMA=0.1574** (from 95% CI
    -12.5-49.2%: `(0.492-(-0.125))/(2*1.96)`).
  - Both windows computed via the same `rate_window_take` mechanism
    exp67 used (cumulative symptomatic-detected count via dose-based
    cohort model, differenced between window edges), just two separate
    windows instead of one, each contributing its own Gaussian term to
    the composite likelihood.
- `TAKE=0.74` fixed, unchanged from exp67 — not revisiting take itself in
  this experiment (that's the next, separate step per the standing plan).
- Both models (age_binned, infnum), same 6 seeds, same
  `differential_evolution`/subprocess-per-seed pattern as exp67/89.
- Vaccine-extended cohort models (`cohort_model_age_binned.py`,
  `cohort_model_infnum.py`) built by porting exp67's dose mechanism + the
  `cum_symp` accumulator onto exp89's corrected cohort ODE (not onto
  exp64/65's original one) — self-contained, no cross-experiment
  importlib monkeypatching needed (exp89 already made the Bangladesh
  worker scripts self-contained, unlike exp67's monkeypatch-into-exp64
  pattern).
- **Runs on zebra** (per AK's standing direction for heavy compute).

**Success criteria.** Does the corrected natural-history likelihood +
severity-matched, age-split VE target narrow `sus_r2`/`sus_r3` more
informatively than exp67 did (e.g. does the Year 1 window pin `sus_r2`
while Year 2 pins `sus_r3`, mirroring the mechanistic split exp62's
population-impact work already established)? And does the resulting
ridge change exp88/90/91's downstream population-impact/booster
conclusions if re-simulated under it?
