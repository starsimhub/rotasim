# Exp 100 — Malawi: age-modulated symptoms on top of monotone infnum

**Question.** [Exp99](../99_malawi_infnum_monotone_symp/SUMMARY.md) showed
that forcing infnum's P(symptomatic) to be non-increasing in infection
order costs ~25 log-units of natural-history fit (best −4157.29 vs
exp96's −4131.74) and collapses the VE fit to 5–10% (target 49.4%). The
unconstrained infnum was carrying the Malawi case-age curve through a
low/high/low order pattern (0.05/0.9/0.05). Can an explicit age term in
the symptom model carry that shape instead, so that the biologically
sensible monotone order effect costs little and the VE target is
reachable again? Per AK (2026-10-21), this is the preferred next step;
the Pitzer-style separate vaccine-status tracking is deferred (a
structurally different model from the other sites in this arc).

**Plan.**
- Symptom model: `P(symp | order, age) = p_age[bin] × m_order`, with
  `p_age` free in [0,1] for the three age_binned bins (<6m, 6–11m, 12m+;
  same bins as exp96/97 age_binned), and order multipliers
  `m1 = 1`, `m2 = r2`, `m3+ = r2·r3` with `r2, r3 ∈ [0,1]` (monotone by
  construction, same ratio convention as exp99/susceptibility). Probability
  stays in [0,1] because every factor is.
- Nesting makes the comparison clean: `r2 = r3 = 1` recovers age_binned
  symptoms; equal `p_age` recovers exp99's monotone infnum. Two extra free
  parameters over age_binned (5 vs 3 symptom parameters), one fewer
  structural constraint than exp99.
- Susceptibility, maternal-immunity, titer parameters and bounds: unchanged
  from exp96/97/99. Vaccination mechanism unchanged (a dose advances the
  order counter; with monotone `m_order` this can no longer raise a first
  natural infection's symptom probability above its age-specific value
  other than through age).
- Two modes, same 6 seeds as exp96/97/99 (20260817, 1–5), on zebra
  (check `uptime`/`ps` first; it is shared):
  - `shape`: exp96's multinomial case-age-shape likelihood only.
  - `ve`: shape + exp97's VE Gaussian term (Madhi 49.4% ± 12.5%,
    10wk–12mo, take 0.6, Rotarix 6/10wk).
- Implementation: new `cohort_model_infnum_age.py` combining exp99's
  infnum cohort model (cum_symp accumulator is per-order) with an
  age-keyed symptom term as in exp97's `cohort_model_age_binned.py`
  (cum_symp rate must now be keyed on both age and order); adapt
  `run_one_seed.py` from exp99. Smoke-test locally under the real
  multiprocessing path before launching, with `OMP_NUM_THREADS=1` set
  before numpy import.

**Success criteria / what each outcome means.**
- Shape logL within a few log-units of exp96's unconstrained infnum
  (−4131.74) AND `ve` reaching 49.4% ± 12.5%: age carries the shape,
  and monotone infnum+age is a defensible Malawi model — hand the `ve`
  ridge to a rerun of exp98's population-impact / age-shift analysis.
- Shape logL beats exp99 (−4157.29) and age_binned (−4160.72) but stays
  well short of −4131.74: partial rescue; report how much of the gap
  closes and whether VE moves toward target.
- No meaningful gain over exp99: the order-accumulation mechanism is
  reproducing the age curve for non-symptom reasons (susceptibility
  structure); revisit the Pitzer-style decoupling or the susceptibility
  parameterization.
- Report the fitted `p_age` and `r2, r3` per seed, and any seeds whose
  P(symp) is degenerate (exp99 seed 5 collapsed to zeros on orders 2+).
