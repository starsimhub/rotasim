# Exp 93 — Bangladesh: joint natural-history + vaccine-VE + natural-immunity refit

**Question.** exp89's corrected natural-history fits (and exp64/65's
original ones) land `sus_after_1` (susceptibility retained after ONE
prior infection) at ~0.97-1.0 for every Bangladesh seed, both models —
essentially no protection from a single infection. Rogawski/PROVIDE's
natural-immunity analysis (same Mirpur, Dhaka icddr,b population as
MAL-ED Bangladesh, same twice-weekly symptomatic-surveillance frequency —
verified, not assumed) directly estimates protection from one prior RVD
episode at **61.5% (95% CI 45.0-73.0%) against any RVD** — implying
`sus_after_1` ≈ 0.385, far outside our fitted range. This experiment adds
that as a direct constraint, independent of the vaccine/`take` assumption
entirely (natural infection, not vaccination).

**Design — exp92's design (corrected likelihood + two vaccine-VE windows)
PLUS one more Gaussian term:**
- **Natural-immunity target**: compare a cohort forced to order-1 via a
  single certain "infection-equivalent" shift (coverage=1.0, take=1.0,
  applied once at the window start) against the naturally-naive cohort,
  over the SAME 18wk-2y postvaccination window Rogawski's natural-immunity
  number uses. `NI_TARGET=0.615, NI_SIGMA=0.0714` (from 95% CI
  45.0-73.0%: `(0.73-0.45)/(2*1.96)`).
- Uses the **All RVD** (not severe RVD) natural-immunity number, same
  severity-matching logic as exp92's vaccine target (our `DET_SYMP`
  isn't severity-graded).
- Everything else unchanged from exp92: corrected visit-binned survival
  likelihood, two vaccine-VE windows (Y1 50.7%, Y2 24.4%), `TAKE=0.74`
  fixed, both models, same 6 seeds.
- Three Gaussian terms now contribute to the joint likelihood: vaccine-Y1,
  vaccine-Y2, natural-immunity. All three act through the same
  `sus_after_1`/`sus_r2`/`sus_r3` chain (vaccine and natural infection
  share the identical order-advancing mechanism in this model), so this
  is a genuinely joint, not sequential, constraint.
- **Runs on zebra.**

**Success criteria.** Does adding the natural-immunity constraint pull
`sus_after_1` down off its 1.0 boundary toward something compatible with
0.385? Does it cost meaningful natural-history fit quality (a real
trade-off would mean the MAL-ED data and the natural-immunity estimate
are in tension, an important finding either way)? And does `sus_r2`/
`sus_r3` move as a side effect, given the order chain is shared?
