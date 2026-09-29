# Exp 78 — India: re-run exp63's population-impact sweep against the corrected natural-history ridge

**Question.** exp62/63's population-impact model (`ode_model_age_vax.py`,
unchanged, coverage×take×FOI sweep) drew its 6 natural-history ridge draws
from exp58's `seed_runs.jsonl` — computed under the OLD, mis-specified
survival likelihood exp74 later fixed. Since the natural-history posterior
has moved (exp74), and downstream VE work should no longer cite exp61's
original numbers (exp77), the population-impact numbers built on the same
stale ridge are due for the same correction. This experiment reruns
exp63's exact design with ONE change: the ridge draws come from exp74's
`seed_runs.jsonl` instead of exp58's.

**Plan.** Byte-for-byte reuse of exp63's mechanism, grid, and figures —
`take` ∈ {0.5,...,0.98} (11 values), `coverage` ∈ {0.40, 0.664, 0.85},
`FOI scale` ∈ {1.0, 0.85, 0.7}, same 6-seed ridge (now exp74's), same
612-sim grid, same age-bin breakdown and 75%-impact threshold-take
analysis. No changes to `ode_model_age.py`/`ode_model_age_vax.py` — the
population-impact mechanism itself doesn't depend on the survival-
likelihood bug at all, only on which 12 core parameter draws it's handed.

**Success criteria.** A direct, side-by-side comparison against exp63's
original table: how much (if at all) do the population-impact and
required-take-for-75% numbers move once computed on the corrected ridge?
Given exp74/77 mainly affected `sus_r2` magnitude and the `Q25`/
`repeat_frac` tail fit — both largely orthogonal to `sus_r3` (which
exp63 found is what actually drives the required-take threshold) — the
expectation is these impact numbers are fairly robust to the correction,
but this should be confirmed, not assumed.
