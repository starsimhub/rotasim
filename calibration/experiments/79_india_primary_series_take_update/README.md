# Exp 79 — India: what would an updated (higher-take) primary series deliver?

**Question.** Per AK: starting from the current fitted model (exp74's
corrected ridge), what does population and child-age-specific impact look
like as primary-series `take` improves from today's realistic range up to
~90%? No booster, no new mechanism — this is exp78's already-computed
sweep (primary-series-only, `ode_model_age_vax.py`, unchanged, corrected
ridge), re-tabulated with an age-bin breakdown (mirroring exp63's own
`analyze_by_age.py` child-bin framing) and focused specifically on the
`take`=0.5-0.90 range AK asked about.

**Plan.** Pure post-processing of exp78's already-saved raw JSONL — no new
simulations. Reuses exp63's `analyze_by_age.py` logic (individual age
bins + population-weighted `<2y` aggregate) against exp78's
`unvax_raw.jsonl`/`vax_raw.jsonl`.

**Success criteria.** A clear table/figure showing how much extra
population and child-specific impact a higher-take primary series alone
would buy, at realistic coverage, using the current best-fit ridge —
directly comparable in format to exp63's original age-bin report so AK
can set it side by side with the booster re-run (exp80).
