# Exp 96 — Summary

**Result.** All 12 fits (6 seeds x 2 models) converged cleanly on zebra
(5-38 min/seed). Both models reproduce Malawi's real pre-vaccine
case-age shape closely (see `figures/fit_vs_data_both_models.png`) — a
broad rise from month 0 to a peak around month 5-7, then a gradual
decline through month 20+, qualitatively different from Bangladesh's
sharp, narrow 6-11m spike.

**Model selection — `infnum` wins decisively, the OPPOSITE of Bangladesh
and India:**

| model | best logL | logL range (6 seeds) |
|---|---|---|
| age_binned | -4160.72 | -4160.72 to -4162.54 |
| **infnum** | **-4131.74** | **-4131.74 to -4135.33** |

A ~29-log-unit gap favoring `infnum`. This makes mechanistic sense: an
order-based symptom model can produce a smooth, gradual decline with age
"for free" as a cohort accumulates infections over time, without needing
an explicit age-dependent term — exactly the shape Malawi shows. Bangladesh/
India needed `age_binned`'s explicit age term specifically because their
data has a SHARP, LOCALIZED spike (a feature order-accumulation alone
can't produce). This is a clean, mechanistically-explained site
difference, not a surprise finding to second-guess.

**Fitted parameters (best seed each, with caveats):**
- `age_binned`: `sus_after_1~1.0`, `sus_r2` pinned near its floor
  (0.0003-0.0007, essentially zero across all 6 seeds — a boundary
  solution), `sus_r3` completely unconstrained (0.099-0.919).
- `infnum`: `sus_after_1` ranges widely (0.28-0.90), `sus_r2` (0.06-0.37),
  `sus_r3` (0.0-0.70) — all loosely constrained.
- **Important caveat**: this is a SHAPE-ONLY fit (multinomial on
  normalized proportions) with no repeat_frac or first-infection
  survival-curve targets (no birth-cohort data exists for Malawi,
  unlike Bangladesh/India) — so the immune-ratio parameters
  (`sus_r2`/`sus_r3`) are even less identified here than they already
  are for Bangladesh/India. Treat the `sus_r2`/`sus_r3` point estimates
  as essentially uninformative; only the overall shape-reproduction
  quality (confirmed good, see figure) should be trusted from this fit.
- `p_symp` absolute values are NOT meaningfully identified by a
  shape-only multinomial fit either (only the RELATIVE pattern across
  age/order bins matters, since any overall scale cancels in
  normalization) — don't read anything into their absolute magnitudes
  (e.g. `infnum`'s best seed has `p_symp_order2~1.0` with order1/3+ both
  near 0.05, a non-monotonic pattern; plausible but should not be
  over-interpreted from a single seed given the wide ridge).

**Demographics**: Malawi birth=35/1000, death=8/1000 (World Bank,
representative mid-range estimate across the 1997-2024 span) — not
pinned to a specific year, consistent with how Bangladesh (19/6) and
India (16/7) used single representative values.

**Next (per the exp96 README's plan): Step B — forward-prediction
validation.** Simulate vaccination at coverage=0.89 across a take range,
check against (a) Madhi et al.'s Malawi-specific trial VE (49.4%, 95% CI
19.2-68.3) and (b) the observed age-shift pattern (reduction in <6m/6-11m
positivity, increase in every bin from 12m on) — the same test UK's
no-waning model (`exp30`) failed to pass. Use `infnum`'s ridge as primary
(decisive winner here), with `age_binned` as a secondary comparison per
AK's standing "test both" instruction.

**Also flagged, not yet addressed**: the methodological note AK asked to
save for later — building a non-rotavirus-diarrhea background-rate
component would let Malawi's richer surveillance data (which has
negative-test counts, unlike UK) be used as a true positivity-rate
fitting target in Step A, not just a descriptive check in Step B. See
`project_malawi_surveillance_2026_10` memory.
