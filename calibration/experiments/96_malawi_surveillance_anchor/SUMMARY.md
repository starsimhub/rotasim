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

## Step B — forward-prediction vaccine validation (added 2026-10-21)

`run_vaccine_validation.py`: Rotarix 2-dose at 6/10wk, take swept 0.40-0.95,
Step A's fitted ridges held fixed (no refit). Two checks:

**VE magnitude** (direct, coverage=1.0, 10wk-12mo, vs. Madhi et al. 49.4%):
`infnum` reaches the target at take≈0.67; `age_binned` tops out at ~18%
even at take=0.95 — it cannot reach the target on this ridge.

![Direct VE vs take, both models, vs Madhi target](figures/ve_vs_take.png)

**Age-shift structure.** Population-weighted case-age proportions
(coverage=0.89 mix of vaccinated/unvaccinated cohorts, NO herd effects —
birth-cohort approximation), at each model's VE-matching take, vs. the real
shift in the age distribution of positive cases (pre N=1451, post N=1147):

| bin | real pre→post | age_binned (take 0.95) | infnum (take 0.67) |
|---|---|---|---|
| <6m | 30.5→10.1 (**−20.3**) | 31.0→33.4 (+2.4) | 30.8→60.1 (**+29.2**) |
| 6-11m | 45.8→44.7 (−1.1) | 45.7→44.3 (−1.4) | 47.7→28.2 (−19.5) |
| 12-23m | 21.4→39.1 (**+17.7**) | 21.7→20.6 (−1.0) | 19.9→10.6 (−9.3) |
| 24-36m | 2.2→4.9 (+2.7) | 1.4→1.4 (0.0) | 1.4→1.0 (−0.5) |
| ≥36m | 0.1→1.2 (+1.1) | 0.3→0.4 (0.0) | 0.3→0.2 (−0.1) |

Both models' *pre* proportions match the real pre distribution closely
(the Step A fit). Neither reproduces the real shift: the real data moves
case mass out of <6m into 12-23m; `age_binned` barely moves anything (the
UK exp30 failure mode); `infnum` moves mass the **opposite** way, into <6m.
Plausible mechanism for infnum: vaccination advances infection order, and
infnum's fitted symptom pattern makes order-2 infections nearly always
symptomatic (`p_symp_order2≈1.0`, orders 1/3+ ≈0.05), so vaccinated infants
whose first natural infection is now "order 2" become highly symptomatic
early. Not verified. Two caveats: (1) no herd effects in this
approximation — the population model (exp98) redoes this properly;
(2) **correction**: an earlier in-conversation version of this table
compared model case PROPORTIONS against real POSITIVITY RATES (different
quantities); the table above uses real positive-case proportions, the
like-for-like target. The qualitative conclusion was the same either way.
