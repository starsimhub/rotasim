# Exp 96 — Malawi: pre-vaccine natural-history anchor + post-vaccine age-shift validation

**Question.** This project's cross-setting achieved-VE program has UK
(high-income, surveillance-only), Bangladesh and India (LMIC, MAL-ED
birth cohorts + surveillance), but no African representation — MAL-ED's
only African sites are Tanzania (too sparse: 21 total diarrhea episodes
site-wide, confirmed via direct Cox-model replication, see
`project_maled_cox_natural_immunity_2026_10` memory) and South Africa
(not representative of LMIC Africa, higher achieved VE in the Madhi et
al. 2010 NEJM trial: 76.9% vs. Malawi's 49.4% in the same trial). AK has
QEH (Queen Elizabeth Central Hospital, Blantyre) surveillance data
(1997-2024) — all diarrhea cases with rotavirus test result and age at
testing, ~8,800 total cases, 2,811 positive, near-universal testing
(99.9%) — structurally the same kind of data (positives + negatives by
age) that powered the UK (`exp28`/`exp30`) and India/TN surveillance
arcs, not a birth cohort, but entirely sufficient for that method.

**Why this matters beyond "a new site": exp30's own SUMMARY explicitly
flagged the next needed test.** UK's pre-vaccine `infnum` calibration
(`exp28`), forward-predicted at take=0.9, reproduced the UK's observed
test-negative VE (~77%, model 0.74) but **failed to reproduce the
post-vaccine age-distribution shift** (case mass should move from 6-11mo
into 24-35mo; the no-waning model barely moved it) — diagnosed as a
missing vaccine-waning mechanism. `exp30` called for repeating this
forward-prediction "in a high-FOI LMIC" as "the natural second setting
for calibrating LMIC (faster) waning." India's own TN pre/post
comparison turned out to be mostly a rollout TRANSIENT (caught too early
post-introduction, 2018-2019), not a clean test of this. **Malawi's data
gives a clean test**: coverage reached 92% already in the first full
year after introduction (2013) and stayed stable (85-94%) through 2024
with no directional drift — so the observed pre/post shift is a genuine
stabilized signal, not a rollout artifact, the same interpretation as
UK's.

**Malawi's own observed pre/post shift (1997-2011 pre, excluding 2012
rollout year, 2013-2024 post), positivity rate by age bin:**
| bin | pre | post | change |
|---|---|---|---|
| <6m | 39.6% | 31.7% | −7.9pt |
| 6-11m | 38.6% | 31.7% | −6.8pt |
| 12-23m | 24.5% | 32.1% | +7.6pt |
| 24-36m | 11.2% | 19.3% | +8.1pt |
| ≥36m | 3.1% | 11.5% | +8.4pt |

A clean crossover: reduction in the two youngest bins, increase in every
bin from 12 months on — the same qualitative pattern UK's no-waning
model couldn't reproduce.

**Plan — two steps, mirroring UK's exp28→exp30 structure but using the
faster ODE direct-fit pipeline (exp57+ style) instead of the older
ABM/HM approach:**
1. **Natural-history anchor**: fit the ODE cohort model's age-structured
   transmission parameters to Malawi's pre-vaccine (1997-2011) positivity-
   by-age SHAPE (relative age-distribution, not an absolute incidence
   rate — no birth-cohort denominator exists here, same limitation UK
   had). Gives Malawi its own `sus_after_1`/`sus_r2`/`sus_r3`/FOI,
   independent of Bangladesh/India's fitted values.
2. **Forward-prediction validation**: simulate vaccination at
   coverage=0.89 (the stable observed value) across a take range,
   compare against two targets: (a) Madhi et al. 2010 NEJM's
   Malawi-specific trial VE (49.4%, 95% CI 19.2-68.3) as the achieved-VE
   magnitude check: what take reproduces it; (b) the observed age-shift
   above as the structural check: does the model (no-waning, matching
   UK's exp30 structure) reproduce the <12mo reduction AND the 12mo+
   increase, or does it fail the same way UK's did?

**Success criteria.** If Malawi's no-waning forward-prediction fails the
age-shift test the same way UK's did, that's a second independent LMIC-
and-HIC-spanning site pointing at a missing waning mechanism — strong,
decision-relevant evidence for prioritizing that model extension. If
Malawi's dynamics let a no-waning model pass where UK's didn't, that's
also informative (would suggest the shift depends on something other
than waning alone, e.g. take/FOI-dependent dynamics). Either outcome
advances the cross-setting program meaningfully.

**Not in scope for this experiment**: building an actual waning
mechanism (a real model extension, not a parameter fit) — that's a
follow-up gated on this experiment's result, same sequencing exp30
itself used.
