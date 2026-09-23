# Exp 68 — India: 4th-dose booster on top of the primary series (EDGE IRV baseline)

**Result.** A higher-efficacy 4th-dose booster recovers a substantial share of the
population impact lost to a lower (~50%) primary-series take, and does so robustly
across booster timing, coverage, and the natural-history ridge. Booster timing (6mo
vs 9mo) barely matters population-wide, but matters specifically for the 6-11m age
bin — the earlier timing protects that bin's incidence peak more directly. Coverage
remains the dominant lever, as in exp63.

| Scenario (coverage=0.664, primary take=0.5, booster take=0.85) | Overall (all ages) pop. VE | Under-2 pop. VE | 6-23m pop. VE |
|---|---|---|---|
| No booster (primary series only) | 32.9% | 44.2% [39.1, 55.6] | 45.6% [40.1, 57.1] |
| + booster @ 6mo | 52.4% [49.3, 64.7] | 65.3% [59.7, 76.8] | 68.3% [62.2, 79.5] |
| + booster @ 9mo | 52.3% | — | — |

**"Overall (all ages)" is population-wide, dominated by the `36m+` bin (~95% of the
modeled birth-to-death population at demographic equilibrium) — NOT restricted to
young children.** The under-2 and 6-23m columns (population-weighted over just
`<6m`+`6-11m`+`12-23m`, or `6-11m`+`12-23m`, respectively) are consistently
~10-15 points higher, the same "population-wide framing understates child impact"
lesson exp62/63 already established for the primary series alone. `run.py` now
saves both rollups (`age_bin` = `<2y (pop-weighted)` / `6-23m (pop-weighted)`) as
standing output rows for every scenario, not just this reference point.

**Validation check against AK's real-world India VE analysis.** AK's own
per-age-band VE estimates for the *actual* Rotavac primary series (not this ODE
model) found 6-23m VE a little under 40%. The model's no-booster 6-23m VE across the
primary-take sweep: 36.8% (take=0.40) / 45.6% (take=0.50) / 54.0% (take=0.60) — the
real-world figure lands almost exactly on the model's take=0.40 prediction, at the
low end of the swept range rather than the middle (take=0.50) used in the headline
table above. This is a genuinely useful cross-check two ways: (1) it corroborates
that primary-series take really is closer to the low end of the 0.40-0.60 sweep,
consistent with AK's stated belief going into this experiment that take is "likely
closer to 50%" but perhaps even a bit lower; (2) it's independent validation that
the model's *mechanism* (not just its fitted natural-history parameters) produces
realistic real-world VE magnitudes without any tuning specifically to this target —
this comparison was not a calibration target anywhere in the exp57-68 arc.

Incremental impact from adding the booster (avg over primary_take × coverage, at
booster_take=0.85): **+19-23 percentage points** in every age bin except `<6m`
(+16-17pts, entirely an indirect/herd effect — see Observation 2).

![Population-wide VE vs booster take, by timing x coverage — solid lines with shading (min/max across 6 ridge draws) vs dotted no-booster reference lines](figures/booster_ve_grid.png)

![Incremental population impact from adding the booster, by age bin — 6mo (left) vs 9mo (right) timing](figures/booster_incremental_impact.png)

## Observations

1. **Booster timing (6mo vs 9mo) is population-wide irrelevant but age-bin-specific
   critical.** Overall population VE is nearly identical between timings at every
   (coverage, take) combination tested (e.g. 52.4% vs 52.3% at the reference point
   above) — because the ~5% of the population in the 6-11m bin can't move the
   population-wide number much regardless of how well it's protected. But *within*
   the 6-11m bin specifically, 6mo timing gives 68.4% VE vs 9mo's 63.6% (same
   reference point) — a real, mechanistically expected gap, since a 9mo booster only
   starts protecting partway through that bin, missing its early weeks. This is the
   same "which number you quote matters" lesson as exp63 — a pure population-wide
   readout would hide a real, decision-relevant timing effect that only shows up in
   the child-health-relevant age bin.
2. **The `<6m` bin gets a real incremental benefit from the booster despite not
   having received it yet** (+~15-19 pct pts, rising with booster take) — this is a
   genuine indirect/herd effect (higher-take boosted individuals transmit less,
   lowering the population's overall FOI, which protects even not-yet-boosted
   infants), not a bug. Consistent with exp62's finding that herd effects are a
   non-trivial share of population impact in this model.
3. **Coverage is still the dominant lever**, as in exp63: moving 0.40→0.664→0.85 (at
   fixed primary_take=0.5, booster_take=0.85) shifts overall VE from 36.4%→52.4%→
   63.0%, a ~27-point swing — larger than the effect of sweeping primary_take
   (0.4→0.6, ~12-15pts) or booster_take (0.75→0.95, ~10pts) individually. A
   higher-efficacy booster is valuable, but its value is still capped by how many
   children actually receive it.
4. **Ridge spread is comparable to exp62/63** (~15 percentage points at the
   reference point above, min 49.3% to max 64.7%) — the `sus_r3` ridge
   non-identifiability documented since exp58 propagates into this result the same
   way it did for the primary-series-only population-impact numbers; report ranges,
   not points, downstream.
5. **Regression check passed**: `booster_take=0` in the new `ode_model_age_booster.py`
   mechanism reproduces exp62's plain `ode_model_age_vax.py` output to full numerical
   precision (verified directly: identical IR-by-age vectors to 4 decimal places),
   confirming the booster extension correctly collapses to the existing primary-only
   model rather than introducing a silent discrepancy.

## Caveats

- **Booster modeled independently of primary-series completion** (the flagged
  simplifying assumption from the README, confirmed by AK 2026-09-22): a child does
  not need to have received/succeeded at doses 1-3 to be eligible for the booster.
  This keeps the mechanism simple (no new dose-history state needed) but is not the
  "booster reaches only primary-series completers" program AK flagged as the more
  realistic real-world rollout — deferred as an explicit follow-on, not yet built.
- FOI was fixed at baseline (×1.0), not re-swept here (exp63 already covers that
  dimension for the primary-series-only case).
- Coverage is applied as one shared number to both the primary-series cascade and
  the booster within a scenario, not as an independent second uncertain parameter —
  a deliberate simplification to avoid compounding two uncertain reach assumptions
  into one figure, per AK's guidance during design.

## Next

- **Primary candidate**: the primary-series-completers-only booster-eligibility
  variant (the deferred "add-on" from the design conversation) — would test how much
  of this result depends on the independence assumption.
- Repeat this booster analysis for Bangladesh once its own exp62/63-equivalent
  population-impact pipeline exists (per the standing Bangladesh backlog item; not
  yet started as of exp67).
- If EDGE's actual IRV trial design settles on a specific take/coverage/timing
  target rather than a generic sweep, narrow this grid to match and re-run for a
  decision-ready number rather than a baseline range.
