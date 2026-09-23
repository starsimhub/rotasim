# Exp 68 — India: 4th-dose booster on top of the primary series (EDGE IRV baseline)

**Question.** EDGE is designing trials for a new intranasal/injectable rotavirus vaccine
(IRV) concept and wants a baseline simulation of its population impact before locking in
trial design — flagged as a follow-up back on 2026-08-19 but never scoped. The premise
(per AK): a booster could plausibly reach the clinic faster than a novel primary-series
vaccine, while still delivering high impact, *if* it achieves meaningfully higher
efficacy than the primary series. This experiment extends exp62's population-impact ODE
model (age-structured, real 3-dose Rotavac schedule at 6/10/14 weeks) with a **4th
sequential dose** and asks: how much extra population impact does adding a
higher-efficacy booster buy, on top of a primary series whose real-world take is now
believed to be lower than previously swept (~50%, not up to 95%)?

**Plan.**
- **Mechanism — reuses exp62's machinery, no new state axis needed.** exp62's dose
  logic is a flow-split (fraction diverts to a higher dose-level) + order-shift
  (`_shift_order_by_1`) applied at each dose-age boundary, then the dose-level axis is
  summed away once the population reaches the 6-11m coarse bin (only cumulative
  susceptibility order matters after that, not dose history). The booster is *another*
  flow-split + order-shift event at one more age boundary, independent of whether that
  same child received doses 1-3 — see "Simplifying assumption" below. No 5th dose-level
  needed; the order-shift is keyed on current susceptibility order, which vaccination
  and natural infection already update identically.
- **Booster timing — sweep both 6mo and 9mo.**
  - **6mo** lands exactly on the existing fine-bin/coarse-bin boundary (end of the
    14-26wk window, ≈182.6 days) — the booster event is inserted right where the
    dose-level axis already collapses, no new bin needed.
  - **9mo** (≈274 days) falls inside the current 6-11m coarse bin (182.6-365.25 days),
    which must be split into two sub-bins ([6,9m), [9,11m)) to place the booster
    boundary. The rest of the coarse-bin structure (12-23m, 24-35m, 36m+) is unchanged.
- **Primary-series take — narrow sweep 0.40 / 0.50 / 0.60** (revised down from exp60-63's
  0.6-0.95 sweep; per AK, real-world take is now believed closer to ~50%, not the
  optimistic upper end used in the earlier VE-ridge work).
- **Booster take — 5-point sweep 0.75 / 0.80 / 0.85 / 0.90 / 0.95**, deliberately higher
  than the primary series to test the EDGE IRV premise (higher efficacy compensates for
  a simpler/faster-to-develop single-dose-add-on schedule).
- **Coverage — one shared sweep, 0.40 / 0.664 / 0.85** (exp60-63's low/mid/high
  convention), applied as: primary-series `C3` (with `C1=sqrt(C2)`, `C2=sqrt(C3)` per
  exp62's cascade), **and independently as the booster's own coverage** at the same
  value within a given scenario. This is one shared number per scenario, not a
  primary-coverage × booster-coverage cross product — avoids compounding two
  independently-uncertain reach assumptions into a single figure, per AK's guidance.
- **FOI — fixed at baseline (×1.0)**, not re-swept here (exp63 already covered the FOI
  dimension for the primary-series-only case; revisit if this run shows something FOI
  might interact with).
- **Ridge — all 6 of exp58's confirmed-stable `age_binned` seeds**, same as every prior
  India VE/impact experiment. `age_binned` only (exp59's decisive selection for India;
  this is not a Bangladesh-style "simulate both" case).
- **Outcome — population-level (herd-inclusive) symptomatic IR-by-age at the vaccinated
  equilibrium vs. unvaccinated**, summarized as population-impact VE per age bin,
  swept across (booster timing × primary take × booster take × coverage × ridge draw).
  Grid size: 2 × 3 × 5 × 3 × 6 = 540 equilibrium solves — comparable to exp63's 612.

**Simplifying assumption to flag for AK's review before running:** the booster is
modeled as *independent* of primary-series completion — a child doesn't need to have
received (or succeeded at) doses 1-3 to be eligible for the booster; eligibility and
take are evaluated fresh at the booster age, on whatever susceptibility order the child
currently holds. This is a deliberate baseline simplification (no new dose-history
tracking needed, avoids stacking two uncertain uptake probabilities into one number,
per the coverage discussion above) — but it does mean this experiment does **not**
model a "the booster only reaches primary-series completers" program, which may be the
more realistic real-world rollout. Flagging this explicitly since it's the one design
choice not fully settled in conversation; happy to add a completers-only variant as a
follow-on if AK wants it.

**Success criteria.** A believable, comparable-to-exp63 population-impact table
(booster timing × take × coverage → % impact by age bin), showing whether a
higher-take booster meaningfully closes the gap left by a lower (~50%) primary-series
take — and whether booster timing (6mo vs 9mo) matters given India's 6-11m incidence
peak. A genuinely useful result either way: if the booster buys back most of the
impact lost to a weaker primary series, that's a strong result for EDGE's IRV case; if
it doesn't (e.g. because most transmission-relevant protection has to arrive before the
6-11m peak, and a 9mo booster arrives too late), that's an equally important finding
for how EDGE should be framing the trial.
