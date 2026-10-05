# Exp 86 — India: does the booster's dose-history-independence assumption matter?

**Question.** Every booster simulation so far (exp68/80/81/84) applies the
booster to ALL children reaching the booster age boundary, regardless of
whether they ever received a primary dose — "dose-history-blind," exp68's
one explicitly flagged simplifying assumption. Per AK: relax this —
restrict the booster to children who received **at least 1 primary dose**
(not necessarily that it "took"/seroconverted — just that they were
reached by the vaccination program at least once) — and see how much the
impact numbers change.

**Mechanism check (confirmed by reading the code, not assumed).** The
model already tracks dose RECEIPT separately from dose SUCCESS: each fine
age bin carries a `dose_level` axis `d` ∈ {0,1,2,3} (how many primary
doses received, coverage-driven), independent of the susceptibility
`order` axis (which only advances on `take`-success). The booster
currently sums over `d` and applies the same `booster_coverage ×
booster_take` regardless of `d` — that's literally the dose-independence
assumption. Restricting to `d≥1` means: zero out the booster split for the
`d=0` flow (pass it through unboosted), keep the normal split for `d≥1`.

**Scope decision — 6mo timing only, not 9mo (flagging before coding).**
For the `'6mo'` booster timing, the booster split happens exactly where
the fine→coarse collapse already loops over `d` — a small, surgical
change (condition the split on `d` at a point where `d` is already known).
For `'9mo'` timing, the booster boundary is LATER (between coarse bins
`6-9m`/`9-11m`), by which point `d` has already been collapsed away (coarse
bins carry no dose-level axis) — supporting dose-dependence there would
require carrying a `d`-stratified sub-state through `coarse[0]`, a real
structural extension, not a parameter change. Given 6mo was already the
more favorable/relevant timing in exp68/80/81, this experiment implements
the restriction for `'6mo'` only; `'9mo'` dose-dependence is flagged as
future work if wanted.

**Plan.** Modify `ode_model_age_booster.py`'s `'6mo'`-path booster split to
take a `require_prior_dose` flag; when true, zero the split for `d=0` and
apply it normally for `d≥1`. Reuse exp81's exact grid otherwise (ridge =
exp74 unconstrained, `take` ∈ {0.5, 0.6}, booster `take` 0.75-0.95,
coverage 0.40/0.664/0.85) so the ONLY variable that changes is the
dose-independence assumption — a direct, single-variable comparison
against exp81's `'6mo'` results.

**Success criteria.** How much smaller is the booster's incremental
impact once restricted to previously-dosed children? A large drop would
mean exp68-84's booster numbers have been overstating impact by crediting
unreached children; a small drop would mean the assumption was
low-consequence.
