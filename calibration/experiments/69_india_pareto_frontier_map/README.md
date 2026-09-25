# Exp 69 — India: mapping the `<6m`/`6-11m` Pareto frontier + parameter attribution

**Question.** Bangladesh's `02_joint_identifiability` pooled 250 optimized trials
across 5 model families into a GOF-space scatter and showed decisively that no
family reaches both the symptomatic-IR-by-age shape and the age-at-first-infection
target at once (the "Pareto tension" named in `calibration/CLAUDE.md`). India has
the same qualitative tension — repeatedly observed across exp31, exp39-44, and most
recently exp57's ODE MLE (freeing `p_symp` moves the miss from `<6m` to `6-11m`
rather than resolving it) — but, unlike Bangladesh, **never got a systematic
frontier map**. exp57's own SUMMARY names this gap directly: "worth using it to
map the frontier more systematically... rather than relying on single MLE points."
This experiment does that, and adds something exp02 didn't: **explicit parameter
attribution** — tracking every one of the 12 free parameters along the frontier to
show which ones are actually *driving* this specific tension, vs. which are
unidentified for an unrelated reason.

**Why parameter attribution matters here specifically.** AK's recollection going
in was that `sus_r3` is "not identified well," which is why the VE/impact work
(exp58/60/61/62/63) sweeps across a ridge of natural-history draws rather than
reporting one point. That's correct — but it's a **different identifiability
problem** than the one this experiment maps. exp58 found `sus_r2`/`sus_r3` sit on a
compensating ridge because the 0-35mo MAL-ED cohort barely constrains them — they
mostly determine the `36m+` bin's equilibrium composition (2nd/3rd+ infection
susceptibility), and by exp57's own model, `sus_r2`/`sus_r3` should have very
little influence on the `<6m`/`6-11m` bins specifically, since almost no one has
had 2-3 infections by that age. The working hypothesis is that the `<6m`/`6-11m`
tension is instead driven mainly by the age-keyed symptom parameters
(`p_symp_age_0_6`, `p_symp_age_6_11`) and possibly `base_beta`/`sus_after_1` (which
set order-1 dynamics, dominant at young ages) — **not** by `sus_r2`/`sus_r3`. This
experiment tests that directly rather than asserting it, and will say plainly if
it turns out to be wrong.

**Plan.**
- Reuse exp57's exact 12-parameter ODE+cohort model, bounds, and composite
  log-likelihood (`differential_evolution`, `maxiter=60`, `popsize=15`, matching
  exp57's own settings — real timing check confirms this is ~5-15 min per fit
  locally, tractable for a ~9-point grid).
- **Constrained sweep** (the method exp57's SUMMARY proposed): at each of 9 grid
  values for the target `<6m` symptomatic IR (0.10, 0.20, 0.30, 0.396 [the real
  MAL-ED value], 0.50, 0.65, 0.80, 1.00, 1.30 per 100 person-months — spanning
  below, at, and well above the data point), replace the `<6m` term in the
  composite likelihood with a strong quadratic penalty pinning the model's `<6m`
  output to that grid value, and optimize all 12 parameters freely to get the
  *best achievable* fit on everything else (real `6-11m`/`12-23m` Poisson terms,
  real repeat-fraction term, real first-infection survival term) conditional on
  that `<6m` value. This traces the Pareto frontier directly: at each x
  (achieved `<6m`), the y-axis is the best achievable `6-11m` (and the rest).
- **Outputs per grid point:** the full 12-parameter vector, achieved IR for all 4
  age bins, achieved `repeat_frac`, achieved first-infection Q25/median, and the
  achieved log-likelihood on the non-pinned terms.
- **Parameter attribution:** plot each of the 12 parameters against frontier
  position (achieved `<6m`). Parameters that move systematically and
  monotonically are the tension's drivers; parameters that stay flat/noisy across
  the whole frontier are — by this direct test — NOT part of this specific
  tension (candidates: `sus_r2`, `sus_r3`, and the maternal-titer shape
  parameters, which the working hypothesis says are irrelevant here).

**Success criteria.** A clean, monotonic-looking frontier curve in
(`<6m`, `6-11m`) space that does not pass through the real data point
(`0.396, 1.706`) — the same qualitative result as Bangladesh's exp02, now for
India, via a sharper constrained-sweep method rather than a scatter of
independent trials. Separately: a clear verdict on whether `p_symp_age_0_6`/
`p_symp_age_6_11` are the actual tension drivers (expected) and whether
`sus_r2`/`sus_r3` are genuinely flat across the frontier (expected, confirming
they're a *different*, already-documented ridge tied to the `36m+` bin — not
the same phenomenon as this young-age tension). A surprising result (e.g.
`sus_r2`/`sus_r3` moving with the frontier) would be equally important to report,
since it would mean the two "unidentifiability" stories in this arc are more
entangled than currently believed.
