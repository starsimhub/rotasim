# Exp 70 — India: does forcing `Q25`/`repeat_frac` toward their real values degrade the IR-by-age fit?

**Question.** exp69 mapped the `<6m`/`6-11m` axis and found no real tension there
— but also found, at every single grid point regardless of the `<6m` constraint,
that `Q25` overshoots (18-22mo vs. real 15.1mo) and `repeat_frac` undershoots
(0.055-0.107 vs. real 0.138). That's suggestive of a *different* tradeoff — IR-
by-age shape vs. the survival/repeat structure — but exp69 never actually forced
`Q25` or `repeat_frac` toward their real values and watched what happens to IR.
This experiment runs that test directly, mirroring exp69's method but pinning
the OTHER axis.

**Plan.** Two sweeps, same 12-parameter ODE+cohort model and DE settings as
exp69/exp57:
- **Sweep A (`Q25`-pin):** replace the survival-curve likelihood term with a
  penalty pinning the model's `Q25` to each of 9 grid ages
  (10, 12, 14, 15.1 [real], 17, 19, 22, 26, 30 months — spanning below the real
  value, since exp69 never saw the model go below 18, and above it). Keep the
  REAL `<6m`/`6-11m`/`12-23m` Poisson terms and the real `repeat_frac` term at
  full weight. Watch whether IR-by-age degrades as the pin approaches/passes
  15.1mo.
- **Sweep B (`repeat_frac`-pin):** mirror image — pin `repeat_frac` to 9 grid
  values (0.03, 0.06, 0.09, 0.138 [real], 0.18, 0.22, 0.28, 0.35, 0.45), keep
  the real IR-by-age terms and the real survival-curve term at full weight.
- Same parameter-attribution tracking (all 12 params vs. grid position) as
  exp69, so we again get a clean read on which parameters drive whichever
  tradeoff shows up, and can check once more whether `sus_r2`/`sus_r3` are
  involved.
- Run directly on zebra this time (not local-then-migrate) — exp69 established
  ~8min/grid-point there at `DE_WORKERS=60`; 18 points total (9+9) ≈ 2.5hrs.
  Will check zebra's load again before launching.

**Success criteria.** If IR-by-age visibly degrades as `Q25` is pinned toward
15.1mo (or `repeat_frac` toward 0.138), that confirms the real Pareto tension in
this model is IR-shape vs. survival/repeat structure, not the `<6m`/`6-11m` bin
pair — a genuinely decision-relevant correction (it would mean no amount of
symptom-model tuning fixes the standing MAL-ED fit; something structural about
detection/repeat-infection dynamics is at odds with the incidence shape). If IR
stays fine even when `Q25`/`repeat_frac` are pinned near-real (i.e. the model
CAN hit all of them with the right combination, just not the one exp57/69's
optimizer runs happened to land on), that would instead point back toward a
search/optimizer issue rather than a structural one — equally important to
know, and would argue for revisiting DE settings or trying multi-seed/multi-
start before concluding anything is structurally impossible.
