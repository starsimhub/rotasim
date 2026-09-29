# Exp 76 — India: is the `repeat_frac`→`Q25` fix robust across seeds?

**Question.** exp75 found that pinning `repeat_frac` to its exact real
value (0.1385) also brings `Q25` to 15.3mo (real: 15.1mo) — but that was
one grid point from one seed (20260929), inside a 9-point sweep whose
other points were the real point of interest. Before treating "fixing
`repeat_frac` also fixes `Q25`" as a real, decision-relevant finding, check
whether it holds across multiple independent seeds at that exact point, not
just the one that happened to land in the sweep.

**Plan.** Single grid point (`repeat_frac` pinned to 0.1385, the real
value), 6 seeds (same as exp58/71/74/75: `20260817, 1, 2, 3, 4, 5`),
reusing exp75's exact objective (`neg_objective_pin_repeatfrac`: real
IR-by-age + real corrected survival likelihood + pin on `repeat_frac`).
Subprocess-per-seed. Cheap: 6 DE fits at one point, no sweep.

**Success criteria.** If most/all 6 seeds land `Q25` in a tight band near
15.1mo (similar to exp58/71/74's seed-stability convergence), the
`repeat_frac`↔`Q25` coupling is robust and genuinely load-bearing. If seeds
scatter widely, exp75's single point was likely a favorable draw and the
coupling is weaker/less reliable than it looked.
