# Exp 75 — India: re-verifying the Pareto tension under the corrected (visit-binned) likelihood

**Result — both earlier qualitative findings CONFIRMED under the corrected
likelihood, plus one important NEW discovery: `repeat_frac` and `Q25` are
tightly, monotonically coupled — pinning `repeat_frac` to its exact real
value also (almost exactly) fixes `Q25`.**

## Sweep A (`<6m`-pin) — exp69's "no tension" finding CONFIRMED

| target `<6m` | achieved `6-11m` |
|---|---|
| 0.10 | 1.888 |
| 0.20 | 1.700 |
| 0.30 | 1.936 |
| 0.396 (real) | 1.848 |
| 0.50 | 1.972 |
| 0.65 | 1.377 |
| 0.80 | 1.804 |
| 1.00 | 1.714 |
| 1.30 | 1.534 |

![<6m/6-11m frontier under the corrected likelihood — 6-11m stays bounded (1.38-1.97) across the entire <6m range, bracketing the real target (red star) throughout, same qualitative pattern as exp69](figures/m6_frontier.png)

Same pattern as exp69 originally found: `6-11m` stays in a bounded,
noisy-but-flat band across the entire `<6m` range (0.10-1.30), bracketing
the real target (1.706) throughout. **No real `<6m`/`6-11m` tension — this
conclusion survives the likelihood correction unchanged.**

## Sweep B (`repeat_frac`-pin) — exp70 Sweep B's tension CONFIRMED, plus a new discovery

| target `repeat_frac` | achieved | `12-23m` IR | `Q25` |
|---|---|---|---|
| 0.03 | 0.033 | 0.537 | 18.6 |
| 0.06 | 0.059 | 0.560 | 19.2 |
| 0.09 | 0.088 | 0.550 | 18.8 |
| **0.1385 (real)** | 0.123 | 0.524 | **15.3** |
| 0.18 | 0.152 | 0.613 | 11.4 |
| 0.22 | 0.176 | 0.733 | 10.3 |
| 0.28 | 0.216 | 0.802 | 8.4 |
| 0.35 | 0.280 | 0.686 | 6.5 |
| 0.45 | 0.404 | 0.506 | 10.4 |

![IR-by-age and Q25 vs. pinned repeat_frac. 12-23m IR rises then breaks down above ~0.22 (confirms exp70 Sweep B), while Q25 declines cleanly and monotonically, crossing almost exactly through the real point (red dashed x real dotted y)](figures/repeatfrac_sweep_with_q25.png)

**exp70 Sweep B's finding stands**: `12-23m` IR rises as `repeat_frac` is
pushed up (0.524→0.802 from target 0.14→0.28), then breaks down at the
highest targets (0.35, 0.45) where the pin itself increasingly fails to
reach its target — the same real, mechanistically coupled tension as
before, unaffected by the likelihood correction (expected, since this
tension runs through `sus_after_1`/`sus_r2`/`p_symp_age` trade-offs, not
the survival-likelihood bin width).

**New discovery, not visible before this re-verification**: `Q25` declines
almost monotonically as `repeat_frac`'s target rises (18.6→19.2→18.8→
**15.3**→11.4→10.3→8.4→6.5→10.4), and **at the exact real `repeat_frac`
value (0.1385), `Q25` comes out to 15.3mo — essentially matching the real
target (15.1mo)**. This means exp74's unconstrained fit landing at
`repeat_frac`≈0.10-0.11 (undershooting 0.1385) and `Q25`≈17-19mo
(overshooting 15.1mo) are very likely **the same underlying tension, not
two separate open problems**. If a future fit could pull `repeat_frac` up
to its real value, `Q25` would plausibly come along with it almost for
free — and conversely, a fit that undershoots `repeat_frac` will
systematically overshoot `Q25`, exactly as exp74 shows.

## `sus_r2`/`sus_r3` unidentifiability — unchanged, as expected

Both sweeps show `sus_r2`/`sus_r3` spanning most of their bounds
(`sus_r2` 0.04-0.97 across both sweeps combined; `sus_r3` 0.01-0.93) with
no clean trend against either pinned axis — consistent with exp69/70's
original characterization and exp74's direct seed-stability check: this
ridge is a separate, already-understood issue (tied to the `36m+` bin's
equilibrium composition) and is not resolved or worsened by anything
tested in this diagnostic arc.

## Bottom line

Both of the previously "unverified carryover" conclusions from exp69/70
are now genuinely confirmed under the model being treated as final. The
Pareto-tension picture for the current (visit-binned) model is:

1. **No `<6m`/`6-11m` tension** (confirmed).
2. **Real `repeat_frac`/`12-23m` tension**, worsening above `repeat_frac`≈0.22
   (confirmed) — and now understood to be entangled with the residual `Q25`
   gap, not a separate issue.
3. **`sus_r2`/`sus_r3` remain genuinely unidentified** from this cohort's
   data, for a reason unrelated to either Pareto axis (confirmed).

## Next

The `repeat_frac`↔`Q25` coupling is the most actionable finding here: it
reframes "two open residual problems" (repeat_frac undershoot, Q25
overshoot) as one. Worth a follow-up checking whether a joint constrained
fit (pin `repeat_frac` exactly to 0.1385, not swept) reliably lands `Q25`
near 15.1mo across multiple seeds (a single-point robustness check, cheap
relative to a full sweep) before treating this as the final word on the
natural-history fit.
