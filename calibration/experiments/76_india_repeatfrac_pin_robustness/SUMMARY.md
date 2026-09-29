# Exp 76 — India: is the `repeat_frac`→`Q25` fix robust across seeds?

**Result — YES, robustly confirmed. All 6 independent seeds land `Q25`
within ~1 month of the real target when `repeat_frac` is pinned to its
real value.**

| seed | `<6m` | `6-11m` | `12-23m` | `repeat_frac` | `Q25` |
|---|---|---|---|---|---|
| 20260817 | 0.361 | 2.024 | 0.641 | 0.122 | 16.2 |
| 1 | 0.335 | 1.815 | 0.638 | 0.128 | 15.5 |
| 2 | 0.348 | 1.765 | 0.582 | 0.129 | 15.5 |
| 3 | 0.438 | 1.647 | 0.596 | 0.126 | 15.6 |
| 4 | 0.294 | 2.050 | 0.574 | 0.121 | 16.1 |
| 5 | 0.320 | 1.805 | 0.561 | 0.121 | 14.6 |

`Q25` range: **14.6–16.2mo** (mean 15.6mo) — real target is 15.1mo. Every
single seed lands within about 1 month of the real value, a tight,
reproducible cluster comparable to exp58/71/74's own seed-stability
convergence. This was not a lucky single draw in exp75's sweep — pinning
`repeat_frac` to 0.1385 reliably pulls `Q25` to essentially its correct
value across independent random initializations.

`repeat_frac` itself lands consistently at 0.121–0.129 (the pin doesn't
hit the exact 0.1385 target precisely — expected, since it's a soft
penalty competing against the real IR-by-age and survival terms, same
behavior seen throughout exp69/70/75) but sits close enough to drive `Q25`
to essentially its correct value regardless of the small residual
undershoot.

## Conclusion

**The `repeat_frac`↔`Q25` coupling from exp75 is real and robust, not a
sweep artifact.** This closes out the exp71→76 diagnostic arc with an
actionable, unifying finding: the natural-history model's two apparent
residual problems (repeat_frac undershoot, Q25 overshoot) are genuinely
one problem. Whatever mechanism eventually pulls `repeat_frac` up to its
real value (0.1385) in an *unconstrained* fit — rather than needing an
external pin — would very likely resolve most of the remaining Q25 gap at
the same time.

## Next

This diagnostic arc (exp69-76) is now in a good state to close. The
open, actionable item going forward is a *search/optimization* question,
not a mechanism question: why does the unconstrained DE fit (exp74)
consistently settle for `repeat_frac`≈0.10-0.11 rather than the region
this experiment shows is reachable and scores better on `Q25` once
found? Worth a look at whether a warm-started or multi-start search
(seeded from this experiment's own best-fit points) finds a genuinely
better UNCONSTRAINED optimum than exp74's — if so, that's the final
piece needed to call the natural-history model complete.
