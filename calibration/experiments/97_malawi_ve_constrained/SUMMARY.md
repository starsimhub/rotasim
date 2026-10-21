# Exp 97 — Summary

**Result.** All 12 fits (6 seeds x 2 models) converged on zebra. The two
models diverge sharply — `age_binned` structurally cannot satisfy the VE
constraint at all, while `infnum` satisfies it almost for free and gets
a real, substantial identifiability payoff.

## age_binned — VE constraint cannot be satisfied (confirms exp96 Step B)

| seed | VE achieved | nh_logL |
|---|---|---|
| all 6 | **0.11–0.14** | -4161.2 to -4163.8 |

Target was 0.494±0.125. Every single seed, with full joint-optimization
freedom (not just the take-sweep from exp96 Step B), lands at VE≈0.11-0.14
— nowhere near the target, and barely moves from exp96's unconstrained
optimum (cost only ~0.4 log-units). **This confirms Step B's finding was
not an artifact of only sweeping `take`** — `age_binned` genuinely cannot
reproduce Malawi's real-world VE under this model structure, full stop.
Consequently the VE constraint provides essentially **no** identifiability
benefit for `age_binned`: `sus_r2` stays pinned at its floor (0.0006-0.0013,
barely different from exp96's 0.0003-0.0007) and `sus_r3` only narrows
modestly (0.26-0.80 vs. exp96's 0.10-0.92). A constraint that can't be
satisfied can't usefully constrain anything.

## infnum — VE constraint satisfied almost for free, with a real
identifiability payoff

| seed | VE achieved | nh_logL |
|---|---|---|
| 20260817 | 0.431 | -4131.75 |
| 1 | 0.447 | -4131.77 |
| 2 | 0.448 | -4131.77 |
| 3 | 0.447 | -4131.77 |
| 4 | **0.504** | -4135.28 |
| 5 | 0.473 | -4133.99 |

Target 0.494±0.125 — every seed lands within the CI, several essentially
on target. Cost is negligible: best nh_logL -4131.75 vs. exp96's
unconstrained -4131.74 (0.01 log-units — functionally free, matching the
"VE data is compatible with the natural-history fit" pattern seen
repeatedly for Bangladesh/India).

**Real narrowing on both `sus_r2` and `sus_r3`:**

| parameter | exp96 (unconstrained) | exp97 (VE-constrained) | change |
|---|---|---|---|
| `sus_r2` | 0.060 – 0.365 (span 0.305) | 0.264 – 0.459 (span 0.195) | **~36% narrower** |
| `sus_r3` | 0.000 – 0.703 (span 0.703) | 0.000 – 0.311 (span 0.311) | **~56% narrower** |

This is a notably clean result compared to Bangladesh/India's own VE-
constrained refits, where `sus_r3` in particular usually stayed
essentially untouched by the VE constraint (the vaccine mechanism mostly
acts through `sus_r2`, the order-1->2 transition). Here `sus_r3` narrows
*more* than `sus_r2` does — plausibly because Malawi's 2-dose Rotarix
schedule (6/10wk) combined with `infnum`'s order-accumulation structure
lets the VE window reach further into the order chain than Bangladesh/
India's dosing schedules did under `age_binned`.

## Conclusion

**`infnum` is now the clear model of choice for Malawi** — not just
because it fits the natural-history shape decisively better (exp96,
~29 log-units) but because it's the *only* structure that can reproduce
Malawi's real-world vaccine effectiveness at all. This is a cleaner,
more decisive model-selection outcome than Bangladesh or India had,
where both structures remained individually defensible for different
reasons. Going forward, Malawi's `infnum` VE-constrained ridge
(`sus_r2` 0.26-0.46, `sus_r3` 0.00-0.31) is the basis for any downstream
population-impact/booster work, the same role exp67/92's Bangladesh
ridge and exp61/77/82/83's India ridges played for those sites.

**Next**: per AK's stated plan, hold further Malawi population-impact/
booster work until all 4 sites (UK, India, Bangladesh, Malawi) have a
consistent ODE-pipeline natural-history baseline — UK's ODE refit is
queued next (see `project_malawi_surveillance_2026_10` memory).

## Correction (2026-10-21, added after plotting — original text above left as written)

![A: achieved VE per seed vs Madhi target; B/C: sus_r2 vs sus_r3 per seed, exp96 unconstrained (open) vs exp97 VE-constrained (filled)](figures/ve_and_ridge_narrowing.png)

The "~36% / ~56% narrower" figures above are **min-max ranges over 6
seeds and are driven by single points**, so they overstate the effect.
Panel C shows most of exp96's unconstrained `infnum` seeds were *already*
clustered near `sus_r2≈0.3, sus_r3≈0`; the wide unconstrained range came
almost entirely from one outlier seed at (0.06, 0.70). The VE constraint
removes that low-`sus_r2`/high-`sus_r3` corner, but exp97 has its own
outlier at (0.46, 0.31). Accurate reading: **the VE constraint rules out
one corner of the ridge rather than broadly tightening it.** It is not
the strong `sus_r3` identifiability gain the text above claims. The
model-selection conclusion is unaffected (`age_binned` cannot reach the
VE target; `infnum` reaches it at ~0 natural-history cost).
