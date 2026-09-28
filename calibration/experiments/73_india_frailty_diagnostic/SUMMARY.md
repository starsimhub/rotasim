# Exp 73 — India: can risk heterogeneity ("frailty") reproduce the 12-month plateau?

**Result — NEGATIVE, and for a structural reason that rules out the whole
mechanism class, not just this parametrization.** A 2-class frailty mixture,
even pushed to a biologically implausible extreme (`RR`=500, i.e. the
low-risk class is ~300x less susceptible than the high-risk class), barely
improves the fit (logL -284.38 vs. -285.67 homogeneous) and does not
reproduce the real data's sharp break — if anything it makes `Q25` worse
(26mo vs. ~21mo homogeneous).

| | logL | achieved `Q25` |
|---|---|---|
| Homogeneous (exp71's frozen fit) | -285.67 | ~21mo |
| Frailty, bounded (`f_hi`≤0.6, `RR`≤30) | -284.45 | 27mo |
| Frailty, wide bounds (`f_hi`≤0.95, `RR`≤500) | -284.38 | 26mo |
| Real data | — | 15.1mo |

Both parameter searches pinned `f_hi` and `RR` near their upper bounds and
gained almost nothing going from `RR`=18 to `RR`=500 — a clear saturation
signature, not a search failure. Widening the bounds further would not
plausibly help.

![Frailty mixture (blue) vs. homogeneous (red dashed) vs. real Kaplan-Meier data (gray). Even at RR=500 the frailty curve only bends gently — nowhere near the real data's sharp kink at 12 months](figures/frailty_fit.png)

## Why frailty can't work here: it's the wrong shape of mechanism

Classic frailty models produce **smooth, continuously-decelerating**
aggregate hazards — the high-risk sub-population depletes gradually as its
members get detected and leave the risk pool, curving the pooled survival
function over a wide age range. That's visible in the figure: the blue
curve does bend away from the homogeneous red line, in the right
direction, starting around 8-10 months. **But the real data's feature is a
sharp KINK located at one specific age (12 months), not a gradual secular
curve.** No mixture of smooth individual hazards — 2-class, many-class, or
a continuous Gamma-frailty distribution — can produce a genuine
discontinuity in slope at a fixed age; mixtures of smooth functions stay
smooth. Pushing `RR` from 18 to 500 and gaining almost nothing confirms
this isn't a matter of needing more extreme heterogeneity — the mechanism
class itself cannot produce this shape, regardless of parameters.

## Where this leaves the diagnosis

Two candidate mechanisms are now ruled out for the same underlying reason:
exp72 (detection-model tuning) and exp73 (frailty) can each only produce
smooth changes to the survival curve, and the real feature that needs
explaining is a sharp, age-LOCALIZED kink at exactly 12 months. That
precision — the kink sitting exactly at 12 months, which is also exactly
where MAL-ED's stool-collection protocol switches from monthly to quarterly
— is itself the most informative clue and hasn't been directly chased yet:
exp72 tested whether *realistic uncertainty in the detection-rate level*
around that switch could compensate, but did not test whether the
**sharpness of the kink is a data/protocol artifact** independent of
detection-rate tuning (e.g. how "age at first detected infection" was
coded for children whose actual first stool-positive sample fell near a
visit-schedule transition, sparse sampling right at the switch creating an
apparent step, or a cohort-attrition/censoring convention that clusters at
12 months for reasons unrelated to infection risk).

## Next

**Recommendation: check the raw MAL-ED protocol/data directly around the
12-month mark before building another mechanism.** Two negative
mechanism tests in a row (exp72, exp73) that both fail for the same
"smooth vs. sharp" reason is a strong signal to look at the data-generating
process itself rather than keep guessing biological/heterogeneity
mechanisms — this is cheap (no new modeling) and could resolve or redirect
the whole line of inquiry. If the sharp kink turns out to be a genuine
data artifact, the underlying model may be more trustworthy than exp71's
number alone suggested. If it's confirmed real, the age-specific
(not smoothly-distributed) nature of whatever's happening at 12 months
argues for a mechanism tied to a specific developmental/exposure
transition at that age (e.g. weaning completion, a household-exposure
change) rather than population heterogeneity or two-strain structure per
se — worth keeping in mind alongside AK's separate strain-data check.
