# Exp 84 — India: booster/primary-series impact under exp83's VE-constrained ridge

**Result.** Forward-simulating the booster grid under exp83's VE-constrained
ridge (AK's own tight TN estimate, take=0.6) instead of exp74's raw
unconstrained ridge changes two things materially: (1) the uncertainty
bands shrink a lot (expected — exp83's `sus_r2`/`sus_r3` spans are the
tightest of any fit in this arc); (2) the age-bin ORDERING shifts — `6-11m`
now sits clearly below `12-23m`/`24-35m` (which track together near the
top), unlike exp81 where `6-11m` tracked closely with the older bins. This
is mechanistically consistent with exp83's fitted chain: weak 2nd-dose
protection (`sus_r2`≈0.69-0.96, i.e. little gained from the 2nd of 3
primary doses) but strong 3rd-dose protection (`sus_r3`≈0.02-0.24) — a
6-11m-old has typically only received 1-2 of the 3 primary doses, missing
most of the benefit, while a 12-23m-old has had the full series.

![Incremental booster impact under exp83's ridge](figures/booster_incremental_by_coverage_take060.png)
![Total VE with/without booster under exp83's ridge](figures/booster_total_ve_by_coverage_take060.png)

At realistic coverage (0.664), no age bin crosses 75% even at booster
take=0.95 — a more pessimistic picture for `6-11m` specifically than
exp81's take=0.6 numbers showed (which had `6-11m` among the
highest-impact bins). At high coverage (0.85), `12-23m`/`24-35m` cross 75%
easily (already close with no booster), but `6-11m` and `<6m` still fall
short even with the booster.

## Observations

1. **This is a genuinely different policy picture for the youngest
   bin specifically**, not just tighter uncertainty on the same numbers —
   a direct consequence of exp83 finding weak incremental protection from
   the 2nd primary dose. If exp83's ridge (AK's TN estimate) is the one to
   trust, the booster's case rests more on the `12-23m`+ bins and less on
   `6-11m` than exp81's unconstrained-ridge analysis suggested.
2. Primary-series take fixed at 0.6 only (not swept 0.5/0.6) since that's
   the value exp83's joint fit assumed — sweeping take here would apply a
   take value the ridge wasn't fit under, mixing two different modeling
   assumptions.
3. This result is contingent on exp83's ridge being the right one to use —
   still an open question pending EDGE's view on Nair vs. AK's TN design
   (see exp83's SUMMARY). exp85 (queued, running on zebra) refits Nair's
   target under the SAME take=0.6/6-23m settings as exp83, for a clean,
   single-variable comparison of what each VE estimate implies for this
   same impact analysis.

## Next

Once exp85 (Nair, take=0.6, 6-23m) finishes, repeat this same forward-sim
under its ridge for a clean three-way comparison: exp81 (unconstrained),
exp84 (AK's TN-constrained), and exp85-under-this-same-script (Nair-
constrained, matched settings).
