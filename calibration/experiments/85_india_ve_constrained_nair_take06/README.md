# Exp 85 — India: joint natural-history + VE refit, Nair's estimate under exp82/83's settings (take=0.6, 6-23m)

**Question.** exp77 refit to Nair's estimate (0.59±0.054) but used
`take=0.74`/6-11m — different settings than exp82/83's `take=0.6`/6-23m.
So the "exp83 lands in a different ridge region than exp77" comparison
conflates the VE-estimate choice with the take/age-band choice. This
experiment isolates the VE-estimate variable alone: refit Nair's number
(converted to the 6-23m band AK and Nair both report — Nair's 6-23m
estimate is 54%, per AK, same number used as exp82's other hedge anchor)
under the EXACT SAME take=0.6/6-23m settings as exp82/83, for a clean,
single-variable comparison.

**Design.** Identical to exp82/83 except the VE target:
- `take`: 0.6 fixed (same as exp82/83).
- Target age band: 6-23m (same `symp_rate_6_23m`, same as exp82/83).
- **VE_TARGET = 0.54, VE_SIGMA = 0.054** (Nair's 6-23m point estimate,
  reusing exp61/77's original sigma since AK hasn't given a wider CI for
  Nair's 6-23m number specifically — flag this assumption).

**Plan.** Same method as exp61→77→82→83: one Gaussian VE term, same 6
seeds, `differential_evolution` per seed, subprocess-per-seed.
**Runs on zebra, not locally** (per AK's explicit direction after exp83
tied up her workflow for a day) — `ssh zebra`, rsync the needed experiment
dirs (57, 61, 74, this one), launch via `tmux` so it survives disconnects.

**Success criteria.** Clean three-way `sus_r2`/`sus_r3` comparison, same
take/age-band, only VE target differing: exp83 (AK's TN, 0.355±0.036) vs.
exp85 (Nair, 0.54±0.054) vs. exp74 (unconstrained). Does Nair's number,
under THESE settings, land in the same `sus_r2`/`sus_r3` region exp77
found (0.46-0.81 / 0.03-0.42) despite the take/age-band change, or does it
move too — telling us whether exp83 vs exp77's prior difference was really
about the VE estimate, or partly an artifact of take/age-band.
