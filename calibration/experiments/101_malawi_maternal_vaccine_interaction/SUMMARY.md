# Exp 101 — Malawi: dose advances the counter in maternally-immune infants (reduced take)

**Date:** 2026-10-23 (fits launched 2026-10-22 on zebra).

**Question.** [Exp100](../100_malawi_infnum_age_symptom/SUMMARY.md) traced the VE
misses of exp97 age_binned and exp99/exp100 infnum to the cohort vaccine dose never
acting on maternally-immune infants (fits with ~90–117 d maternal immunity had 91–98%
of infants still maternally immune at the 6-wk dose). Per AK, a dose now advances the
order counter in maternally-immune infants too (parallel "vaccinated-while-maternal"
tracks), with take `p_M = m · p_U`; the pinned take 0.6 is reinterpreted as
seroconversion after the full **2-dose course**, with `p_U` solved so the average course
take is 0.6 over each fit's own maternal status at 42 d and 70 d. `m` fixed at 0.43
(ROTAHOST top-vs-bottom IgG-quartile response ratio), maternal duration free. Does the VE
target (Madhi 49.4% ± 12.5%) become reachable, and which symptom model wins? See
[README](README.md).

**Result.** Yes for infnum+age: all six VE-constrained fits land inside the target band
(VE 0.38–0.59, vs 0.06–0.18 under the old mechanism) while keeping the shape fit
(joint logL −4148.9 to −4152.1). Monotone infnum and age_binned remain just below the
band (VE 0.32 and 0.33). infnum+age is the best of the three by joint logL (~9 over
monotone infnum, ~12.5 over age_binned). Not yet compared against the *unconstrained*
infnum under the new mechanism.

![Refit joint logL, VE vs old mechanism, and VE insensitivity to m](figures/refit_vs_old_mechanism.png)

## Observations

1. **All 36 fits completed** (3 models × shape/ve × 6 seeds, all rc=0; zebra, 50 workers
   per model run concurrently).
2. **Joint logL (ve mode)** — infnum+age −4148.88 to −4152.07; monotone infnum −4158.30
   (four seeds, same optimum), −4162.24, −4169.01 (two seeds); age_binned −4161.38 to
   −4163.26. Shape-only logL is unchanged from before (−4148.2 / −4157.3 / −4160.5 best),
   as expected since the shape likelihood does not involve the vaccine.
3. **VE** — infnum+age: 0.588, 0.584, 0.588, 0.589 (four seeds) and 0.382, 0.379 (two
   seeds). Monotone infnum: 0.317 (four seeds) and 0.600 (two seeds). age_binned:
   0.326–0.338. Old-mechanism VEs for the same models were 0.06–0.18, 0.05–0.10 and
   0.11–0.14.
4. **Two infnum+age optima with the same fit.** Seeds with order-2+ symptom multipliers ≈ 0
   (symptoms only from first infections) give VE ≈ 0.59; seeds with order-2 multiplier
   ≈ 0.9 give VE ≈ 0.38. The ≈0.59 cluster sits near the course take (0.6) for a structural
   reason: after a taking dose, later infections are almost never symptomatic, so VE ≈ take
   (same artifact as the exp99 "0.600" seeds, here and in the two monotone-infnum seeds at
   0.600). The ≈0.38 cluster has no such artifact and has the *best* joint logL
   (−4148.88 / −4149.17). So "in the band" should not be read as "VE predicted"; both
   clusters fit equally well and straddle the band's lower edge and centre.
5. **Fitted maternal duration** stays 87–118 d (infnum+age 90–100, age_binned 87–95,
   monotone 109–118). It is not pushed shorter by the new mechanism, so the earlier
   finding stands that these fits want ~3–4 months of maternal immunity while the
   ROTAHOST IgG decay is slower (threshold ~6.2 mo; nadir ~8.4 mo).
6. **`m` is not identified by VE.** In the no-refit diagnostic, with course take pinned at
   0.6, VE moves by only ~0.01 across `m` = 0.25–1.0 (panel 3). `m` therefore needs an
   external anchor (ROTAHOST) rather than the VE target, and is fixed here. `m` is also
   constrained from below by feasibility: at `m` ≤ 0.25 some fits cannot reach course
   take 0.6 at any `p_U ≤ 1`.
7. **Fitted `p_U`** 0.67–0.77 across fits (per-dose take in unprotected infants), vs the
   old per-dose 0.6 that implied a ~0.84 course take.
8. **Selection is not closed.** The exp96 unconstrained (non-monotone) infnum has shape logL
   −4131.74, ~17 above infnum+age's −4148.2; under the new mechanism its no-refit VE is
   0.27–0.36 (below the band), and it was **not refit** here. Whether it still wins, and
   whether it can reach the VE target under the new mechanism, is open. It also keeps the
   exp98 artifact (a dose raising first-infection symptom probability).

## Acceptance

The mechanism correction works: infnum+age under the new mechanism meets the VE constraint
with a monotone, biologically sensible order effect, resolving the exp99/exp100 problem.
Caveats before using the ridge downstream (exp98-style impact, age shift): (a) `m = 0.43`
is a proxy anchor (top-vs-bottom IgG quartile, seropositivity not protection), and the
overall ROTAHOST seropositivity (43%) is below the 0.6 course pin; (b) the ≈0.59 VE cluster
is partly the first-infection-only artifact; (c) exp97's earlier claims about age_binned and
the "free" infnum fit rest on the old mechanism and are superseded as noted here (committed
exp97/99/100 SUMMARYs left unedited).

## Next

- **[Done, refit after this summary was written; no separate SUMMARY.]** The unconstrained
  infnum (non-monotone, exp96/97 model) was refit under the new mechanism with the same seeds
  (`outputs/seed_runs_infnum_{shape,ve}_m043.jsonl`). Shape logL −4131.7 (five seeds; −4147.3 for
  one); VE-constrained joint logL −4133.2 to −4133.7 (five seeds; −4148.6 for one), i.e. ~15 above
  infnum+age's −4148.9. But VE is 0.24–0.29 (below the 0.37–0.62 band), fitted `p_U` 0.39–0.50,
  maternal duration 30–56 d, and the order-2 symptom multiplier is 0.58–1.0 against order 1 of
  0.03–0.08 (the exp98 non-monotone artifact persists). So unconstrained infnum still wins on joint
  fit but misses the VE band under the new mechanism; the monotone constraint remains a trade of
  ~15 log-units for the VE target and a biologically sensible order effect (exp99: ~25 for monotone
  infnum alone; ~16–17 with the age term).
- Sensitivity: `m` = 0.25 and 1.0 on infnum+age (expected small effect on VE, per obs. 6),
  and the 0.43 course-take alternative to the 0.6 pin, to see whether the conclusions move.
- Maternal duration is fit free (~90–100 d) but ROTAHOST suggests longer; try anchoring it
  to the IgG decay and see whether the shape fit and VE survive (needs a mapping from
  model titer/duration to IgG).
- Propagate the mechanism to the other sites (Bangladesh/India; population-level ODE vax
  models) together with the per-dose → per-course take reinterpretation, which also changes
  those sites' implied course take (~0.94 for India's three 0.6-take doses; ~0.94–0.98 for
  Bangladesh's three doses at 0.6, the later pin, or 0.74, the exp92 value).
- Rerun exp98's population-impact and age-shift analyses on the infnum+age ridge once the
  above is settled.

## Artifacts

- `outputs/seed_runs_<model>_<shape|ve>_m043.jsonl` — per-seed best parameters, logL, VE,
  `p_U`, maternal duration, `p_symp_age`, `order_mult`, wall time; `model` ∈ {infage, mono,
  agebinned}. `run_exp101_<model>.log` are the orchestrator logs.
- `outputs/interaction_diagnostic.{jsonl,txt}` — the no-refit diagnostic (self-tests + VE
  grid over `m` for exp97/99/100 parameter sets), from `diagnose_interaction.py`.
- `cohort_model_infnum_age_maternal.py` — model with the maternal tracks and the course-take
  solver; reduces to exp100's model when `take_M` is None (VE agrees to 3e-8) and conserves mass.
- `figures/refit_vs_old_mechanism.png` — `plot_results.py`; left, joint logL; middle, VE vs
  target band (old mechanism in gray); right, VE vs `m` from the no-refit diagnostic.
