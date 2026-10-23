# Exp 102 — India and Bangladesh: maternal-track vaccine mechanism + per-course take pin

**Question.** [Exp101](../101_malawi_maternal_vaccine_interaction/SUMMARY.md) changed the
cohort vaccine mechanism for Malawi in two ways: (1) a dose now advances the
infection-order counter in maternally-immune infants too (parallel maternal tracks, take
`p_M = m·p_U`, `m = 0.43` fixed because VE does not identify it), and (2) the pinned take is
interpreted as seroconversion after the **full course**, not per dose. Per AK (2026-10-23),
apply the same update to India and Bangladesh. These sites' fits (exp83/85, exp94) used a
per-dose take of 0.6, i.e., an implied course take of 1 − 0.4^n (0.94 for India's three doses,
0.84 for two), and left maternal stages untouched. How much do their VE ridges and
natural-immunity conclusions move under the corrected mechanism?

**Design.**
- *Mechanism (shared with exp101).* Parallel maternal tracks (one per dose; same Erlang
  waning), dose-take probability `p_U` (unprotected) and `p_M = m·p_U` (maternally immune),
  `p_U` solved so the average course seroconversion
  `T = 1 − E[∏_k (1 − p_k)] = 0.6` over each fit's own maternal status at each dose age.
  **Independence across doses is the default** (AK, 2026-10-23): trials identify the
  course-level effect, not per-dose immunogenicity; independence matches the earlier
  per-dose-take + per-dose-coverage structure (one-dose coverage = √(two-dose coverage)).
  A taking second/third dose advances the counter again (existing mechanism). The dependence
  question (latent responders, `ρ`) is parked and recorded as an assumption.
- *Bangladesh schedule corrected.* exp67/92/94 assumed a Rotavac-like three-dose schedule
  (42/70/98 d). PROVIDE used two-dose Rotarix at 10 and 17 weeks, so the schedule here is
  **70 and 119 days** (the data that pin VE). Everything else as exp94: take 0.6 (course),
  both models (age_binned, infnum), two severity-matched PROVIDE All-RVD windows
  (Year 1 target 0.507 ± 0.0788; Year 2 target 0.244 ± 0.1574), visit-binned natural-history
  likelihood.
- *India.* Schedule unchanged, Rotavac 42/70/98 d, course take 0.6, 6–23 m window. Two VE
  anchors as in the existing arc: exp83 (AK's TN estimate 0.355 ± 0.036) and exp85 (Nair
  0.54 ± 0.054). age_binned model, as in those experiments.
- *Models are patched, not rewritten.* The Malawi mechanism is applied programmatically to
  the exp61 (India) and exp94 (Bangladesh) cohort model files, so natural-history behavior is
  untouched; `make_maternal_models.py` writes the patched modules.

**Plan.**
1. `maternal_common.py` (maternal-fraction, n-dose course-take and `p_U` solver) and
   `make_maternal_models.py` (patcher). Verify each patched model reproduces its source model
   exactly when `take_M` is None, conserves mass with maternal tracks active, and that the
   n-dose course-take solver agrees with exp101's two-dose version.
2. **No-refit diagnostic (local, light):** for the existing parameter sets (Bangladesh
   exp94 both models; India exp83 and exp85), compute achieved VE (a) under the legacy mechanism,
   (b) with the per-course pin and corrected Bangladesh schedule but maternal stages untouched
   (`m = 0`), and (c) with maternal tracks at `m = 0.43`. Separates the effect of the course
   reinterpretation/schedule from the maternal tracks.
3. **Refits on zebra** (after the exp101 infnum refit finishes, to avoid core contention):
   same seeds as the source experiments, `m = 0.43` fixed, maternal duration free as before.
   Bangladesh: two models × 6 seeds. India: exp83 and exp85 anchors × 6 seeds.

**What we will look at.** (i) How far the VE ridge shifts (`sus_r2`, `sus_r3`) relative to
exp94 / exp83 / exp85; Bangladesh's conclusion of non-identifiability between structures and
the population-impact and booster findings (exp88–95) were conditional on the old mechanism.
(ii) Whether India's Nair-vs-TN separation (exp85/87) survives. (iii) Bangladesh `ve_y2`,
which systematically overshot its target under the old mechanism. Success is not a particular
outcome: this is a mechanism-consistency update, and a "nothing moves much" result at these
sites (short maternal durations, 26–34 d) is a real, useful finding, unlike the dramatic
Malawi change.
