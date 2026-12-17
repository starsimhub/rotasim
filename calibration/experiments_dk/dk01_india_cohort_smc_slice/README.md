# dk01 — India cohort posterior by tempered SMC with ensemble slice moves (head-to-head with exp180)

**Parent:** `root` (of this track; it builds on exp148 in Alicia's track)
**From Alicia's track:** `../experiments/148_india_cohort_infnum_litprior` (the likelihood),
`../experiments/180_india_cohort_mcmc` (bounds, and the MCMC it is compared with)
**Expectation:** (header added 2026-12-16 at the track's move to the plugin; it restates the "Expectations (stated
before running)" section below) independent replicates agree (R-hat across replicates < 1.1); the posterior stays
as wide as exp180's in `sus_r2`, `sus_r3`, `p_symp_order3plus`; log evidence agrees across replicates within ~0.5;
cost per replicate within 2x of exp180's 336k model runs.
**Refuted if:** (from the same section) any replicate lands in a different region: R-hat > 1.3 for a main parameter.

**Date:** 2026-12-16 (written before any production run). Dan Klein's track; `dk` prefix so it never collides with
Alicia Kraay's experiment numbers. Local branch `smc_slice_dk` from her `fd79fdf`.

> **Paused (2026-12-17 00:25 UTC), by Dan Klein's choice, to free spot quota for dk04–dk07.** All four fits had
> finished stage 5 (tempering exponent 0.35–0.37) and were partway through stage 6, with 270–380 batches of it cached in
> blob. To resume, resubmit the same run from this folder (it reloads the stage-5 checkpoints and replays the cached
> batches, each checked against a hash of its inputs):
> `uv run python launch.py submit --yes --run dk01-n1000 --container 20261216-rotasim-smc-slice --replicates 4
> --particles 1000 --max-sweeps 30 --vm-type Standard_F64als_v7 --spot-policy spot --max-retries 12 --job-timeout "24 hours"`.
> Its result is a sampler run on the stale incidence targets (see the Correction under Target).

## Question

Exp180 sampled the exp148 India (Vellore/TN) cohort likelihood with an affine-invariant ensemble MCMC (stretch
move): 4 ensembles x 28 walkers x 3000 steps per prior. Its chains did not converge: split R-hat 2-4 for every
parameter at 3000 steps (outputs/analysis_burn0.5.txt), and the four ensembles sit at the same log-likelihood (about
-278.5) in different places, the signature of a flat ridge that the walkers drift along slowly. Exp183 (take fixed)
still had max R-hat near 2.

**Does a sampler built for this geometry give a reproducible posterior on the same target?** Adaptive tempered SMC
starts from the whole (feasible) prior, so the ridge is populated from the start rather than diffused into from a few
optima; its mutation step is ensemble slice sampling (differential direction from two other particles, stepping out
and shrinkage), which moves every particle every time and makes jumps as long as the slice is wide.

Not the question: whether the intervals get narrower. If the likelihood really is flat along the
`sus_r2`/`sus_r3`/`p_symp_order3plus` directions, a correct sampler returns wide intervals too. Success is
**agreement between independent replicates**.

## Target (identical to exp180's flat prior)

> **Correction (2026-12-16):** not identical. The likelihood code and bounds are exp180's, but `target.py` read the
> incidence targets from a stale local file (person-time 1,095 / 1,305 / 1,056 person-months) where exp180 used
> 1,264 / 1,348 / 2,629. With exp180's targets this code reproduces her exp148 log-likelihoods to 0.002; with the
> stale file it is 3.4–3.8 lower. dk01's comparison with exp180 is therefore confounded by the data as well as the
> sampler. dk04 onward use her targets. The check that 'reproduced exp180' (−278.97 / −278.76 / −278.77) compared
> against a reference reading the same stale file, so it could not catch this.

`target.py`: exp148's `composite_logL` (Poisson symptomatic IR in 3 age bins, binomial repeat fraction, censored
first-infection times, Gaussian TN direct-VE anchor, the N(0.5, 0.25) course-take prior inside the worker), uniform
on exp180's bounds (13 parameters), non-finite or <= -1e5 values -> -inf. Deterministic ODEs (no simulation noise).
One addition: the India repeat target `9/65` is inserted at runtime because Alicia's committed
`process_incidence_maled.py` lacks it (her India logs show `repeat=9/65`). Checked: logL -278.97 / -278.76 / -278.77
at the three exp148 fits.

## Sampler (`smc_slice.py`)

- Stage 0: draw from the prior, keep feasible points (77% in the smoke run) until N are kept.
- Each stage: next phi by bisection so the incremental-weight ESS is N/2; systematic resampling; then ensemble slice
  sweeps in two random halves until mean |corr| with the stage start < 0.1, capped at **12 sweeps** (on the
  analytic tests the cap always binds; 10-12 sweeps kept accuracy, 5 did not: see below).
- mu adapts between stages toward expansions = contractions. Sampling is in the bounded box (no logit), so bounds
  are exact: exp180 piled `maternal_efficacy` and `titer_half_life_days` against lower bounds.
- Output: N equally weighted particles and a log-evidence estimate.

Checks (`test_smc_slice.py`, d = 13, N = 500): correlated Gaussian (means within 0.6 SE, SDs within 5%, logZ -44.2 vs
exact -43.9), the same with 48% of the prior infeasible (feasible fraction and logZ right), curved banana (KS 0.03 vs
exact draws), bimodal 30/70 (weight 0.33).

## Runs

4 independent replicates (seeds `[20261216, r]`), N = 1000, 12 sweeps/stage, one per Coiled `Standard_F32als_v7`
spot VM (32 processes), checkpoint after every stage + per-batch replay cache in blob storage (a fit killed mid-stage
resumes bit-for-bit: checked locally with an abrupt `os._exit(137)` mid-stage).

## Comparison with exp180

1. Replicate agreement: per-parameter quantiles (5/50/95%) across the 4 replicates; R-hat computed across replicates.
2. Marginals and pairwise structure vs exp180 (flat): same, wider, shifted?
3. Cost: model runs and wall time to the result.
4. Posterior predictive: IR by age, repeat fraction, first-infection curve, VE.
5. Log evidence (free from SMC; useful later for age_binned vs infnum).

## Expectations (stated before running)

1. The replicates agree: max R-hat across replicates < 1.1 for the natural-history parameters and course take. Wrong
   if any replicate lands in a different region (R-hat > 1.3 for a main parameter).
2. The posterior is as wide as or wider than exp180's pooled ensembles for `sus_r2`, `sus_r3`, `p_symp_order3plus`
   (90% width > 0.6 of the range); `p_symp_order1` and `log_base_beta` are the best determined.
3. The `sus_r3`-`p_symp_order3plus` direction is a visible ridge (|corr| > 0.4).
4. Total cost per replicate within 2x of exp180's flat-prior budget (336k model runs).
5. Log evidence agrees across replicates within ~0.5.

## Data handling

MAL-ED files are gitignored and never committed. The Coiled bundle carries `ir_by_age_symp_india.csv` (aggregate) and
`first_infection_india.csv` **stripped to `age_event_months`, `event_observed`** (no participant IDs, no sex), with
SHA-256 recorded (`bundle_provenance.json`). Agreed with Dan 2026-12-16.

## How to run

    uv sync                                                    # this folder's own env (pinned to the rotasim env)
    uv run python test_smc_slice.py                            # sampler checks, seconds
    uv run python fit.py --out outputs/local/smoke --particles 32 --max-sweeps 2 --max-stages 2 --processes 8
    uv run python launch.py plan   --run <name>
    uv run python launch.py submit --run <name> --container <c> --yes
    uv run python launch.py status --run <name> --container <c>
    uv run python launch.py collect --run <name> --container <c>
