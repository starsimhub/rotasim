# Maternal immunity parameters in the ODE models

**In Rotasim (ABM) each parameter does its own job** (`maternal_immunity_model='titer'`, set in `calibration/calibrate_maled.py:346`; code in `rotasim/immunity.py:440-462`):

- `titer_gsd`: each infant draws an initial titer once at birth, log-normal around `log_titer_median` with geometric SD `titer_gsd` (lines 448-457).
- `titer_half_life_days`: each infant's titer decays exponentially with age (line 460).
- `hill_slope`: titer maps to protection through a Hill curve with IC50 = 1, so the slope sets how sharp the drop is (line 461).
- `maternal_efficacy`: caps protection (line 462).
- Protection is partial. `rel_sus = 1 - max(acquired, maternal)` scales the infection probability on each exposure (lines 477-482).

**In the ODE (exp54 onward) only one number survives.** `maternal_mean_duration_days` (`calibration/experiments/54_india_ode_approximation/ode_model.py:56-65`) integrates the *median* infant's protection curve and returns its area in days. That sets a 6-stage Erlang chain with rel_sus = 0 (lines 15-19, 88-91). The cohort model and the vaccine shim read only that duration too (`calibration/experiments_dk/dk02_india_cohort_fast_likelihood/fast.py:153-160, 346`). What drops out: the spread between infants (`titer_gsd` is passed in but never used), the shape of waning, and partial protection. For example, efficacy 0.5 for 100 days is the same as full protection for 50 days. You did flag this: the docstring calls it "a point simplification", and the exp54 README notes the Erlang(6) match on mean duration. The README doesn't mention dropping the infant-to-infant spread.

**Consequence for the fits.** The exp180 box (`calibration/experiments/180_india_cohort_mcmc/analyze.py:28`) can't produce a duration below about 25 days (efficacy 0.5, median 4, half-life 25 d). dk03's posterior wanted 30-62 days (on stale incidence targets; dk04 will give the duration on yours). So efficacy, median and half-life all piled up at their lower bounds together, and `titer_gsd` and `hill_slope` learned nothing (contraction 0.00 and 0.03).

**Implications**

- In an ODE fit, calibrate one maternal duration, not five parameters. dk04 onward does this: `log_maternal_mean_days`, uniform on log 7-400 days (`calibration/experiments_dk/dk04_india_cohort_corrected_targets/README.md`, "Changes from dk03", item 2).
- If waning shape or partial protection matters, it has to be added to the ODE explicitly. One case is whether maternal antibody softens disease rather than blocking infection (dk05).
- Titer values from the literature or from ABM fits can't be compared one-to-one with ODE fits. Only the implied mean duration in days can.
