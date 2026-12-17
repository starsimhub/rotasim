"""dk06 copy of dk04's constants. dk06 adds one parameter, `symp_mult_lt6` in [0, 2]: P(symptomatic) under 6 months
of age = min(1, p_symp_order x symp_mult_lt6); unchanged above. Everything else is dk04's.

dk04's description follows. dk04: the data, constants and parameters of the India cohort likelihood, in one place.

Everything `fast.py` reads from the exp148 worker (`run_one_seed_india_infnum.py`) is here, with two changes:
  1. the symptomatic incidence targets are Alicia's logged values (all her India runs, e.g. exp148's run logs), not
     the local `maled_data/ir_by_age_symp_india.csv` that dk01-dk03 read (see ../README.md);
  2. the five maternal titer parameters, which the model reads only through `maternal_mean_duration_days` (exp54),
     are replaced by one parameter, the log mean maternal duration in days.
The first-infection data are read at run time from calibration/maled_data/ (never committed; a Coiled bundle carries
a copy stripped to age and event flag).
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[2]                       # calibration/ (this file: calibration/experiments_dk/<exp>/model/)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import maternal_common as MC  # noqa: E402
from cohort_india_infnum_maternal import simulate_cohort as _maternal_sim  # noqa: E402
from ode_model import (DUR_ASYMP_DAYS, DUR_SYMP_DAYS, N_MAT_STAGES, WANING_MEAN_DAYS,  # noqa: E402
                       sigma_from_params)

SITE = "india"
BIRTH_RATE, DEATH_RATE = 16, 7                # per 1,000 per year (exp148)
IR_BINS = ["<6 m", "6-11 m", "12-23 m"]
EPS = 1e-9

# Symptomatic cases and person-months by age: Alicia's logged targets ("Targets: IR={...}" in her India run logs,
# 25 occurrences; they reproduce her exp148 log-likelihoods to 0.002). Pending her confirmation, 2026-12-17.
IR_DATA = {"<6 m": (5, 1264.0), "6-11 m": (23, 1348.0), "12-23 m": (16, 2629.0)}

# Share of children with a first detected infection who had a repeat: 9 of 65 (her India logs, `repeat=9/65`).
REPEAT_N, REPEAT_OBS = 65, 9

_fi = pd.read_csv(CALIB / "maled_data" / f"first_infection_{SITE}.csv",
                  usecols=["age_event_months", "event_observed"])
FIRSTINF = _fi[["age_event_months", "event_observed"]].dropna().values
CENS_AGES = _fi.loc[(_fi["event_observed"] == 0) & (_fi["age_event_months"] > 0),
                    "age_event_months"].astype(float).tolist()

DET_SYMP = 0.80 * 0.85                        # detection of a symptomatic infection (exp148)
SWITCH_AGE, QUARTER_WIDTH = 12.0, 3.0         # first-infection age bins: monthly to 12 m, then quarterly
DOSE_AGES_DAYS = [42.0, 70.0, 98.0]           # India Rotavac: 6/10/14 weeks (exp102)
SHIM = MC.ShimDyn(_maternal_sim, DOSE_AGES_DAYS, m=0.43)
PRIOR_MEAN, PRIOR_SD = 0.5, 0.25              # Gaussian prior on course take, inside the likelihood (exp148)
TN_LO_M, TN_HI_M = 6.0, 24.0                  # Tamil Nadu VE window (months)
VE_TARGET_TN, VE_SIGMA_TN = 0.355, 0.036      # Tamil Nadu VE anchor (exp102 'tn')
T_FLOOR = float(np.clip(VE_TARGET_TN - 1.96 * VE_SIGMA_TN, 0.10, 0.95))
MAX_AGE_MONTHS = 26.0
T_LT6_DAYS = 6 * 30.4375                      # dk06: age 6 months (182.625 d, the code's 30.4375-day month)


def bin_edges_for_age(a):
    if a < SWITCH_AGE:
        lo = np.floor(a); hi = lo + 1.0
    else:
        k = np.floor((a - SWITCH_AGE) / QUARTER_WIDTH)
        lo = SWITCH_AGE + k * QUARTER_WIDTH
        hi = lo + QUARTER_WIDTH
    return lo, hi


# ---- parameters ---------------------------------------------------------------------------------------------------
PARAM_NAMES = ["log_base_beta", "sus_after_1", "sus_r2", "sus_r3", "log_maternal_mean_days",
               "p_symp_order1", "p_symp_order2", "p_symp_order3plus",
               "symp_mult_lt6"]                # dk06: multiplier on P(symptomatic) under 6 months of age
BOUNDS = [(np.log(0.05), np.log(6.0)),        # exp180's widened base_beta bound
          (0.1, 1.0), (0.0, 1.0), (0.0, 1.0),
          (np.log(7.0), np.log(400.0)),       # maternal mean duration, days (the old 5-parameter box spanned about 25-400)
          (0.0, 1.0), (0.0, 1.0), (0.0, 1.0),
          (0.0, 2.0)]                         # dk06: symp_mult_lt6
NAMES = PARAM_NAMES + ["course_take"]
LO = np.array([b[0] for b in BOUNDS] + [T_FLOOR])
HI = np.array([b[1] for b in BOUNDS] + [0.99])


class Params:
    """The rates the model needs (the attributes of exp54's ODEParams), from the dk04 parameters."""

    def __init__(self, base_beta, sus_after_1, sus_r2, sus_r3, maternal_mean_days):
        self.base_beta = base_beta
        self.sigma = sigma_from_params(sus_after_1, sus_r2, sus_r3)
        self.gamma_s = 1.0 / DUR_SYMP_DAYS
        self.gamma_a = 1.0 / DUR_ASYMP_DAYS
        self.omega_R = 1.0 / WANING_MEAN_DAYS
        self.mat_mean_duration = float(maternal_mean_days)
        self.rate_M = N_MAT_STAGES / self.mat_mean_duration
        self.birth_rate = BIRTH_RATE / 1000.0 / 365.25
        self.death_rate = DEATH_RATE / 1000.0 / 365.25


def params_from_vec(x):
    """x: the parameters without course take (PARAM_NAMES order) -> (Params, p_symp_order, p_symp_order_lt6).
    dk06: p_symp_order_lt6 = min(1, p_symp_order x symp_mult_lt6), P(symptomatic) by order under 6 months of age."""
    d = dict(zip(PARAM_NAMES, x))
    p = Params(float(np.exp(d["log_base_beta"])), d["sus_after_1"], d["sus_r2"], d["sus_r3"],
               float(np.exp(d["log_maternal_mean_days"])))
    pso = [d["p_symp_order1"], d["p_symp_order2"], d["p_symp_order3plus"]]
    pso_lt6 = [min(1.0, ps * d["symp_mult_lt6"]) for ps in pso]          # dk06
    return p, pso, pso_lt6
