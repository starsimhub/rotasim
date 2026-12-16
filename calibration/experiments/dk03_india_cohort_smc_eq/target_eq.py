"""dk03 target: exp180's flat-prior India cohort likelihood with the model computed the way it is meant to be.

Same parameters, bounds, prior, data, likelihood terms, course-take prior and -1e6 sentinel conditions as
../dk01_india_cohort_smc_slice/target.py (exp180), but the model comes from
../dk02_india_cohort_fast_likelihood/fast.py in 'eq' mode:
  - phase 1: the endemic equilibrium solved directly (1-D root in the force of infection, age bins solved in turn)
    instead of a 60-year integration that has not settled in part of the posterior (small sus_r2/sus_r3: up to
    0.37 logL; checked 2026-12-16 by integrating the original ODE 60/120/240 years, which converges to this
    equilibrium);
  - phase 2: the cohort solved in closed form (matrix exponentials; linear with constant rates, one switch at 12 m,
    doses as linear jumps) instead of BDF.
~186x faster per evaluation (6 ms vs 1.15 s on an M-series core). This is a different (corrected) target: do not
pool its values or samples with exp180's or dk01's.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DK02 = HERE.parent / "dk02_india_cohort_fast_likelihood"
if str(DK02) not in sys.path:
    sys.path.insert(0, str(DK02))
import fast as F  # noqa: E402
from ref import NAMES, LO, HI, D  # noqa: E402,F401  (exp180 bounds, India repeat patch applied in ref.py)


def to_x(u):
    return LO + np.asarray(u, float) * (HI - LO)


def to_u(x):
    return (np.asarray(x, float) - LO) / (HI - LO)


def loglik_x(x):
    return F.loglik_x(x, phase1="eq")


def loglik_u(u):
    return loglik_x(to_x(u))


def log_prior_u(U):
    U = np.atleast_2d(U)
    return np.where(np.all((U >= 0.0) & (U <= 1.0), axis=1), 0.0, -np.inf)


def sample_prior_u(n, rng):
    return rng.random((n, D))
