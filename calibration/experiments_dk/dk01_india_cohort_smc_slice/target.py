"""CORRECTION (2026-12-16): not exp180's target after all. The incidence targets come from a stale local file
(person-time 1,095 / 1,305 / 1,056; exp180 used 1,264 / 1,348 / 2,629); see dk01 README. Original docstring:

The exp180 target, unchanged: exp148's India (Vellore/TN) cohort composite log-likelihood with exp180's flat
prior (uniform on exp180's bounds, including exp180's widened log_base_beta bound and the course-take floor).

What is the same as exp180 (../../experiments/180_india_cohort_mcmc/mcmc.py, `logp(x, 'flat')`):
  - B.composite_logL from ../../experiments/148_india_cohort_infnum_litprior/run_one_seed_india_infnum.py, which includes the
    N(0.5, 0.25) prior on course take that is part of that worker;
  - B.BOUNDS[0] widened to (log 0.05, log 6.0); course_take bounded by (B.T_FLOOR, 0.99);
  - a value that is not finite, is <= -1e5 (the worker's -1e6 sentinel: solver failure, zero predicted incidence,
    unreachable course take) or raises, is -inf.

One addition: Alicia's committed process_incidence_maled.REPEAT_FRAC has no India entry, so the worker fails at
import from her commit. Her India runs logged `repeat=9/65` (e.g. ../../experiments/69_india_pareto_frontier_map/run_log.txt),
matching calibration/maled_data/repeat_fraction.csv, so it is inserted here at runtime; her file is not changed.

The model is a deterministic pair of ODEs (scipy solve_ivp, BDF); there is no simulation noise.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[1]                  # calibration/ (this file is in calibration/experiments_dk/<exp>/)
EXPS = CALIB / "experiments"             # Alicia's track, where exp148 lives
E148 = EXPS / "148_india_cohort_infnum_litprior"
REPEAT_INDIA = dict(frac=9 / 65, n=65)

for p in (str(CALIB), str(E148)):
    if p not in sys.path:
        sys.path.insert(0, p)
import process_incidence_maled as _P  # noqa: E402

_P.REPEAT_FRAC.setdefault("india", REPEAT_INDIA)
_spec = importlib.util.spec_from_file_location("exp148_india_worker", E148 / "run_one_seed_india_infnum.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)
B.BOUNDS[0] = (np.log(0.05), np.log(6.0))          # as exp148/run_one_fit.py and exp180

NAMES = list(B.PARAM_NAMES) + ["course_take"]
BOUNDS = list(B.BOUNDS) + [(B.T_FLOOR, 0.99)]
LO = np.array([b[0] for b in BOUNDS], float)
HI = np.array([b[1] for b in BOUNDS], float)
D = len(NAMES)


def to_x(u):
    return LO + np.asarray(u, float) * (HI - LO)


def to_u(x):
    return (np.asarray(x, float) - LO) / (HI - LO)


def loglik_x(x):
    """exp180's flat-prior log posterior (up to a constant) at one point in model units."""
    x = np.asarray(x, float)
    if np.any(x < LO) or np.any(x > HI):
        return -np.inf
    try:
        r = B.composite_logL(x)
    except Exception:
        return -np.inf
    v = float(r[0])
    return v if np.isfinite(v) and v > -1e5 else -np.inf


def loglik_u(u):
    return loglik_x(to_x(u))


def log_prior_u(U):
    """Flat on the unit box (exp180's flat prior); the course-take Gaussian is inside the likelihood, as in exp180."""
    U = np.atleast_2d(U)
    return np.where(np.all((U >= 0.0) & (U <= 1.0), axis=1), 0.0, -np.inf)


def sample_prior_u(n, rng):
    return rng.random((n, D))
