"""dk07 target: dk04's India cohort likelihood (Alicia's incidence targets, one maternal-duration parameter), with
P(symptomatic) by age band (<6 m, 6-11 m, 12 m+) instead of by infection order: Alicia's age_binned structure.

Model: model/fast.py in 'eq' mode (direct endemic equilibrium, closed-form cohort). Data, constants, parameters and
bounds: model/constants.py. Prior: flat on the bounds (the course-take Gaussian is inside the likelihood, as exp180).
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE / "model") not in sys.path:
    sys.path.insert(0, str(HERE / "model"))
import fast as F  # noqa: E402
from constants import NAMES, LO, HI  # noqa: E402

D = len(NAMES)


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
