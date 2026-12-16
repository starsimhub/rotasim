"""Loads the reference (exp148 worker, exp180 semantics) exactly as ../dk01_india_cohort_smc_slice/target.py does.

The only runtime patch is the one target.py makes: REPEAT_FRAC['india'] = 9/65 (missing from the committed
process_incidence_maled.py). Nothing outside this folder is modified. Run with PYTHONDONTWRITEBYTECODE=1 so that
importing the reference modules does not write __pycache__ into other experiment folders.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[1]                  # calibration/ (this file is in calibration/experiments_dk/<exp>/)
EXPS = CALIB / "experiments"             # Alicia's track, where exp148 lives
E148 = EXPS / "148_india_cohort_infnum_litprior"
FITS = E148 / "outputs" / "fits_india_cohort_infnum_litprior.jsonl"

for p in (str(CALIB), str(E148)):
    if p not in sys.path:
        sys.path.insert(0, p)
import process_incidence_maled as _P  # noqa: E402

_P.REPEAT_FRAC.setdefault("india", dict(frac=9 / 65, n=65))
_spec = importlib.util.spec_from_file_location("exp148_india_worker", E148 / "run_one_seed_india_infnum.py")
B = importlib.util.module_from_spec(_spec)
with contextlib.redirect_stdout(io.StringIO()):     # the worker prints a target summary at import
    _spec.loader.exec_module(B)
B.BOUNDS[0] = (np.log(0.05), np.log(6.0))

NAMES = list(B.PARAM_NAMES) + ["course_take"]
BOUNDS = list(B.BOUNDS) + [(B.T_FLOOR, 0.99)]
LO = np.array([b[0] for b in BOUNDS], float)
HI = np.array([b[1] for b in BOUNDS], float)
D = len(NAMES)


def to_x(u):
    return LO + np.asarray(u, float) * (HI - LO)


def ref_loglik(x):
    """target.py's loglik_x: the reference value mapped to -inf on sentinel / failure."""
    x = np.asarray(x, float)
    if np.any(x < LO) or np.any(x > HI):
        return -np.inf
    try:
        r = B.composite_logL(x)
    except Exception:
        return -np.inf
    v = float(r[0])
    return v if np.isfinite(v) and v > -1e5 else -np.inf


def fit_points():
    fits = [json.loads(l) for l in open(FITS)]
    return [np.array([f["best_params"][n] if n in f["best_params"] else f["course_take"] for n in NAMES], float)
            for f in fits]
