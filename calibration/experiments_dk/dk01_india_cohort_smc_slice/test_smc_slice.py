"""Checks of smc_slice.TemperedSMC on targets with known answers (seconds; no model runs).

    uv run python test_smc_slice.py          # prints a table and asserts
    uv run python -m pytest test_smc_slice.py

All targets live on the unit box with a flat prior, d = 13 like the exp180 problem.
"""
import numpy as np

from smc_slice import TemperedSMC

D = 13


def flat_log_prior(U):
    inside = np.all((U >= 0) & (U <= 1), axis=1)
    return np.where(inside, 0.0, -np.inf)


def sample_prior(n, rng):
    return rng.random((n, D))


def run(loglik, n=500, seed=0, **kw):
    smc = TemperedSMC(loglik, flat_log_prior, sample_prior, n, D, rng=np.random.default_rng(seed), log=lambda m: None, **kw)
    return smc.run()


# 1. correlated Gaussian: AR(1) correlation 0.95 between neighbours, sd 0.04, centred in the box
S = 0.04 * np.ones(D)
C = 0.95 ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))
SIG = np.outer(S, S) * C
SIG_INV = np.linalg.inv(SIG)
MU = 0.5 * np.ones(D)
LOGZ_GAUSS = 0.5 * np.linalg.slogdet(2 * np.pi * SIG)[1]   # integral of exp(-q/2) over R^d (box holds > 10 sd)


def ll_gauss(U):
    r = U - MU
    return -0.5 * np.einsum("ni,ij,nj->n", r, SIG_INV, r)


def ll_gauss_infeasible(U):
    """Same, but -inf on a big region away from the posterior (u2 > 0.75 or u3 < 0.3): ~44% of the prior."""
    out = ll_gauss(U)
    return np.where((U[:, 2] > 0.75) | (U[:, 3] < 0.3), -np.inf, out)


# 2. banana: u0 ~ N(0.5, 0.12); u1 | u0 ~ N(0.25 + 3 (u0 - 0.5)^2, 0.015); others N(0.5, 0.1) (all truncated to the box)
def ll_banana(U):
    a = -0.5 * ((U[:, 0] - 0.5) / 0.12) ** 2
    b = -0.5 * ((U[:, 1] - 0.25 - 3 * (U[:, 0] - 0.5) ** 2) / 0.015) ** 2
    c = -0.5 * np.sum(((U[:, 2:] - 0.5) / 0.1) ** 2, axis=1)
    return a + b + c


def exact_banana(n, rng):
    out = []
    while sum(len(o) for o in out) < n:
        u0 = rng.normal(0.5, 0.12, 4 * n)
        u1 = rng.normal(0.25 + 3 * (u0 - 0.5) ** 2, 0.015)
        rest = rng.normal(0.5, 0.1, (4 * n, D - 2))
        X = np.column_stack([u0, u1, rest])
        out.append(X[np.all((X >= 0) & (X <= 1), axis=1)])
    return np.concatenate(out)[:n]


# 3. bimodal in u0: 0.3 N(0.25, 0.03) + 0.7 N(0.75, 0.03); others N(0.5, 0.1)
def ll_bimodal(U):
    m = np.logaddexp(np.log(0.3) - 0.5 * ((U[:, 0] - 0.25) / 0.03) ** 2,
                     np.log(0.7) - 0.5 * ((U[:, 0] - 0.75) / 0.03) ** 2)
    return m - 0.5 * np.sum(((U[:, 1:] - 0.5) / 0.1) ** 2, axis=1)


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def test_gaussian():
    r = run(ll_gauss)
    u = r["u"]
    z_mean = np.abs(u.mean(0) - MU) / (S / np.sqrt(len(u) / 10))      # allow ~10x autocorrelation inflation
    sd_ratio = u.std(0) / S
    print(f"gaussian: stages {len(r['stages'])}, evals {r['n_eval']}, |mean err|/se max {z_mean.max():.2f}, "
          f"sd ratio {sd_ratio.min():.2f}-{sd_ratio.max():.2f}, logZ {r['logZ']:.2f} vs true {LOGZ_GAUSS:.2f}, "
          f"evals/update {np.mean([s['evals_per_update'] for s in r['stages']]):.1f}")
    assert r["converged"]
    assert z_mean.max() < 4
    assert 0.8 < sd_ratio.min() and sd_ratio.max() < 1.2
    assert abs(r["logZ"] - LOGZ_GAUSS) < 0.5


def test_gaussian_infeasible_region():
    r = run(ll_gauss_infeasible, seed=1)
    frac = r["init"]["feasible_frac"]
    print(f"infeasible: feasible fraction {frac:.3f} (expect ~0.525), logZ {r['logZ']:.2f} vs true {LOGZ_GAUSS:.2f}")
    assert 0.45 < frac < 0.60
    assert abs(r["logZ"] - LOGZ_GAUSS) < 0.5


def test_banana():
    r = run(ll_banana, seed=2)
    ex = exact_banana(20000, np.random.default_rng(99))
    k0, k1 = ks(r["u"][:, 0], ex[:, 0]), ks(r["u"][:, 1], ex[:, 1])
    print(f"banana: stages {len(r['stages'])}, evals {r['n_eval']}, KS u0 {k0:.3f}, KS u1 {k1:.3f}")
    assert k0 < 0.12 and k1 < 0.12            # 500 particles, correlated: loose bound


def test_bimodal():
    r = run(ll_bimodal, seed=3)
    w_left = float(np.mean(r["u"][:, 0] < 0.5))
    print(f"bimodal: stages {len(r['stages'])}, evals {r['n_eval']}, weight in left mode {w_left:.3f} (true 0.300)")
    assert 0.2 < w_left < 0.4


if __name__ == "__main__":
    test_gaussian()
    test_gaussian_infeasible_region()
    test_banana()
    test_bimodal()
    print("all passed")
