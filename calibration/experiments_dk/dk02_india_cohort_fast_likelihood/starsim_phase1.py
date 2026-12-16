"""Phase 1 (ode_model_age.py) declared in Starsim v4 (4.0.3), with its equilibrium from Disease.equilibrium().

Run in the separate env: uv run --project starsim_env python starsim_phase1.py [N]
The model, as in ../../experiments/55_india_age_structured_ode/ode_model_age.py:
  M (6-stage Erlang, mean = maternal mean duration) -> S0;  S_j -> IS_j at 7*beta*sigma_j*(sum IS + 0.1 sum IA) / N;
  IS_j -> IA_j (mean 5 d) -> R_j (mean 8 d) -> S_{j+1} (mean 91 d; R_2, R_3 -> S_3);
  age groups 0-6 m, 6-12 m, 12-24 m, 24-36 m, 36 m+ with exit rate 1/width; births b*N into M of the youngest group;
  deaths d in every compartment.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import starsim as ss

B_RATE, D_RATE = 16 / 1000, 7 / 1000
EDGES = [0, 0.5, 1, 2, 3]                                   # years


def build():
    names = [f'M{i}' for i in range(6)] + [f'{s}{j}' for s in ('S', 'IS', 'IA', 'Rec') for j in range(4)]
    X = dict(zip(names, ss.states(' '.join(names))))
    P = dict(beta=ss.par(0.1, name='beta'), rM=ss.par(ss.perday(0.2), name='rM'),
             **{f'sig{j}': ss.par(1.0, name=f'sig{j}') for j in range(1, 4)})
    sig = [1.0, P['sig1'], P['sig2'], P['sig3']]
    inf = sum(X[f'IS{j}'] for j in range(4)) + 0.1 * sum(X[f'IA{j}'] for j in range(4))
    T = {f'mat{i}': X[f'M{i}'] >> (X[f'M{i + 1}'] if i < 5 else X['S0']) @ P['rM'] for i in range(6)}   # 6-stage Erlang
    for j in range(4):
        T[f'inf{j}'] = X[f'S{j}'] >> X[f'IS{j}'] @ ss.perday(7.0) * P['beta'] * sig[j] * inf
        T[f'symp{j}'] = X[f'IS{j}'] >> X[f'IA{j}'] @ ss.days(5.0)
        T[f'rec{j}'] = X[f'IA{j}'] >> X[f'Rec{j}'] @ ss.days(8.0)
        T[f'wane{j}'] = X[f'Rec{j}'] >> X[f'S{min(j + 1, 3)}'] @ ss.days(91.0)
    T['births'] = ss.birth(X['M0'], rate=ss.peryear(B_RATE))
    T['deaths'] = ss.death(rate=ss.peryear(D_RATE))
    d = ss.Disease(**T, init='equilibrium', init_prev=0.04, name='rota')
    d.stratify(age={0: 0.125, 0.5: 0.125, 1: 0.25, 2: 0.25, 3: 0.25})
    sim = ss.Sim(d, total_pop=40_000, dur=ss.years(1), dt=ss.days(1), unit='day', solver='ode', verbose=0)
    return sim.init()




# ---------------------------------------------------------------------------------------------------------------------
# Comparison with the custom root solve (fast.py) and the reference 60-year integration (parity npz)
# ---------------------------------------------------------------------------------------------------------------------
def stable_age_fractions():
    """Disease-free stable age distribution of the growing population (independent of the disease parameters)."""
    from ode_model_age import AGE_EXIT_RATE
    b = B_RATE / 365.25; y = []; inflow = b
    for e in AGE_EXIT_RATE:
        y.append(inflow / (e + b)); inflow = e * y[-1]
    return np.array(y)


def make_sim(fracs):
    names = [f'M{i}' for i in range(6)] + [f'{s}{j}' for s in ('S', 'IS', 'IA', 'Rec') for j in range(4)]
    X = dict(zip(names, ss.states(' '.join(names))))
    P = dict(beta=ss.par(0.1, name='beta'), rM=ss.par(ss.perday(0.2), name='rM'),
             **{f'sig{j}': ss.par(1.0, name=f'sig{j}') for j in range(1, 4)})
    sig = [1.0, P['sig1'], P['sig2'], P['sig3']]
    inf = sum(X[f'IS{j}'] for j in range(4)) + 0.1 * sum(X[f'IA{j}'] for j in range(4))
    T = {f'mat{i}': X[f'M{i}'] >> (X[f'M{i + 1}'] if i < 5 else X['S0']) @ P['rM'] for i in range(6)}
    for j in range(4):
        T[f'inf{j}'] = X[f'S{j}'] >> X[f'IS{j}'] @ ss.perday(7.0) * P['beta'] * sig[j] * inf
        T[f'symp{j}'] = X[f'IS{j}'] >> X[f'IA{j}'] @ ss.days(5.0)
        T[f'rec{j}'] = X[f'IA{j}'] >> X[f'Rec{j}'] @ ss.days(8.0)
        T[f'wane{j}'] = X[f'Rec{j}'] >> X[f'S{min(j + 1, 3)}'] @ ss.days(91.0)
    # Starsim's year is 365 days; the reference's is 365.25, so rates are given per day here, as the reference computes them
    T['births'] = ss.birth(X['M0'], rate=ss.perday(B_RATE / 365.25))
    T['deaths'] = ss.death(rate=ss.perday(D_RATE / 365.25))
    d = ss.Disease(**T, init='equilibrium', init_prev=0.04, name='rota')
    labels = ['0', '0.5', '1', '2', '3+']
    ageing = {f'age{a}': ss.transfer(dict(age=(labels[a], labels[a + 1])), rate=ss.perday(1.0 / w))
              for a, w in enumerate([182.625, 182.625, 365.25, 365.25])}
    d.stratify(age=dict(zip(EDGES, fracs)), **ageing)
    return ss.Sim(d, total_pop=1.0, dur=ss.days(1), dt=ss.days(1), unit='day', solver='ode', aging=False, verbose=0).init()


def to_ref_layout(y):
    """Starsim y (22 compartments x 5 groups, our state order) -> reference (5 x 22) [M(6), S(4), IS(4), IA(4), R(4)]."""
    return np.asarray(y).T.copy()


def compare(npz, n, warm=False):
    import warnings
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fast as F
    from ref import B
    from ode_model import N_CONTACTS, IDX_S
    from ode_model_age import rhs_age
    d = np.load(npz, allow_pickle=True)
    X = d['x'][:n]
    sim = make_sim(stable_age_fractions())
    dis = sim.diseases.rota
    # (1) the right-hand side, at a random state, against ode_model_age.rhs_age
    p, _ = B.params_from_vec(X[0][:-1])
    sim.restart(pars=dict(beta=p.base_beta, sig1=p.sigma[1], sig2=p.sigma[2], sig3=p.sigma[3], rM=p.rate_M))
    rng = np.random.default_rng(0); Yr = rng.random((5, 22)); Yr /= Yr.sum()
    dref = rhs_age(0, Yr.ravel(), p).reshape(5, 22)
    dss = to_ref_layout(dis.deriv(Yr.T.copy()))
    print('deriv vs rhs_age: max |diff| %.2e (max |rhs| %.2e)' % (np.abs(dss - dref).max(), np.abs(dref).max()))
    rows = []
    for i, x in enumerate(X):
        p, pso = B.params_from_vec(x[:-1])
        pars = dict(beta=p.base_beta, sig1=p.sigma[1], sig2=p.sigma[2], sig3=p.sigma[3], rM=p.rate_M)
        t = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                sim.restart(pars=pars, warm_start=warm)
                Y = to_ref_layout(dis.y); ok = True
            except Exception as e:
                Y = None; ok = False; err = type(e).__name__
        dt = time.perf_counter() - t
        foi_ss = N_CONTACTS * p.base_beta * (Y[:, F.IDX_IS].sum() + 0.1 * Y[:, F.IDX_IA].sum()) / Y.sum() if ok else np.nan
        try:
            foi_f, Yf = F.solve_equilibrium(p)
            dY = np.abs(Y / Y.sum(1, keepdims=True) - Yf / Yf.sum(1, keepdims=True)).max() if ok else np.nan
        except F.NoEndemic:
            foi_f, dY = 0.0, np.nan
        rows.append((i, foi_ss, foi_f, d['ref_foi'][i], dY, dt))
    R = np.array(rows)
    np.save(npz.replace('.npz', f'_starsim{"_warm" if warm else ""}.npy'), R)
    rel = np.abs(R[:, 1] / R[:, 2] - 1)
    endemic = R[:, 2] > 0
    print(f'n={n}  warm_start={warm}')
    print('  Starsim vs custom root: rel foi diff (endemic) max %.2e median %.2e ; max |share diff| %.2e'
          % (np.nanmax(rel[endemic]), np.nanmedian(rel[endemic]), np.nanmax(R[endemic, 4])))
    print('  no endemic eq (custom): %d ; Starsim foi there: max %.2e' % ((~endemic).sum(), np.nanmax(R[~endemic, 1]) if (~endemic).any() else 0))
    print('  Starsim failures (nan): %d' % np.isnan(R[:, 1]).sum())
    print('  Starsim vs reference 60-y: rel foi diff median %.2e, max %.2e'
          % (np.nanmedian(np.abs(R[:, 1] / R[:, 3] - 1)), np.nanmax(np.abs(R[:, 1] / R[:, 3] - 1))))
    print('  time per equilibrium (restart incl.): median %.1f ms, max %.0f ms' % (1e3 * np.median(R[:, 5]), 1e3 * R[:, 5].max()))
    bad = np.where(endemic & (rel > 1e-6))[0]
    for i in bad[:10]:
        print('    disagree: i=%d foi starsim %.4e custom %.4e ref %.4e' % (i, R[i, 1], R[i, 2], R[i, 3]))


if __name__ == '__main__':
    npz = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    compare(npz, n, warm=False)
    compare(npz, n, warm=True)
