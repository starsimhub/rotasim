"""For parity draws: (a) the slowest decay mode of the proportion dynamics at the endemic equilibrium (how far a
60-year run from the reference's initial state can be from equilibrium), (b) fast phase 2 + vectorised 60-y phase-1
integration vs the reference (should match if the disagreement is only phase-1 convergence)."""
import sys, numpy as np
import fast as F
from ref import B
from ode_model import N_CONTACTS
d = np.load(sys.argv[1], allow_pickle=True)
m = lambda v: np.where(np.isfinite(v) & (v > -1e5), v, -np.inf)
r, f = m(d['ref'][:, 0]), m(d['fast'][:, 0])
X = d['x']


def slowest_mode(x):
    p, _ = B.params_from_vec(x[:-1])
    lam, Y = F.solve_equilibrium(p)
    y = Y.ravel()
    # Jacobian of the full count system at the equilibrium (scale-free); subtract growth r so proportions are relative
    K0, K1 = F._K_parts(p)
    nA = F.N_AGE_BINS; Afix = np.zeros((nA * 22, nA * 22)); A1 = np.zeros_like(Afix)
    for a in range(nA):
        s = slice(a * 22, (a + 1) * 22)
        Afix[s, s] = K0 - (F.AGE_EXIT_RATE[a] + p.death_rate) * np.eye(22); A1[s, s] = K1
        if a + 1 < nA: Afix[(a + 1) * 22:(a + 2) * 22, s] += F.AGE_EXIT_RATE[a] * np.eye(22)
    Afix[F._iM[0], :] += p.birth_rate
    w = np.tile(F._W, nA); c = N_CONTACTS * p.base_beta; N = y.sum()
    J = Afix + lam * A1 + np.outer(A1 @ y, c * (w / N - (w @ y) / N ** 2))
    ev = np.linalg.eigvals(J) - (p.birth_rate - p.death_rate)
    ev = ev[np.argsort(-ev.real)]
    ev = ev[np.abs(ev) > 1e-9]                   # drop the growth (scaling) mode
    return ev[0]


sel = np.where(np.isfinite(r) | np.isfinite(f))[0]
rows = []
for i in sel:
    e = slowest_mode(X[i])
    rows.append((i, e.real * 365.25 * 60, abs(e.imag) and 2 * np.pi / abs(e.imag) / 365.25))
rows = np.array(rows)
dl = np.where(np.isfinite(r[sel]) & np.isfinite(f[sel]), np.abs(f[sel] - r[sel]), np.inf)
print('Re(slowest mode) x 60 y  [log of residual-damping factor after 60 years]:')
for lo, hi in ((-1e9, -30), (-30, -15), (-15, -8), (-8, -3), (-3, 0), (0, 1e9)):
    s = (rows[:, 1] >= lo) & (rows[:, 1] < hi)
    if s.any():
        print(f'  [{lo:g},{hi:g}): n={s.sum():4d}  median|dlogL|={np.median(dl[s]):.2e}  max|dlogL|={dl[s].max():.2e}  '
              f'n(ref infeasible)={int(np.sum(~np.isfinite(r[sel][s])))}  median period {np.median(rows[s, 2]):.1f} y')
np.save(sys.argv[1].replace('.npz', '_slowmode.npy'), rows)
# (b) integrate check on the worst cases
both = np.isfinite(r) & np.isfinite(f)
worst = np.argsort(-np.where(both, np.abs(f - r), -1))[:6]
print('\nworst cases: ref, fast(eq), fast(phase1 integrated 60 y)')
for i in worst:
    v = F.composite_logL(X[i], phase1='integrate')[0]
    print('  %10.4f %10.4f %10.4f' % (r[i], f[i], v))
