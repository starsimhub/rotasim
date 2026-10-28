"""Exp 106 copy of the exp103 model, with a booster that can depend on doses received d (per-d booster coverage; the 9mo layout keeps d
through the 6-9m block). A scalar booster coverage reproduces exp103/105.

Original exp103 docstring: population-level (herd-inclusive) vaccine model with the exp101/102 maternal-track mechanism.

One generic, vectorised replacement for the per-site exp62/90/95 (3-dose), exp98 (2-dose) and exp68/84/87 (booster)
population models. Same mechanics as those models -- fine <6m sub-bins at the real dose ages carrying a doses-received
axis d (d == b on schedule), conditional coverage cascade C_j = cov**(1/2**(n-j)), doses applied as flow splits at fine-bin
boundaries, optional dose-history-blind booster at 6 or 9 months -- with the exp101 change to WHAT a taking dose does:

  * a taking dose advances the infection-order counter (S/IS/IA/R shift by one order) with take p_U;
  * infants still maternally immune get take p_M = m * p_U and, if they take, move to the "vaccinated while maternal"
    track t+1 (t = takes so far), which exits into order block min(t, 3) when the maternal Erlang chain ends
    (exp101's Mv tracks). K = n_doses + 2 tracks so a booster can still advance a track.
  * the pinned/fitted take is a COURSE take T (independence across doses); p_U is solved per fit from its own maternal
    duration (maternal_common.solve_p_U), exactly as in the cohort fits.

p_U = p_M = per-dose take with M untouched (take_M = None) reproduces the old models (validate.py).
"""
import sys, pathlib
import numpy as np
from scipy.integrate import solve_ivp

HERE = pathlib.Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path.insert(0, str(EXPS / '54_india_ode_approximation'))
sys.path.insert(0, str(EXPS / '102_india_bangladesh_maternal_vaccine_interaction'))
from ode_model import (ODEParams, N_MAT_STAGES, N_ORDERS, N_CONTACTS)
import maternal_common as MC

MONTH_DAYS = 30.4375
LT6M_END = 182.625
ORDER_STATES = 4


class Layout:
    """Block structure for one (n_doses, booster_timing)."""
    def __init__(self, dose_ages_days, booster_timing='6mo'):
        self.dose_ages = list(dose_ages_days)
        self.n_doses = len(self.dose_ages)
        self.K = self.n_doses + 2                          # maternal tracks: takes 0..n_doses+1
        self.L = N_MAT_STAGES * self.K + 4 * ORDER_STATES   # local state size
        self.sM = slice(0, N_MAT_STAGES * self.K)
        o = N_MAT_STAGES * self.K
        self.sS, self.sIS, self.sIA, self.sR = (slice(o + i * 4, o + (i + 1) * 4) for i in range(4))
        edges = [0.0] + self.dose_ages + [LT6M_END]
        self.n_fine = len(edges) - 1
        self.fine_widths = np.diff(edges)
        self.fine_labels = ['%g-%gwk' % (round(a / 7, 1), round(b / 7, 1)) for a, b in zip(edges[:-1], edges[1:])]
        if booster_timing == '6mo':
            self.coarse_labels = ['6-11m', '12-23m', '24-35m', '36m+']
            self.coarse_widths = [182.625, 365.25, 365.25, None]
            self.booster_after_coarse = None
        elif booster_timing == '9mo':
            w1 = 3 * MONTH_DAYS; w2 = 365.25 - 9 * MONTH_DAYS
            self.coarse_labels = ['6-9m', '9-11m', '12-23m', '24-35m', '36m+']
            self.coarse_widths = [w1, w2, 365.25, 365.25, None]
            self.booster_after_coarse = 0
        else:
            raise ValueError(booster_timing)
        self.timing = booster_timing
        self.n_coarse = len(self.coarse_labels)
        # blocks: fine (b, d) for d <= b, then coarse c
        self.carry_d = (booster_timing == '9mo')     # exp106: keep doses-received d through the 6-9m block
        self.blocks = ([('f', b, d) for b in range(self.n_fine) for d in range(b + 1)] +
                       [('c', c, d) for c in range(self.n_coarse) for d in (range(self.n_doses + 1) if (c == 0 and self.carry_d) else [0])])
        self.index = {blk: i for i, blk in enumerate(self.blocks)}
        self.nb = len(self.blocks)
        self.exit_rate = np.array([1.0 / self.fine_widths[b] if k == 'f' else
                                   (1.0 / self.coarse_widths[b] if self.coarse_widths[b] is not None else 0.0)
                                   for k, b, d in self.blocks])
        # initial-condition age weights (as exp62/98): width-proportional, last coarse bin counts as 3 years
        widths = list(self.fine_widths) + [w if w is not None else 3 * 365.25 for w in self.coarse_widths]
        self.weights = np.array(widths) / sum(widths)
        self.size = self.nb * self.L


class VaxCfg:
    def __init__(self, layout, p: ODEParams, pU, pM, coverage, pb=0.0, pMb=0.0, booster_coverage=0.0, cond=None):
        self.lay = layout; self.p = p
        self.pU, self.pM = float(pU), float(pM)
        self.pb, self.pMb = float(pb), float(pMb)
        n = layout.n_doses
        # booster_coverage: scalar (history-blind) or a length n+1 sequence indexed by doses received d
        self.bcov_d = np.full(n + 1, float(booster_coverage)) if np.isscalar(booster_coverage) else np.asarray(booster_coverage, float)
        assert len(self.bcov_d) == n + 1
        if cond is None:
            C = [coverage ** (1.0 / 2 ** (n - j)) for j in range(1, n + 1)]     # C_j; C_n = coverage
            cond = [C[0]] + [(C[j] / C[j - 1]) if C[j - 1] > 0 else 0.0 for j in range(1, n)]
        self.cond = list(cond)


def _take(x, lay, pU, pM):
    """Apply a dose with take pU (order blocks) / pM (maternal tracks) to a flow vector x of local size L.
    Returns x after the takers have been advanced (order shift or track t -> t+1)."""
    out = x.copy()
    for s in (lay.sS, lay.sIS, lay.sIA, lay.sR):
        v = x[s]; mv = pU * v
        o = v - mv
        o[1] += mv[0]; o[2] += mv[1]; o[3] += mv[2] + mv[3]
        out[s] = o
    if pM > 0:
        M = x[lay.sM].reshape(lay.K, N_MAT_STAGES); Mo = M.copy()
        for t in range(lay.K - 1):
            mv = pM * M[t]; Mo[t] -= mv; Mo[t + 1] += mv
        out[lay.sM] = Mo.reshape(-1)
    return out


def rhs(t, y, vp: VaxCfg):
    lay, p = vp.lay, vp.p
    nb, K = lay.nb, lay.K
    Y = y.reshape(nb, lay.L)
    M = Y[:, lay.sM].reshape(nb, K, N_MAT_STAGES)
    S, IS, IA, R = Y[:, lay.sS], Y[:, lay.sIS], Y[:, lay.sIA], Y[:, lay.sR]
    N = Y.sum()
    foi = N_CONTACTS * p.base_beta * (IS.sum() + 0.1 * IA.sum()) / max(N, 1e-9)
    births = p.birth_rate * N

    dM = -p.rate_M * M
    dM[:, :, 1:] += p.rate_M * M[:, :, :-1]
    dM[0, 0, 0] += births                                   # block 0 = fine (0, 0)
    inf = foi * p.sigma[None, :] * S
    dS = -inf
    dS[:, 1] += p.omega_R * R[:, 0]; dS[:, 2] += p.omega_R * R[:, 1]; dS[:, 3] += p.omega_R * (R[:, 2] + R[:, 3])
    ex = p.rate_M * M[:, :, -1]
    for k in range(K):
        dS[:, min(k, 3)] += ex[:, k]
    dIS = inf - p.gamma_s * IS
    dIA = p.gamma_s * IS - p.gamma_a * IA
    dR = p.gamma_a * IA - p.omega_R * R
    D = np.concatenate([dM.reshape(nb, -1), dS, dIS, dIA, dR], axis=1)

    F = lay.exit_rate[:, None] * Y
    D -= F
    n = lay.n_doses
    for i, (kind, b, d) in enumerate(lay.blocks):
        flow = F[i]
        if kind == 'f':
            if b < n and d == b:
                c = vp.cond[b]
                D[lay.index[('f', b + 1, d)]] += (1 - c) * flow
                D[lay.index[('f', b + 1, d + 1)]] += _take(c * flow, lay, vp.pU, vp.pM)
            elif b < lay.n_fine - 1:
                D[lay.index[('f', b + 1, d)]] += flow
            else:
                dest = lay.index[('c', 0, d if lay.carry_d else 0)]
                bc = vp.bcov_d[d]
                if lay.booster_after_coarse is None and bc > 0:
                    D[dest] += (1 - bc) * flow + _take(bc * flow, lay, vp.pb, vp.pMb)
                else:
                    D[dest] += flow
        else:
            if b < lay.n_coarse - 1:
                dest = lay.index[('c', b + 1, 0)]
                bc = vp.bcov_d[d]
                if lay.booster_after_coarse == b and bc > 0:
                    D[dest] += (1 - bc) * flow + _take(bc * flow, lay, vp.pb, vp.pMb)
                else:
                    D[dest] += flow
    D -= p.death_rate * Y
    return D.reshape(-1)


def initial_state(lay, n_agents=40_000, init_prevalence=0.04):
    Y0 = np.zeros((lay.nb, lay.L))
    for b in range(lay.n_fine):
        Y0[lay.index[('f', b, 0)], lay.sS.start] = n_agents * lay.weights[b]
    for c in range(lay.n_coarse):
        Y0[lay.index[('c', c, 0)], lay.sS.start] = n_agents * lay.weights[lay.n_fine + c]
    seed = lay.index[('c', min(1, lay.n_coarse - 1), 0)]
    n_seed = n_agents * init_prevalence
    Y0[seed, lay.sS.start] -= n_seed
    Y0[seed, lay.sIS.start] += n_seed
    return Y0.reshape(-1)


def simulate(lay, p, pU, pM, coverage, pb=0.0, pMb=0.0, booster_coverage=0.0, cond=None,
             n_agents=40_000, years=60, n_eval=400):
    vp = VaxCfg(lay, p, pU, pM, coverage, pb, pMb, booster_coverage, cond)
    t_span = (0, years * 365.25)
    sol = solve_ivp(rhs, t_span, initial_state(lay, n_agents), args=(vp,), method='BDF',
                    t_eval=np.linspace(*t_span, n_eval), rtol=1e-8, atol=1e-6, max_step=10.0)
    return sol, vp


def p_symp_matrix(label_group, spec):
    """Per-order P(symptomatic) for one age group. spec = dict(p_age={'<6m','6-11m','12plus'}, order_mult=[m1,m2,m3+])."""
    pa = spec['p_age'][label_group]; om = spec['order_mult']
    return np.array([pa * om[0], pa * om[1], pa * om[2], pa * om[2]])


def age_group(label):
    if label in ('6-11m', '6-9m', '9-11m'):
        return '6-11m'
    if label in ('12-23m', '24-35m', '36m+'):
        return '12plus'
    return '<6m'


def summarize(sol, vp, spec):
    """Final-timepoint per-bin incidence (per 100 person-months): all-infection and symptomatic; fine bins dose-collapsed.
    Returns canonical 5 bins [<6m, 6-11m, 12-23m, 24-35m, 36m+] (pop-weighted aggregation of the fine / 6-9m,9-11m bins)."""
    lay, p = vp.lay, vp.p
    Y = sol.y[:, -1].reshape(lay.nb, lay.L)
    blocks, labels = [], []
    for b in range(lay.n_fine):
        blocks.append(sum(Y[lay.index[('f', b, d)]] for d in range(b + 1))); labels.append(lay.fine_labels[b])
    for c in range(lay.n_coarse):
        ds = range(lay.n_doses + 1) if (c == 0 and lay.carry_d) else [0]
        blocks.append(sum(Y[lay.index[('c', c, d)]] for d in ds)); labels.append(lay.coarse_labels[c])
    IS_t = sum(bk[lay.sIS].sum() for bk in blocks); IA_t = sum(bk[lay.sIA].sum() for bk in blocks)
    N_t = sum(bk.sum() for bk in blocks)
    foi = N_CONTACTS * p.base_beta * (IS_t + 0.1 * IA_t) / N_t
    scale = (365.25 / 12.0) * 100
    rows = []
    for lab, bk in zip(labels, blocks):
        n_a = bk.sum()
        inc = foi * p.sigma * bk[lay.sS] / n_a
        rows.append((lab, n_a, float(inc.sum()) * scale, float((inc * p_symp_matrix(age_group(lab), spec)).sum()) * scale,
                     100 * n_a / Y.sum()))
    nf = lay.n_fine
    fine = rows[:nf]; rest = rows[nf:]
    def agg(rs):
        n = sum(r[1] for r in rs)
        return (n, sum(r[2] * r[1] for r in rs) / n, sum(r[3] * r[1] for r in rs) / n, sum(r[4] for r in rs))
    out = [agg(fine)]
    if lay.timing == '9mo':
        out.append(agg(rest[:2])); rest = rest[2:]
    else:
        out.append(agg(rest[:1])); rest = rest[1:]
    out += [agg([r]) for r in rest]
    return dict(n=[o[0] for o in out], ir_all=[o[1] for o in out], ir_symp=[o[2] for o in out], pct=[o[3] for o in out])


def course_to_per_dose(T, m, mat_mean_duration, dose_ages):
    """Per-dose p_U for course take T (independence), or None if unreachable at this maternal duration."""
    pU, feasible, _ = MC.solve_p_U(T, m, mat_mean_duration, dose_ages)
    return pU if feasible else None
