"""Adaptive tempered SMC with ensemble slice-sampling moves (numpy only).

Target at inverse temperature phi in [0, 1], on the unit box u in [0, 1]^d:

    pi_phi(u)  proportional to  prior(u) * L(u) ** phi

Algorithm
---------
0. Initial particles: draw from the prior and keep those with a finite log-likelihood until N are kept
   (rejection to the feasible part of the prior). pi_0 is therefore the prior restricted to where the model
   returns a likelihood; the kept fraction enters the evidence estimate.
1. Repeat until phi = 1 (Del Moral, Doucet & Jasra 2006; adaptive tempering, Jasra et al. 2011):
   a. choose the next phi by bisection so the ESS of the incremental weights L ** (phi' - phi) is ess_frac * N;
   b. reweight and resample (systematic) to N equally weighted particles;
   c. move every particle with ensemble slice sampling (Karamanis & Beutler 2020, "differential move"), which
      leaves pi_phi invariant. One sweep updates the particles in two random halves; a particle in one half
      moves along the line through itself in direction mu * (x_j - x_k), x_j and x_k two distinct particles of
      the other half:
        - slice height: log y = log pi_phi(x) - Exp(1);
        - bracket [L, R] of unit width at a random offset around x (in units of the direction), each end stepped
          out by one unit until it lies outside the slice (outside the box or an infeasible point counts as
          outside);
        - draw t uniformly in the bracket; accept if log pi_phi(x + t * eta) > log y, else shrink the bracket
          toward 0 at t and draw again.
      Every update moves (no rejection). Sweeps repeat until the particles have decorrelated from their
      positions at the start of the stage (mean |corr| over coordinates below corr_target), between min_sweeps
      and max_sweeps.
   d. mu adapts between stages toward equal numbers of expansions and contractions (zeus's tuning rule,
      mu <- 2 mu Ne / (Ne + Nc)); adapting only between stages keeps each stage's kernel fixed.

Every log-likelihood is evaluated through loglik(U) -> (n,) on points inside the prior's support, so the caller
can parallelise and cache. All control flow depends only on random draws from `rng` and on log-likelihood
values, so a stage replayed from its checkpoint with the same rng state requests the same batches in the same
order (the caller's replay cache relies on this).
"""
from __future__ import annotations

import time

import numpy as np


def ess(logw):
    logw = np.asarray(logw, float)
    if not np.isfinite(logw).any():
        return 0.0
    w = np.exp(logw - np.max(logw[np.isfinite(logw)]))
    w[~np.isfinite(w)] = 0.0
    return float(w.sum() ** 2 / np.sum(w ** 2))


def systematic(w, rng):
    n = len(w)
    c = np.cumsum(w / w.sum())
    c[-1] = 1.0
    return np.searchsorted(c, (rng.random() + np.arange(n)) / n)


def _mean_abs_corr(a, b):
    """Mean over coordinates of |corr(a[:, k], b[:, k])|; coordinates with no spread count as 0."""
    out = []
    for k in range(a.shape[1]):
        sa, sb = a[:, k].std(), b[:, k].std()
        out.append(0.0 if sa < 1e-15 or sb < 1e-15 else abs(np.corrcoef(a[:, k], b[:, k])[0, 1]))
    return float(np.mean(out))


class TemperedSMC:
    """State lives in plain arrays so it pickles; `run` resumes from `state` when one is given."""

    def __init__(self, loglik, log_prior, sample_prior, n_particles, d, *, rng, ess_frac=0.5, mu0=1.0,
                 min_sweeps=2, max_sweeps=30, corr_target=0.1, max_out=50, max_shrink=100, max_stages=200,
                 log=print, on_stage_start=None, save_state=None):
        self.loglik, self.log_prior, self.sample_prior = loglik, log_prior, sample_prior
        self.N, self.d, self.rng = int(n_particles), int(d), rng
        self.ess_frac, self.mu = ess_frac, float(mu0)
        self.min_sweeps, self.max_sweeps, self.corr_target = min_sweeps, max_sweeps, corr_target
        self.max_out, self.max_shrink, self.max_stages = max_out, max_shrink, max_stages
        self.log = log
        self.on_stage_start = on_stage_start or (lambda k: None)
        self.save_state = save_state or (lambda s: None)
        self.n_eval = 0
        self._stage_evals = 0

    # -- target ------------------------------------------------------------------------------------------
    def _eval(self, U):
        """(log pi_phi pieces) for a batch: returns ll, lp. The model runs only inside the prior's support."""
        U = np.atleast_2d(U)
        lp = np.asarray(self.log_prior(U), float)
        ll = np.full(len(U), -np.inf)
        ok = np.isfinite(lp)
        if ok.any():
            ll[ok] = np.asarray(self.loglik(U[ok]), float)
            self.n_eval += int(ok.sum())
            self._stage_evals += int(ok.sum())
        return ll, lp

    @staticmethod
    def _logpi(ll, lp, phi):
        return np.where(np.isfinite(ll) & np.isfinite(lp), lp + phi * np.where(np.isfinite(ll), ll, 0.0), -np.inf)

    # -- initial particles ---------------------------------------------------------------------------------
    def _init(self):
        keep_u, keep_ll, keep_lp, drawn = [], [], [], 0
        while sum(len(k) for k in keep_u) < self.N:
            U = self.sample_prior(self.N, self.rng)
            ll, lp = self._eval(U)
            drawn += len(U)
            ok = np.isfinite(ll) & np.isfinite(lp)
            keep_u.append(U[ok]); keep_ll.append(ll[ok]); keep_lp.append(lp[ok])
            self.log(f"init: drew {drawn}, feasible so far {sum(len(k) for k in keep_u)}")
        U, ll, lp = (np.concatenate(a)[: self.N] for a in (keep_u, keep_ll, keep_lp))
        n_ok = sum(len(k) for k in keep_u)
        # evidence contribution of truncating the prior to its feasible part: log P(feasible)
        return dict(u=U, ll=ll, lp=lp, phi=0.0, logZ=float(np.log(n_ok / drawn)), stages=[], mu=self.mu,
                    n_eval=self.n_eval, init=dict(drawn=drawn, feasible=n_ok, feasible_frac=n_ok / drawn))

    # -- one half-sweep of ensemble slice moves ------------------------------------------------------------
    def _slice_half(self, u, ll, lp, phi, sel, other):
        rng, m = self.rng, len(sel)
        x0 = u[sel]
        logy = self._logpi(ll[sel], lp[sel], phi) - rng.exponential(size=m)
        ja = rng.integers(0, len(other), m)
        jb = rng.integers(0, len(other) - 1, m)
        jb = np.where(jb >= ja, jb + 1, jb)
        eta = self.mu * (u[other[ja]] - u[other[jb]])
        L = -rng.random(m)
        R = L + 1.0
        n_exp = 0
        # step out both ends in lockstep: one batch per round holds every end still inside the slice
        act_L, act_R = np.ones(m, bool), np.ones(m, bool)
        steps_L, steps_R = np.zeros(m, int), np.zeros(m, int)
        while act_L.any() or act_R.any():
            iL, iR = np.where(act_L)[0], np.where(act_R)[0]
            X = np.concatenate([x0[iL] + L[iL, None] * eta[iL], x0[iR] + R[iR, None] * eta[iR]])
            lli, lpi = self._eval(X)
            inside = self._logpi(lli, lpi, phi) > np.concatenate([logy[iL], logy[iR]])
            inL, inR = inside[: len(iL)], inside[len(iL):]
            # an end inside the slice moves out one unit and is evaluated again next round
            gL, gR = iL[inL], iR[inR]
            L[gL] -= 1.0; R[gR] += 1.0
            steps_L[gL] += 1; steps_R[gR] += 1
            n_exp += len(gL) + len(gR)
            act_L[:] = False; act_R[:] = False
            act_L[gL[steps_L[gL] < self.max_out]] = True
            act_R[gR[steps_R[gR] < self.max_out]] = True
        capped = int(((steps_L >= self.max_out) | (steps_R >= self.max_out)).sum())
        # shrink: draw in the bracket until a point lies in the slice
        new_u, new_ll, new_lp = x0.copy(), ll[sel].copy(), lp[sel].copy()
        done = np.zeros(m, bool)
        n_con = 0
        for _ in range(self.max_shrink):
            idx = np.where(~done)[0]
            if not len(idx):
                break
            t = L[idx] + rng.random(len(idx)) * (R[idx] - L[idx])
            X = x0[idx] + t[:, None] * eta[idx]
            lli, lpi = self._eval(X)
            ok = self._logpi(lli, lpi, phi) > logy[idx]
            a = idx[ok]
            new_u[a], new_ll[a], new_lp[a] = X[ok], lli[ok], lpi[ok]
            done[a] = True
            r, tr = idx[~ok], t[~ok]
            L[r] = np.where(tr < 0, tr, L[r])
            R[r] = np.where(tr >= 0, tr, R[r])
            n_con += len(r)
        stuck = int((~done).sum())          # left in place after max_shrink draws (should be ~0)
        u[sel], ll[sel], lp[sel] = new_u, new_ll, new_lp
        return n_exp, n_con, capped, stuck

    # -- main loop -----------------------------------------------------------------------------------------
    def run(self, state=None):
        if state is None:
            self.on_stage_start(0)
            state = self._init()
            self.save_state(dict(state, rng=self.rng.bit_generator.state))
        else:
            self.rng.bit_generator.state = state["rng"]
            self.mu, self.n_eval = state["mu"], state["n_eval"]
            self.log(f"resumed at phi {state['phi']:.4g}, stage {len(state['stages'])}, {self.n_eval} evaluations")
        u, ll, lp = state["u"].copy(), state["ll"].copy(), state["lp"].copy()
        phi, logZ, stages = state["phi"], state["logZ"], list(state["stages"])
        n = self.N
        while phi < 1.0 and len(stages) < self.max_stages:
            k = len(stages) + 1
            self.on_stage_start(k)
            t0, self._stage_evals = time.time(), 0
            # a. next temperature
            def ess_at(p):
                return ess(np.where(np.isfinite(ll), (p - phi) * ll, -np.inf))
            if ess_at(1.0) >= self.ess_frac * n:
                new_phi = 1.0
            else:
                lo, hi = phi, 1.0
                for _ in range(100):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if ess_at(mid) >= self.ess_frac * n else (lo, mid)
                new_phi = max(lo, phi + 1e-12)
            logw = np.where(np.isfinite(ll), (new_phi - phi) * ll, -np.inf)
            mx = np.max(logw)
            w = np.exp(logw - mx)
            logZ += float(mx + np.log(np.mean(w)))
            ess_before, wmax = ess(logw), float(w.max() / w.sum())
            phi = new_phi
            # b. resample
            idx = systematic(w, self.rng)
            u, ll, lp = u[idx], ll[idx], lp[idx]
            unique_after_resample = int(len(np.unique(idx)))
            # c. move
            u_start = u.copy()
            ne = nc = capped = stuck = 0
            sweeps, corr = 0, 1.0
            while sweeps < self.min_sweeps or (corr > self.corr_target and sweeps < self.max_sweeps):
                perm = self.rng.permutation(n)
                halves = (perm[: n // 2], perm[n // 2:])
                for h in (0, 1):
                    e_, c_, cap_, st_ = self._slice_half(u, ll, lp, phi, halves[h], halves[1 - h])
                    ne += e_; nc += c_; capped += cap_; stuck += st_
                sweeps += 1
                corr = _mean_abs_corr(u_start, u)
            ratio = ne / max(ne + nc, 1)
            rec = dict(stage=k, phi=float(phi), ess_before_resample=ess_before, max_weight_share=wmax,
                       unique_after_resample=unique_after_resample, sweeps=sweeps, corr_end=corr, mu=self.mu,
                       expand_ratio=ratio, evals=self._stage_evals, evals_per_update=self._stage_evals / (n * sweeps),
                       capped=capped, stuck=stuck, n_eval=self.n_eval, logZ=logZ, seconds=time.time() - t0,
                       ll_median=float(np.median(ll)), ll_max=float(np.max(ll)))
            stages.append(rec)
            self.log(f"stage {k}: phi {phi:.4g}  ESS {ess_before:.0f}  sweeps {sweeps}  corr {corr:.2f}  "
                     f"mu {self.mu:.3f}  exp/(exp+con) {ratio:.2f}  evals/update {rec['evals_per_update']:.1f}  "
                     f"stage evals {self._stage_evals}  logL med {rec['ll_median']:.1f} max {rec['ll_max']:.1f}  "
                     f"[{rec['seconds']:.0f}s]")
            self.mu = float(self.mu * np.clip(2.0 * ratio, 0.5, 2.0))
            state = dict(u=u, ll=ll, lp=lp, phi=phi, logZ=logZ, stages=stages, mu=self.mu, n_eval=self.n_eval,
                         init=state["init"], rng=self.rng.bit_generator.state)
            self.save_state(state)
        return dict(u=u, ll=ll, lp=lp, phi=phi, logZ=logZ, stages=stages, n_eval=self.n_eval, init=state["init"],
                    converged=bool(phi >= 1.0))
