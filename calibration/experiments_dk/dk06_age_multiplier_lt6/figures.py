"""Figures and posterior predictive check for one dk04-family experiment (dk04-dk07 each carry a copy).

    uv run python figures.py outputs/<run-or-pooled-dir>

Reads the collected fits (each <dir>/<fit>/result.json + result.npz), uses this experiment's own model (model/fast.py),
and writes:
  outputs/posterior_thinned.npz   1,000 equally weighted draws per replicate
  outputs/ppc_draws.npz           posterior predictive quantities at 1,000 pooled draws
  outputs/ppc_summary.json        the numbers the SUMMARY quotes (incidence by age, shape tests, first infection, ...)
  figures/replicate_agreement.png 5/50/95% of each parameter, per replicate, as a share of its bounds
  figures/marginals.png           pooled marginals across each parameter's bounds
  figures/ppc.png                 posterior predictive check against every likelihood term
Observed first-infection data appear only at 6/12/18/24 months (Kaplan-Meier with Greenwood 95%), not as a curve.
"""
import inspect
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "model"))
import fast as F  # noqa: E402
import constants as K  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"                           # default palette, light, slots 1-2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})
CUTS = (6, 12, 18, 24)


def cohort_p0(x):
    """Share never infected by age (months grid, p0) from this experiment's cohort, at model parameters x."""
    out = F.model_predict_fast(x[:-1], "eq")
    p, pso, foi = out[0], out[1], out[2]
    if hasattr(F, "make_prop"):                                # dk06: three regimes, multiplier under 6 months
        prop = F.make_prop(foi, p.sigma, p.rate_M, pso[0], pso[1])
    elif hasattr(F, "T_SWITCHES") and len(F.T_SWITCHES) == 2 and not hasattr(F, "make_prop"):   # dk07: age bands
        prop = F._Prop([F.cohort_generator(foi, p.sigma, p.rate_M, pso[0], False),
                        F.cohort_generator(foi, p.sigma, p.rate_M, pso[1], False),
                        F.cohort_generator(foi, p.sigma, p.rate_M, pso[2], True)], F.T_SWITCHES)
    elif "mat_inf_protect" in inspect.signature(F.cohort_generator).parameters:                # dk05
        mk = dict(mat_inf_protect=p.mat_inf_protect, mat_symp_reduce=p.mat_symp_reduce)
        prop = F._Prop(F.cohort_generator(foi, p.sigma, p.rate_M, pso, False, **mk),
                       F.cohort_generator(foi, p.sigma, p.rate_M, pso, True, **mk))
    else:                                                      # dk04
        prop = F._Prop(F.cohort_generator(foi, p.sigma, p.rate_M, pso, False),
                       F.cohort_generator(foi, p.sigma, p.rate_M, pso, True))
    t, Yc = F.simulate_cohort_fast(prop, 40, 600)
    return t / 30.4375, Yc[F._P0_IDX].sum(axis=0)


def km_at(a):
    t_all, e_all = K.FIRSTINF[:, 0], K.FIRSTINF[:, 1]
    s, gw = 1.0, 0.0
    for tt in np.unique(t_all[(e_all == 1) & (t_all <= a)]):
        n = np.sum(t_all >= tt); d = np.sum((t_all == tt) & (e_all == 1))
        s *= 1 - d / n; gw += d / (n * (n - d))
    return 1 - s, s * np.sqrt(gw)


def main(run_dir):
    run_dir = (HERE / run_dir) if not Path(run_dir).is_absolute() else Path(run_dir)
    fits = sorted(p for p in run_dir.iterdir() if (p / "result.json").exists())
    res = [json.loads((u / "result.json").read_text()) for u in fits]
    X = [np.load(u / "result.npz")["x"] for u in fits]
    names, lo, hi = res[0]["names"], np.array(res[0]["lo"]), np.array(res[0]["hi"])
    D = len(names)
    rng = np.random.default_rng(20261216)
    thin = np.stack([x[rng.choice(len(x), 1000, replace=False)] for x in X])
    (HERE / "outputs").mkdir(exist_ok=True); (HERE / "figures").mkdir(exist_ok=True)
    np.savez(HERE / "outputs" / "posterior_thinned.npz", x=thin, names=np.array(names), lo=lo, hi=hi,
             note="1,000 draws per replicate without replacement from each fit's 20,000 equally weighted particles")

    # replicate agreement
    fig, ax = plt.subplots(figsize=(8, 0.42 * D + 1.2))
    for k in range(D):
        for j, x in enumerate(X):
            q = (np.quantile(x[:, k], [.05, .5, .95]) - lo[k]) / (hi[k] - lo[k])
            y = D - 1 - k + 0.24 - j * 0.16
            ax.plot(q[[0, 2]], [y, y], color=BLUE, lw=1.6, solid_capstyle="round"); ax.plot(q[1], y, "o", color=BLUE, ms=3.5)
    ax.set_yticks(range(D)); ax.set_yticklabels(names[::-1]); ax.set_xlim(0, 1); ax.grid(axis="y", visible=False)
    ax.set_xlabel("position within the parameter's bounds (0 = lower, 1 = upper); one bar per replicate")
    fig.tight_layout(); fig.savefig(HERE / "figures" / "replicate_agreement.png"); plt.close(fig)

    # marginals
    P = np.vstack(X); ncol = 4; nrow = -(-D // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.1 * nrow))
    for k, ax in enumerate(axes.flat):
        if k >= D:
            ax.axis("off"); continue
        ax.hist(P[:, k], bins=np.linspace(lo[k], hi[k], 41), density=True, histtype="step", color=BLUE, lw=1.6)
        ax.set_title(names[k], fontsize=8.5, color=INK, loc="left"); ax.set_yticks([]); ax.set_xlim(lo[k], hi[k])
    fig.tight_layout(); fig.savefig(HERE / "figures" / "marginals.png"); plt.close(fig)

    # posterior predictive
    draws = thin.reshape(-1, D)[rng.choice(thin.shape[0] * thin.shape[1], 1000, replace=False)]
    IR, REP, VE, FIRST = [], [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for x in draws:
            out, parts = F.composite_logL(x, "eq", return_parts=True)
            am, p0 = cohort_p0(x)
            IR.append([parts["ir"][F._IR_LABEL[b]] for b in K.IR_BINS]); REP.append(parts["repeat_frac"]); VE.append(out[2])
            FIRST.append([1 - np.interp(a, am, p0) for a in CUTS])
    IR, REP, VE, FIRST = map(np.array, (IR, REP, VE, FIRST))
    np.savez(HERE / "outputs" / "ppc_draws.npz", x=draws, ir=IR, repeat=REP, ve=VE, first=FIRST, cuts=np.array(CUTS))
    c = np.array([K.IR_DATA[b][0] for b in K.IR_BINS]); pt = np.array([K.IR_DATA[b][1] for b in K.IR_BINS])
    lam = IR / 100 * pt; rep = rng.poisson(lam)
    chi = lambda k_, l_: ((k_ - l_) ** 2 / l_).sum(-1)
    share = lam / lam.sum(1, keepdims=True)
    rep_m = np.array([rng.multinomial(c.sum(), s_) for s_ in share])
    km = [km_at(a) for a in CUTS]
    summ = dict(
        log_evidence=[r["log_evidence"] for r in res], n_eval=[r["n_eval"] for r in res],
        ir_observed=(c / pt * 100).tolist(), ir_model_median=np.median(IR, 0).tolist(),
        ir_model_q05=np.quantile(IR, .05, 0).tolist(), ir_model_q95=np.quantile(IR, .95, 0).tolist(),
        ppc_p_chisq_3bins=float(np.mean(chi(rep, lam) >= chi(c, lam))),
        share_lt6_observed=float(c[0] / c.sum()), share_lt6_model_median=float(np.median(share[:, 0])),
        ppc_p_share_lt6_low=float(np.mean(rep_m[:, 0] <= c[0])),
        share_12_23_observed=float(c[2] / c.sum()), share_12_23_model_median=float(np.median(share[:, 2])),
        ppc_p_share_12_23_high=float(np.mean(rep_m[:, 2] <= c[2])),
        first_observed_km=[k_[0] for k_ in km], first_model_median=np.median(FIRST, 0).tolist(),
        repeat_observed=K.REPEAT_OBS / K.REPEAT_N, repeat_model_median=float(np.median(REP)),
        ve_target=K.VE_TARGET_TN, ve_model_median=float(np.nanmedian(VE)))
    (HERE / "outputs" / "ppc_summary.json").write_text(json.dumps(summ, indent=1))

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3), gridspec_kw=dict(width_ratios=[1.3, 0.8, 0.8, 1.4]))
    ax = axes[0]
    for k in range(3):
        q = np.quantile(IR[:, k], [.05, .25, .5, .75, .95])
        ax.plot([k, k], q[[0, 4]], color=BLUE, lw=1.4); ax.plot([k, k], q[[1, 3]], color=BLUE, lw=5, alpha=0.5, solid_capstyle="butt")
        o = c[k] / pt[k] * 100; e = 1.96 * np.sqrt(c[k]) / pt[k] * 100
        ax.errorbar(k + 0.18, o, yerr=[[min(e, o)], [e]], fmt="s", color=ORANGE, ms=4, lw=1.2)
    ax.set_xticks(range(3)); ax.set_xticklabels(K.IR_BINS); ax.set_xlim(-0.5, 2.6)
    ax.set_ylabel("symptomatic incidence per 100 person-months"); ax.set_title("incidence by age", fontsize=8.5, color=INK, loc="left")
    ax = axes[1]
    f = K.REPEAT_OBS / K.REPEAT_N; se = np.sqrt(f * (1 - f) / K.REPEAT_N)
    ax.hist(REP, bins=30, color=BLUE, alpha=0.75, orientation="horizontal"); ax.axhline(f, color=ORANGE, lw=1.6)
    ax.axhspan(f - 1.96 * se, f + 1.96 * se, color=ORANGE, alpha=0.15, lw=0); ax.set_xticks([])
    ax.set_ylabel("share of infected children with a repeat"); ax.set_title(f"repeat ({K.REPEAT_OBS}/{K.REPEAT_N})", fontsize=8.5, color=INK, loc="left")
    ax = axes[2]
    ax.hist(VE[np.isfinite(VE)], bins=30, color=BLUE, alpha=0.75, orientation="horizontal"); ax.axhline(K.VE_TARGET_TN, color=ORANGE, lw=1.6)
    ax.axhspan(K.VE_TARGET_TN - 1.96 * K.VE_SIGMA_TN, K.VE_TARGET_TN + 1.96 * K.VE_SIGMA_TN, color=ORANGE, alpha=0.15, lw=0)
    ax.set_xticks([]); ax.set_ylabel("VE against RVGE, 6-24 months"); ax.set_title("Tamil Nadu VE anchor", fontsize=8.5, color=INK, loc="left")
    ax = axes[3]
    for k, a in enumerate(CUTS):
        m = np.quantile(FIRST[:, k], [.05, .5, .95])
        ax.plot([k - 0.09] * 2, m[[0, 2]], color=BLUE, lw=5, alpha=0.5, solid_capstyle="butt", label="model, median and 90%" if k == 0 else None)
        ax.plot(k - 0.09, m[1], "o", color=BLUE, ms=4)
        ax.errorbar(k + 0.09, km[k][0], yerr=1.96 * km[k][1], fmt="s", color=ORANGE, ms=4, lw=1.2,
                    label="observed (Kaplan-Meier, 95%)" if k == 0 else None)
    ax.set_xticks(range(len(CUTS))); ax.set_xticklabels([f"by {a} m" for a in CUTS]); ax.set_ylim(0, None)
    ax.set_ylabel("share with a first infection"); ax.set_title("age at first infection", fontsize=8.5, color=INK, loc="left")
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout(); fig.savefig(HERE / "figures" / "ppc.png"); plt.close(fig)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
