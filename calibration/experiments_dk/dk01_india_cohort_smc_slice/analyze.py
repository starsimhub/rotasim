"""Compare dk01 SMC replicates with each other and with exp180 (flat prior).

    uv run python analyze.py outputs/<run>        # reads <run>/<fit>/result.{json,npz}

Writes <run>/comparison.csv, <run>/summary.txt and figures/<run>_{marginals,corr}.png.

R-hat here is the classic between/within statistic computed with each replicate (or exp180 ensemble) as one
"chain" of draws. For SMC replicates the draws within a replicate are an equally weighted particle set, not a Markov
chain, so this measures agreement between independent runs, which is the question.
exp180's pooled, thinned samples (../../experiments/180_india_cohort_mcmc/outputs/posterior_samples_flat.npy) are ordered
ensemble-major (4 ensembles x 28 walkers x thinned steps), so they split back into the 4 ensembles.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E180 = HERE.parents[1] / "experiments" / "180_india_cohort_mcmc" / "outputs" / "posterior_samples_flat.npy"
Q = (0.05, 0.5, 0.95)


def rhat(chains):
    """Gelman-Rubin R-hat for a list of 1-D arrays (equal lengths not required)."""
    m = len(chains)
    n = min(len(c) for c in chains)
    cs = [np.asarray(c[:n], float) for c in chains]
    means = np.array([c.mean() for c in cs])
    W = np.mean([c.var(ddof=1) for c in cs])
    B = n * means.var(ddof=1)
    var_hat = (n - 1) / n * W + B / n
    return float(np.sqrt(var_hat / W)) if W > 0 else float("nan")


def load_run(run_dir):
    fits = []
    for d in sorted(p for p in Path(run_dir).iterdir() if (p / "result.json").exists()):
        j = json.loads((d / "result.json").read_text())
        z = np.load(d / "result.npz")
        fits.append(dict(name=d.name, x=z["x"], ll=z["ll"], j=j))
    return fits


def main(run_dir):
    run_dir = Path(run_dir)
    fits = load_run(run_dir)
    if not fits:
        sys.exit(f"no finished fits under {run_dir}")
    names = fits[0]["j"]["names"]
    lo, hi = np.array(fits[0]["j"]["lo"]), np.array(fits[0]["j"]["hi"])
    span = hi - lo
    e180 = np.load(E180)
    e180_ens = np.split(e180, 4)
    pooled = np.concatenate([f["x"] for f in fits])
    lines, rows = [], []
    lines.append(f"{len(fits)} SMC replicates: " + ", ".join(
        f"{f['name']} ({len(f['j']['stages'])} stages, {f['j']['n_eval'] / 1e3:.0f}k runs, logZ {f['j']['log_evidence']:.2f}, "
        f"logL max {np.max(f['ll']):.2f})" for f in fits))
    lines.append("exp180 flat: 4 ensembles x 28 walkers x 3000 steps = 336k runs; logp medians -278.5/-278.6/-278.8/-278.0")
    hdr = (f"{'param':22s} {'SMC 5/50/95 (pooled)':>26s} {'w90':>5s} {'Rhat':>5s} | {'exp180 5/50/95':>26s} {'w90':>5s} "
           f"{'Rhat':>5s} | replicate medians")
    lines += ["", hdr, "-" * len(hdr)]
    for k, n in enumerate(names):
        qs = np.quantile(pooled[:, k], Q)
        qe = np.quantile(e180[:, k], Q)
        r_s = rhat([f["x"][:, k] for f in fits]) if len(fits) > 1 else float("nan")
        r_e = rhat([e[:, k] for e in e180_ens])
        w_s, w_e = (qs[2] - qs[0]) / span[k], (qe[2] - qe[0]) / span[k]
        meds = [float(np.median(f["x"][:, k])) for f in fits]
        rows.append(dict(param=n, smc_q05=qs[0], smc_q50=qs[1], smc_q95=qs[2], smc_w90=w_s, smc_rhat=r_s,
                         e180_q05=qe[0], e180_q50=qe[1], e180_q95=qe[2], e180_w90=w_e, e180_rhat=r_e,
                         **{f"med_{f['name']}": m for f, m in zip(fits, meds)}))
        lines.append(f"{n:22s} {qs[0]:8.3f}{qs[1]:9.3f}{qs[2]:9.3f} {w_s:5.2f} {r_s:5.2f} | {qe[0]:8.3f}{qe[1]:9.3f}"
                     f"{qe[2]:9.3f} {w_e:5.2f} {r_e:5.2f} | " + " ".join(f"{m:.3f}" for m in meds))
    C = np.corrcoef(pooled.T)
    iu = np.triu_indices(len(names), 1)
    top = sorted(zip(np.abs(C[iu]), C[iu], iu[0], iu[1]), reverse=True)[:8]
    lines += ["", "largest posterior correlations (SMC pooled):"]
    lines += [f"  {names[i]:22s} {names[j]:22s} {c:+.2f}" for _, c, i, j in top]
    text = "\n".join(lines)
    print(text)
    (run_dir / "summary.txt").write_text(text + "\n")
    import pandas as pd
    pd.DataFrame(rows).to_csv(run_dir / "comparison.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figs = HERE / "figures"
        figs.mkdir(exist_ok=True)
        fig, axs = plt.subplots(3, 5, figsize=(16, 9))
        for k, ax in enumerate(axs.flat):
            if k >= len(names):
                ax.axis("off")
                continue
            bins = np.linspace(lo[k], hi[k], 41)
            for i, e in enumerate(e180_ens):
                ax.hist(e[:, k], bins=bins, histtype="step", color="0.6", density=True, lw=1,
                        label="exp180 ensembles" if i == 0 else None)
            for i, f in enumerate(fits):
                ax.hist(f["x"][:, k], bins=bins, histtype="step", color=f"C{i}", density=True, lw=1.4,
                        label=f"SMC {f['name'][:3]}")
            ax.set_title(names[k], fontsize=9)
            ax.set_yticks([])
        axs.flat[0].legend(fontsize=7)
        fig.suptitle(f"dk01 SMC replicates (colour) vs exp180's four MCMC ensembles (grey), flat prior")
        fig.tight_layout()
        fig.savefig(figs / f"{run_dir.name}_marginals.png", dpi=110)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
        ax.set_yticks(range(len(names)), names, fontsize=7)
        fig.colorbar(im)
        ax.set_title("Posterior correlation, dk01 SMC (pooled replicates)")
        fig.tight_layout()
        fig.savefig(figs / f"{run_dir.name}_corr.png", dpi=110)
        plt.close(fig)
    except Exception as e:                       # figures are a convenience; the table is the record
        print(f"(figures skipped: {e})")


if __name__ == "__main__":
    main(sys.argv[1])
