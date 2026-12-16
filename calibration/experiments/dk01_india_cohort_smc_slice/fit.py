"""Run, or resume, one tempered-SMC (ensemble slice) fit of the exp180 target, on the laptop or a Coiled VM.

    python fit.py --out outputs/local/smoke --particles 32 --max-sweeps 2 --max-stages 2 --processes 8

What survives losing the machine (the design of the TB prototype's fit_unit.py):
  1. the sampler's whole state, written to the store after the initial draw and after every stage;
  2. every batch of log-likelihoods of the stage in progress, written as it is computed.
A restarted fit loads (1) and repeats the interrupted stage with the same random stream. It asks for the same
batches in the same order, finds them in (2) (checked point for point), and reaches the point of interruption
without running the model again. The stage's batches are deleted once its checkpoint is safe.

The seed comes from the fit's identity (replicate), never from the machine.
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import pickle
import platform
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from smc_slice import TemperedSMC  # noqa: E402
from store import Store, vm_metadata  # noqa: E402

DEFAULTS = dict(replicate=0, particles=1000, ess_frac=0.5, min_sweeps=2, max_sweeps=12, corr_target=0.1,
                max_stages=200)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS")


def unit_name(spec):
    s = {**DEFAULTS, **spec}
    return f"r{s['replicate']:02d}_n{s['particles']}_s{s['max_sweeps']}"


def unit_seed(spec):
    return [20261216, int({**DEFAULTS, **spec}["replicate"])]


# -- worker processes -----------------------------------------------------------------------------------------
_T = None


def _init_worker():
    for v in THREAD_VARS:
        os.environ[v] = "1"
    global _T
    import target as T                       # loads exp148's worker once per process
    _T = T


def _one(u):
    t = time.perf_counter()
    v = _T.loglik_u(u)
    return v, time.perf_counter() - t


class Evaluator:
    """Log-likelihoods for a batch of unit-box points across worker processes (spawned, retired after
    max_tasks runs each so that any per-solve memory growth cannot accumulate)."""

    def __init__(self, processes, max_tasks=400):
        self.processes, self.max_tasks = processes, max_tasks
        self._pool = None
        self.busy_s = self.wall_s = 0.0
        self.n = self.rebuilds = 0

    def _get(self):
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self.processes, mp_context=mp.get_context("spawn"),
                                             initializer=_init_worker, max_tasks_per_child=self.max_tasks)
        return self._pool

    def __call__(self, U):
        t0 = time.perf_counter()
        for attempt in range(3):
            try:
                out = list(self._get().map(_one, list(np.asarray(U, float)), chunksize=1))
                break
            except BrokenProcessPool:
                self._pool, self.rebuilds = None, self.rebuilds + 1
        else:
            raise RuntimeError("worker pool broke three times on one batch")
        self.wall_s += time.perf_counter() - t0
        self.busy_s += sum(t for _, t in out)
        self.n += len(out)
        return np.array([v for v, _ in out], float)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None


class ReplayCache:
    """Log-likelihood batches of the stage in progress, kept in the store so an interrupted stage replays."""

    def __init__(self, store, prefix, evaluator, progress):
        self.store, self.prefix, self.ev, self.progress = store, prefix, evaluator, progress
        self.stage, self.j, self.saved = None, 0, set()
        self.hits = self.misses = self.loaded = 0

    def begin(self, stage):
        self.stage, self.j = stage, 0
        self.saved = set(self.store.names(f"{self.prefix}/s{stage:03d}"))
        self.loaded += len(self.saved)

    def __call__(self, U):
        U = np.asarray(U, float)
        fname = f"b{self.j:05d}.npz"
        rel = f"{self.prefix}/s{self.stage:03d}/{fname}"
        self.j += 1
        if fname in self.saved:
            z = np.load(io.BytesIO(self.store.read(rel)))
            if z["U"].shape == U.shape and np.array_equal(z["U"], U):
                self.hits += 1
                return z["ll"]
        ll = self.ev(U)
        buf = io.BytesIO()
        np.savez(buf, U=U, ll=ll)
        self.store.write(rel, buf.getvalue())
        self.misses += 1
        self.progress(self.stage, self.j, len(U))
        crash_after = int(os.environ.get("DK01_CRASH_AFTER_BATCHES", "0"))     # test hook: abrupt death
        if crash_after and self.misses >= crash_after:
            os._exit(137)
        return ll

    def clear(self, stage):
        self.store.delete_dir(f"{self.prefix}/s{stage:03d}")


def run_fit(spec, store, processes, log=print):
    spec = {**DEFAULTS, **spec}
    name = unit_name(spec)
    t_start = time.time()
    att_rel = f"{name}/ckpt/attempts.json"
    attempts = json.loads(store.read(att_rel)) if store.exists(att_rel) else []
    attempts.append(dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), host=socket.gethostname(),
                         vm=vm_metadata(), processes=processes, python=platform.python_version(),
                         env={k: os.environ.get(k) for k in ("GLIBC_TUNABLES",) + THREAD_VARS}))
    store.write(att_rel, json.dumps(attempts, indent=1).encode())
    if store.exists(f"{name}/result.json"):
        log(f"{name}: already finished")
        return json.loads(store.read(f"{name}/result.json"))

    ev = Evaluator(processes)
    lines = []

    def logl(m):
        stamp = time.strftime("%H:%M:%S")
        lines.append(f"{stamp} {m}")
        log(f"{stamp} {m}")
        store.write(f"{name}/log_attempt{len(attempts)}.txt", ("\n".join(lines) + "\n").encode())

    def progress(stage, batches, rows):
        store.write(f"{name}/ckpt/progress.json", json.dumps(dict(
            time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), stage=stage, batches_in_stage=batches,
            last_batch_rows=rows, model_runs_this_attempt=ev.n,
            utilisation=ev.busy_s / max(ev.wall_s * processes, 1e-9))).encode())

    cache = ReplayCache(store, f"{name}/ckpt/batches", ev, progress)

    def save_state(s):
        store.write(f"{name}/ckpt/state.pkl", pickle.dumps(s, protocol=4))
        cache.clear(cache.stage)

    st_rel = f"{name}/ckpt/state.pkl"
    state = pickle.loads(store.read(st_rel)) if store.exists(st_rel) else None
    import target as T                       # in this process too: names, bounds
    smc = TemperedSMC(cache, T.log_prior_u, T.sample_prior_u, spec["particles"], T.D,
                      rng=np.random.default_rng(unit_seed(spec)), ess_frac=spec["ess_frac"],
                      min_sweeps=spec["min_sweeps"], max_sweeps=spec["max_sweeps"], corr_target=spec["corr_target"],
                      max_stages=spec["max_stages"], log=logl, on_stage_start=cache.begin, save_state=save_state)
    logl(f"{name}: {spec['particles']} particles, {processes} processes, seed {unit_seed(spec)}, "
         + ("fresh start" if state is None else f"resuming after stage {len(state['stages'])}"))
    try:
        res = smc.run(state)
    finally:
        ev.close()
    prov_path = HERE / "bundle_provenance.json"
    summary = dict(
        unit=name, spec=spec, seed=unit_seed(spec), names=T.NAMES, lo=T.LO.tolist(), hi=T.HI.tolist(),
        converged=res["converged"], phi=res["phi"], log_evidence=res["logZ"], n_eval=res["n_eval"],
        stages=res["stages"], init=res["init"], attempts=len(attempts),
        wall_seconds_this_attempt=time.time() - t_start,
        utilisation_this_attempt=ev.busy_s / max(ev.wall_s * processes, 1e-9),
        model_runs_this_attempt=ev.n, pool_rebuilds=ev.rebuilds,
        replay=dict(batches_loaded=cache.loaded, hits=cache.hits, computed=cache.misses),
        provenance=json.loads(prov_path.read_text()) if prov_path.exists() else None)
    buf = io.BytesIO()
    np.savez(buf, u=res["u"], x=T.to_x(res["u"]), ll=res["ll"], names=np.array(T.NAMES))
    store.write(f"{name}/result.npz", buf.getvalue())
    store.write(f"{name}/result.json", json.dumps(summary, indent=1).encode())    # last: marks the fit done
    logl(f"{name}: done, {res['n_eval']} model runs, log evidence {res['logZ']:.2f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="a local folder, or az://<container>/<prefix>")
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--particles", type=int, default=DEFAULTS["particles"])
    ap.add_argument("--max-sweeps", type=int, default=DEFAULTS["max_sweeps"])
    ap.add_argument("--max-stages", type=int, default=DEFAULTS["max_stages"])
    ap.add_argument("--processes", type=int, default=os.cpu_count())
    a = ap.parse_args()
    run_fit(dict(replicate=a.replicate, particles=a.particles, max_sweeps=a.max_sweeps, max_stages=a.max_stages),
            Store(a.out), a.processes)


if __name__ == "__main__":
    main()
