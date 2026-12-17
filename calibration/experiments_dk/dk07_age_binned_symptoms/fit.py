"""Run, or resume, one tempered-SMC (ensemble slice) fit of the exp180 target, on the laptop or a Coiled VM.

    python fit.py --out outputs/local/smoke --particles 32 --max-sweeps 2 --max-stages 2 --processes 8

What survives losing the machine (the design of the TB prototype's fit_unit.py):
  1. the sampler's whole state, written to the store after the initial draw and after every stage;
  2. every batch of log-likelihoods of the stage in progress, written as it is computed (with a SHA-256 of
     the batch's inputs, so a replay is checked point for point without storing the inputs).
A restarted fit loads (1) and repeats the interrupted stage with the same random stream. It asks for the same
batches in the same order, finds them in (2) (checked point for point), and reaches the point of interruption
without running the model again. The stage's batches are deleted once its checkpoint is safe.

The seed comes from the fit's identity (replicate), never from the machine.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import pickle
import platform
import socket
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TARGET_DEFAULT = str((HERE / "target.py").relative_to(REPO))   # this experiment's own target (works in any copy)
sys.path.insert(0, str(HERE))
from smc_slice import TemperedSMC  # noqa: E402
from store import Store, vm_metadata  # noqa: E402

DEFAULTS = dict(replicate=0, particles=1000, ess_frac=0.5, min_sweeps=2, max_sweeps=12, corr_target=0.1,
                max_stages=200, target=TARGET_DEFAULT)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS")


def unit_name(spec):
    s = {**DEFAULTS, **spec}
    tag = "" if s["target"] == TARGET_DEFAULT else "_" + Path(s["target"]).stem
    return f"r{s['replicate']:02d}_n{s['particles']}_s{s['max_sweeps']}{tag}"


def load_target(rel):
    """Import a target module (NAMES, D, LO, HI, to_x, loglik_u, log_prior_u, sample_prior_u) by repo-relative path."""
    import importlib.util
    path = REPO / rel
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f"target_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unit_seed(spec):
    return [20261216, int({**DEFAULTS, **spec}["replicate"])]


# -- worker processes -----------------------------------------------------------------------------------------
_T = None


def _init_worker(target_rel=TARGET_DEFAULT):
    for v in THREAD_VARS:
        os.environ[v] = "1"
    global _T
    _T = load_target(target_rel)             # loads the model once per process


def _one(u):
    t = time.perf_counter()
    v = _T.loglik_u(u)
    return v, time.perf_counter() - t


def _many(us):
    return [_one(u) for u in us]


class PoolStalled(RuntimeError):
    pass


class Evaluator:
    """Log-likelihoods for a batch of unit-box points across spawned worker processes.

    The pool is retired whole, between batches, once each process has run about max_tasks points, so any
    per-solve memory growth cannot accumulate. (Not max_tasks_per_child: on Python 3.13.3 ProcessPoolExecutor
    deadlocks while replacing retired workers. dk01-n1000's four fits all hung at 64 x 400 runs.)
    A watchdog terminates the pool and retries the batch if no chunk finishes within stall_s seconds."""

    def __init__(self, processes, max_tasks=400, target_rel=TARGET_DEFAULT, chunk_per_proc=0, stall_s=600.0):
        self.processes, self.max_tasks, self.target_rel = processes, max_tasks, target_rel
        self.chunk_per_proc = chunk_per_proc   # 0: one point per task (slow models); k: ~k chunks per process
        self.stall_s = stall_s
        self._pool = None
        self._pool_runs = 0
        self.busy_s = self.wall_s = 0.0
        self.n = self.rebuilds = self.recycles = self.stalls = 0

    def _get(self):
        if self._pool is not None and self._pool_runs >= self.max_tasks * self.processes:
            self.close()
            self.recycles += 1
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self.processes, mp_context=mp.get_context("spawn"),
                                             initializer=_init_worker, initargs=(self.target_rel,))
            self._pool_runs = 0
        return self._pool

    def _kill(self):
        pool, self._pool = self._pool, None
        if pool is None:
            return
        for proc in list((getattr(pool, "_processes", None) or {}).values()):
            try:
                proc.terminate()
            except Exception:
                pass
        pool.shutdown(wait=False, cancel_futures=True)

    def _map(self, pts, cs):
        pool = self._get()
        futs = [pool.submit(_many, pts[i:i + cs]) for i in range(0, len(pts), cs)]
        pending = set(futs)
        while pending:
            done, pending = wait(pending, timeout=self.stall_s, return_when=FIRST_COMPLETED)
            if not done:
                raise PoolStalled(f"no chunk finished in {self.stall_s:.0f} s")
        return [r for f in futs for r in f.result()]

    def __call__(self, U):
        t0 = time.perf_counter()
        pts = list(np.asarray(U, float))
        cs = 1 if not self.chunk_per_proc else max(1, -(-len(pts) // (self.processes * self.chunk_per_proc)))
        for attempt in range(3):
            try:
                out = self._map(pts, cs)
                break
            except BrokenProcessPool:
                self._kill()
                self.rebuilds += 1
            except PoolStalled:
                self._kill()
                self.stalls += 1
        else:
            raise RuntimeError("worker pool broke or stalled three times on one batch")
        self._pool_runs += len(pts)
        self.wall_s += time.perf_counter() - t0
        self.busy_s += sum(t for _, t in out)
        self.n += len(out)
        return np.array([v for v, _ in out], float)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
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
        h = np.frombuffer(hashlib.sha256(np.ascontiguousarray(U).tobytes() + str(U.shape).encode()).digest(), np.uint8)
        if fname in self.saved:
            z = np.load(io.BytesIO(self.store.read(rel)))
            if np.array_equal(z["h"], h):            # same inputs, point for point (SHA-256 of the batch)
                self.hits += 1
                return z["ll"]
        ll = self.ev(U)
        buf = io.BytesIO()
        np.savez(buf, h=h, ll=ll)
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

    T = load_target(spec["target"])          # in this process too: names, bounds
    fast = "dk01_india_cohort_smc_slice/target.py" not in spec["target"]
    ev = Evaluator(processes, max_tasks=(20000 if fast else 400), target_rel=spec["target"],
                   chunk_per_proc=(4 if fast else 0))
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
        model_runs_this_attempt=ev.n, pool_rebuilds=ev.rebuilds, pool_recycles=ev.recycles,
        pool_stalls=ev.stalls,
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
    ap.add_argument("--target", default=TARGET_DEFAULT, help="repo-relative path of the target module")
    a = ap.parse_args()
    run_fit(dict(replicate=a.replicate, particles=a.particles, max_sweeps=a.max_sweeps, max_stages=a.max_stages,
                 target=a.target), Store(a.out), a.processes)


if __name__ == "__main__":
    main()
