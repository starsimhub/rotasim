"""Plan, submit, watch and collect dk01 SMC fits on Coiled (one fit per VM).

    uv run python launch.py plan    --run <name> [--replicates 4 --particles 1000 ...]
    uv run python launch.py bundle  --run <name> --out <dir>      # build the bundle locally only (parity checks)
    uv run python launch.py submit  --run <name> --container <c> --yes
    uv run python launch.py status  --run <name> --container <c>
    uv run python launch.py collect --run <name> --container <c>  # -> outputs/<name>/<fit>/result.{json,npz}

Run it from this folder's own uv environment: Coiled's package sync copies the environment that launches the job.

Guards (each refuses with its reason):
  - `submit` needs --yes; it prints the same plan and estimate first. `plan` launches nothing.
  - code travels as `git archive` of a whitelist (BUNDLE_PATHS) at HEAD; `submit` refuses if any of it is
    uncommitted, so the job record names the commit that ran;
  - data are not in git (MAL-ED files are gitignored and must never be committed). The bundle gets
      calibration/maled_data/ir_by_age_symp_india.csv   aggregate counts, unchanged
      calibration/maled_data/first_infection_india.csv  STRIPPED to the two columns the likelihood reads
                                                        (age_event_months, event_observed): no participant IDs,
                                                        no sex
    with SHA-256 of both the shipped and the source files recorded in bundle_provenance.json;
  - the storage account comes only from COILED_STORAGE_ACCOUNT; no keys or tokens anywhere; Coiled dashboard links
    (which carry a token) are never printed or saved.
Adapted from idm-anthropic-tb, model-ensemble/prototypes/ensemble_fitting/launch.py.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REL = "calibration/experiments_dk/dk01_india_cohort_smc_slice"
BUNDLE_PATHS = [
    f"{REL}/smc_slice.py", f"{REL}/target.py", f"{REL}/fit.py", f"{REL}/store.py", f"{REL}/task.py",
    "calibration/process_incidence_maled.py",
    "calibration/process_incidence_uk_age.py",
    "calibration/experiments/54_india_ode_approximation/ode_model.py",
    "calibration/experiments/55_india_age_structured_ode/ode_model_age.py",
    "calibration/experiments/148_india_cohort_infnum_litprior/run_one_seed_india_infnum.py",
    "calibration/experiments/148_india_cohort_infnum_litprior/cohort_india_infnum_maternal.py",
    "calibration/experiments/102_india_bangladesh_maternal_vaccine_interaction/maternal_common.py",
    # dk03: the equilibrium + closed-form model (dk02) and its target
    "calibration/experiments_dk/dk02_india_cohort_fast_likelihood/fast.py",
    "calibration/experiments_dk/dk02_india_cohort_fast_likelihood/ref.py",
    "calibration/experiments_dk/dk03_india_cohort_smc_eq/target_eq.py",
]
TARGETS = {"exp180": "calibration/experiments_dk/dk01_india_cohort_smc_slice/target.py",
           "eq": "calibration/experiments_dk/dk03_india_cohort_smc_eq/target_eq.py"}
DATA = REPO / "calibration" / "maled_data"
WORKSPACE = "idm-coiled-idmad-r2"
VCPUS = re.compile(r"Standard_[A-Z]+(\d+)")
TUNABLES = ("glibc.malloc.mmap_threshold=33554432:glibc.malloc.trim_threshold=4294967296:"
            "glibc.malloc.top_pad=268435456")
# Azure price assumptions for the estimate only (derived from the Coiled skill's TBsim table, westus2, late 2026:
# F4als_v7 on-demand ~ $0.244/h, spot ~19% of that); the billed cost is on the Coiled dashboard.
USD_PER_VCPU_HOUR = dict(on_demand=0.061, spot=0.0116)


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=True).stdout.strip()


def git_state():
    lines = git("status", "--porcelain", "--", *BUNDLE_PATHS, f"{REL}/pyproject.toml", f"{REL}/uv.lock").splitlines()
    return dict(commit=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"), dirty_paths=lines)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build_bundle(g):
    """Code from git (HEAD) + the two data files (one stripped) + provenance, as one zip in memory."""
    code = subprocess.run(["git", "-C", str(REPO), "archive", "--format=zip", "HEAD", "--", *BUNDLE_PATHS],
                          capture_output=True)
    if code.returncode:
        sys.exit("cannot build the bundle from HEAD: " + code.stderr.decode()[:400])
    ir_src = (DATA / "ir_by_age_symp_india.csv").read_bytes()
    fi_src = (DATA / "first_infection_india.csv").read_bytes()
    fi = pd.read_csv(io.BytesIO(fi_src))[["age_event_months", "event_observed"]]
    fi_ship = fi.to_csv(index=False).encode()
    prov = dict(git=g, built=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                data={"calibration/maled_data/ir_by_age_symp_india.csv": dict(sha256=sha(ir_src), stripped=False),
                      "calibration/maled_data/first_infection_india.csv": dict(
                          sha256_shipped=sha(fi_ship), sha256_source=sha(fi_src), rows=len(fi),
                          columns=list(fi.columns), stripped="participant_id and sex removed")})
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        src = zipfile.ZipFile(io.BytesIO(code.stdout))
        for n in src.namelist():
            if not n.endswith("/"):
                z.writestr(n, src.read(n))
        z.writestr("calibration/maled_data/ir_by_age_symp_india.csv", ir_src)
        z.writestr("calibration/maled_data/first_infection_india.csv", fi_ship)
        z.writestr(f"{REL}/bundle_provenance.json", json.dumps(prov, indent=1))
    blob = out.getvalue()
    names = sorted(n for n in zipfile.ZipFile(io.BytesIO(blob)).namelist() if not n.endswith("/"))
    return blob, dict(sha256=sha(blob), bytes=len(blob), files=names, data=prov["data"])


def units_of(a):
    reps = [int(r) for r in a.only.split(",")] if a.only else range(a.replicates)
    u = [dict(replicate=r, particles=a.particles, max_sweeps=a.max_sweeps) for r in reps]
    if a.target != "exp180":                 # dk01 unit names stay as they were
        for d in u:
            d["target"] = TARGETS[a.target]
    return u


def hours(text):
    n, unit = re.fullmatch(r"\s*([\d.]+)\s*(h|hours?|m|min|minutes?)\s*", text).groups()
    return float(n) / (1 if unit.startswith("h") else 60)


def plan(a, units):
    m = VCPUS.match(a.vm_type)
    if not m:
        sys.exit(f"cannot read the virtual CPU count from {a.vm_type!r}")
    vcpus = int(m.group(1))
    procs = a.processes or vcpus
    evals = a.particles / a.feasible_frac + a.stages * a.particles * a.max_sweeps * a.evals_per_update
    h_fit = evals * a.sec_per_eval / (procs * a.utilisation) / 3600 + 0.1      # + ~6 min start-up
    cap_h = hours(a.job_timeout)
    print(f"run {a.run}: {len(units)} fits, one per VM, {a.vm_type} ({vcpus} vCPU, {procs} processes), "
          f"policy {a.spot_policy}, up to {a.max_retries} restarts per fit, job timeout {a.job_timeout}")
    for i, u in enumerate(units):
        print(f"  task {i:2d}  replicate {u['replicate']}  {u['particles']} particles  {u['max_sweeps']} sweeps/stage  "
              f"target {u.get('target', TARGETS['exp180'])}")
    print(f"estimate per fit: ~{evals / 1e3:.0f}k model runs ({a.stages} stages assumed), {a.sec_per_eval} s each, "
          f"{a.utilisation:.0%} core use -> ~{h_fit:.1f} h")
    credits = len(units) * vcpus * h_fit
    print(f"estimate, all fits: ~{credits:.0f} Coiled credits; Azure ~${len(units) * vcpus * h_fit * USD_PER_VCPU_HOUR['spot']:.0f} "
          f"on spot (~${len(units) * vcpus * h_fit * USD_PER_VCPU_HOUR['on_demand']:.0f} if on-demand), plus a small "
          f"scheduler VM")
    print(f"cap if every fit runs to the timeout: {len(units) * vcpus * cap_h:.0f} credits, "
          f"Azure <= ${len(units) * vcpus * cap_h * USD_PER_VCPU_HOUR['on_demand']:.0f} (all on-demand)")
    return vcpus


def store_for(a, kind):
    sys.path.insert(0, str(HERE))
    from store import Store
    if not a.container:
        sys.exit("--container is required (the account comes from COILED_STORAGE_ACCOUNT)")
    return Store(f"az://{a.container}/{kind}/{a.run}")


def bundle_local(a, units):
    blob, info = build_bundle(git_state())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(blob)).extractall(out)
    print(f"bundle ({info['bytes'] / 1e3:.0f} kB, {len(info['files'])} files) extracted to {out}")


def submit(a, units):
    g = git_state()
    if g["dirty_paths"]:
        sys.exit("uncommitted changes in what would run; commit first:\n  " + "\n  ".join(g["dirty_paths"]))
    blob, bundle = build_bundle(g)
    vcpus = plan(a, units)
    if not a.yes:
        sys.exit("nothing submitted: add --yes once the plan and the estimate above have been agreed")
    inputs = store_for(a, "inputs")
    inputs.write("bundle.zip", blob)
    inputs.write("units.json", json.dumps(units, indent=1).encode())
    coiled = Path(sys.executable).parent / "coiled"
    cmd = [str(coiled), "batch", "run", "--workspace", WORKSPACE, "--name", f"rotasim-{a.run}-{g['commit'][:7]}",
           "--vm-type", a.vm_type, "--ntasks", str(len(units)), "--max-workers", str(len(units)),
           "--no-task-on-scheduler", "--spot-policy", a.spot_policy, "--max-retries", str(a.max_retries),
           "--job-timeout", a.job_timeout, "--no-implicit-file-upload",
           "--tag", "project=rotasim-smc-slice", "--tag", f"run={a.run}",
           "--env", f"COILED_STORAGE_ACCOUNT={os.environ['COILED_STORAGE_ACCOUNT']}",
           "--env", f"EXP_CONTAINER={a.container}", "--env", f"EXP_RUN={a.run}",
           "--env", f"PROCESSES={a.processes or vcpus}", "--env", f"GLIBC_TUNABLES={TUNABLES}",
           "python", "task.py"]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    cluster = re.search(r"Cluster ID:\s*(\d+)", out.stdout + out.stderr)
    record = dict(submitted=time.strftime("%Y-%m-%dT%H:%M:%S%z"), run=a.run, git=g, bundle=bundle, units=units,
                  vm_type=a.vm_type, spot_policy=a.spot_policy, job_timeout=a.job_timeout, max_retries=a.max_retries,
                  cluster_id=cluster.group(1) if cluster else None, returncode=out.returncode,
                  command=[("COILED_STORAGE_ACCOUNT=<from env>" if c.startswith("COILED_STORAGE_ACCOUNT=")
                            else c.replace(str(Path.home()), "~")) for c in cmd])
    out_dir = HERE / "outputs" / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "jobs.jsonl", "a") as fh:
        fh.write(json.dumps(record) + "\n")
    if out.returncode or not cluster:
        safe = [ln for ln in (out.stdout + out.stderr).splitlines() if "http" not in ln.lower()]
        sys.exit("coiled batch run did not report a cluster:\n  " + "\n  ".join(safe[-15:]))
    print(f"submitted: cluster {record['cluster_id']}; the laptop can be closed. Watch with: launch.py status")


def status(a, units):
    import pickle
    sys.path.insert(0, str(HERE))
    import fit
    out = store_for(a, "outputs")
    for i, u in enumerate(units):
        name = fit.unit_name(u)
        tries = len(json.loads(out.read(f"{name}/ckpt/attempts.json"))) if out.exists(f"{name}/ckpt/attempts.json") else 0
        crashes = [n for n in out.names(f"{name}/ckpt") if n.startswith("crash_")]
        if out.exists(f"{name}/result.json"):
            r = json.loads(out.read(f"{name}/result.json"))
            state = f"done: {len(r['stages'])} stages, {r['n_eval']} model runs, log evidence {r['log_evidence']:.2f}"
        elif out.exists(f"{name}/ckpt/state.pkl"):
            s = pickle.loads(out.read(f"{name}/ckpt/state.pkl"))
            state = f"after stage {len(s['stages'])}: phi {s['phi']:.4g}, {s['n_eval']} model runs"
        else:
            state = "not started" if not tries else "starting"
        if not state.startswith("done") and out.exists(f"{name}/ckpt/progress.json"):
            g = json.loads(out.read(f"{name}/ckpt/progress.json"))
            state += (f"; stage {g['stage']} under way: {g['batches_in_stage']} batches, last at {g['time']}, "
                      f"core use {g['utilisation']:.0%}")
        print(f"  task {i:2d}  {name:18s} starts {tries}  crashes {len(crashes)}  {state}")


def collect(a, units):
    sys.path.insert(0, str(HERE))
    import fit
    out = store_for(a, "outputs")
    missing = []
    for u in units:
        name = fit.unit_name(u)
        if not out.exists(f"{name}/result.json"):
            missing.append(name)
            continue
        dest = HERE / "outputs" / a.run / name
        dest.mkdir(parents=True, exist_ok=True)
        for f in out.names(name):
            if f.startswith("log_attempt"):
                (dest / f).write_bytes(out.read(f"{name}/{f}"))
        (dest / "attempts.json").write_bytes(out.read(f"{name}/ckpt/attempts.json"))
        (dest / "result.npz").write_bytes(out.read(f"{name}/result.npz"))
        (dest / "result.json").write_bytes(out.read(f"{name}/result.json"))
    print(f"collected {len(units) - len(missing)} of {len(units)} fits into outputs/{a.run}/")
    if missing:
        sys.exit("not finished:\n  " + "\n  ".join(missing))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "bundle", "submit", "status", "collect"])
    ap.add_argument("--run", required=True, help="short name for this set of fits; also its folder in blob storage")
    ap.add_argument("--target", default="exp180", choices=sorted(TARGETS), help="exp180 (dk01) or eq (dk03)")
    ap.add_argument("--replicates", type=int, default=4)
    ap.add_argument("--only", default="", help="comma-separated replicates, e.g. 2: rerun just those fits")
    ap.add_argument("--particles", type=int, default=1000)
    ap.add_argument("--max-sweeps", type=int, default=12)
    ap.add_argument("--container", default=os.environ.get("EXP_CONTAINER", ""))
    ap.add_argument("--out", default="", help="for `bundle`: folder to extract the bundle into")
    ap.add_argument("--vm-type", default="Standard_F32als_v7")
    ap.add_argument("--processes", type=int, default=0, help="worker processes per VM; default: its vCPUs")
    ap.add_argument("--spot-policy", default="spot_with_fallback", choices=["spot", "spot_with_fallback", "on-demand"])
    ap.add_argument("--max-retries", type=int, default=8)
    ap.add_argument("--job-timeout", default="12 hours")
    # estimate inputs (measured in the smoke runs; see README)
    ap.add_argument("--stages", type=int, default=12)
    ap.add_argument("--sec-per-eval", type=float, default=1.2)
    ap.add_argument("--evals-per-update", type=float, default=4.0)
    ap.add_argument("--feasible-frac", type=float, default=0.77)
    ap.add_argument("--utilisation", type=float, default=0.8)
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", a.run):
        sys.exit("--run: lowercase letters, digits and hyphens only")
    units = units_of(a)
    {"plan": lambda: plan(a, units), "bundle": lambda: bundle_local(a, units), "submit": lambda: submit(a, units),
     "status": lambda: status(a, units), "collect": lambda: collect(a, units)}[a.stage]()


if __name__ == "__main__":
    main()
