"""What one Coiled VM runs: one SMC fit, picked by its task number.

`launch.py submit` starts one task per fit; Coiled sets COILED_ARRAY_TASK_ID. This script
  1. downloads the code-and-data bundle and the list of fits from blob storage (uploaded by launch.py);
  2. runs, or resumes, fit number COILED_ARRAY_TASK_ID (fit.run_fit), keeping checkpoints and the result in blob
     storage under outputs/<run>/<fit>/.
If Azure takes a spot VM back, Coiled restarts the task on another VM (--max-retries) and step 2 resumes from the
checkpoints. Nothing is kept on the VM.

The fit runs in a child process. If the child ends badly (error, or killed by the kernel), this script writes its exit
code and the end of its error output to outputs/<run>/<fit>/ckpt/crash_<time>.txt, then exits with the same code so
Coiled restarts the task (a fit that keeps dying otherwise leaves no logs: TB prototype, 2026-12-09).

Settings arrive as environment variables from launch.py: COILED_STORAGE_ACCOUNT, EXP_CONTAINER, EXP_RUN, PROCESSES.
Adapted from idm-anthropic-tb, model-ensemble/prototypes/ensemble_fitting/task.py.
"""
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REL = os.environ["EXP_REL"]   # the experiment folder inside the bundle, set by launch.py (works in any copy)


def main():
    task = int(os.environ["COILED_ARRAY_TASK_ID"])
    container, run = os.environ["EXP_CONTAINER"], os.environ["EXP_RUN"]
    import adlfs
    from azure.identity import DefaultAzureCredential       # the VM's managed identity: no keys anywhere
    fs = adlfs.AzureBlobFileSystem(account_name=os.environ["COILED_STORAGE_ACCOUNT"],
                                   credential=DefaultAzureCredential())
    root = Path.cwd() / "bundle"
    if not (root / REL / "fit.py").exists():
        zipfile.ZipFile(io.BytesIO(fs.cat_file(f"{container}/inputs/{run}/bundle.zip"))).extractall(root)
    units = json.loads(fs.cat_file(f"{container}/inputs/{run}/units.json"))
    sys.path.insert(0, str(root / REL))
    import fit                                              # from the bundle, as are store and target
    from store import Store
    name = fit.unit_name(units[task])
    if "--child" in sys.argv:
        processes = int(os.environ.get("PROCESSES") or os.cpu_count())
        fit.run_fit(units[task], Store(f"az://{container}/outputs/{run}"), processes,
                    log=lambda m: print(m, flush=True))
        return
    err = Path.cwd() / "child_stderr.txt"
    with open(err, "wb") as f:
        code = subprocess.run([sys.executable, "-X", "faulthandler", __file__, "--child"], stderr=f).returncode
    tail = err.read_bytes()[-20000:]
    sys.stderr.write(tail.decode(errors="replace"))
    if code != 0:
        note = f"exit code {code}" + (f" (killed by signal {-code})" if code < 0 else "") + "\n"
        try:
            note += "kernel log, last lines:\n" + subprocess.run("dmesg | tail -15", shell=True, capture_output=True,
                                                                 text=True, timeout=20).stdout + "\n"
        except Exception as e:
            note += f"kernel log not readable: {e}\n"
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        fs.pipe_file(f"{container}/outputs/{run}/{name}/ckpt/crash_{stamp}.txt", note.encode() + tail)
    sys.exit(code)


if __name__ == "__main__":
    main()
