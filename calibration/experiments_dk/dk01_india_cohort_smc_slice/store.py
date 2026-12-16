"""Where a fit keeps checkpoints and results: a local folder, or Azure blob storage.

Adapted from the TB ensemble-fitting prototype (idm-anthropic-tb, model-ensemble/prototypes/ensemble_fitting/store.py).

    Store("/some/folder")                 local folder: tests and laptop runs
    Store("az://<container>/<prefix>")    Azure blob storage: Coiled runs

The storage account name comes from the environment variable COILED_STORAGE_ACCOUNT and nowhere else (all
projects' Coiled workers share one identity, so a typed name could write into another project's account). No keys,
SAS tokens or connection strings: a Coiled VM signs in with its managed identity, the laptop with `az login`.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

IMDS = "http://169.254.169.254/metadata/instance/compute?api-version=2021-02-01"


def vm_metadata():
    """Azure instance metadata (VM size, Spot or Regular, region). Empty when not on an Azure VM."""
    try:
        req = urllib.request.Request(IMDS, headers={"Metadata": "true"})
        d = json.load(urllib.request.urlopen(req, timeout=3))
        return {k: d.get(k) for k in ("vmSize", "priority", "location", "zone")}
    except Exception:
        return {}


class Store:
    def __init__(self, root):
        self.root = str(root).rstrip("/")
        self.blob = self.root.startswith("az://")
        if self.blob:
            import adlfs
            from azure.identity import AzureCliCredential, DefaultAzureCredential
            account = os.environ.get("COILED_STORAGE_ACCOUNT") or sys.exit(
                "COILED_STORAGE_ACCOUNT is not set: the storage account name comes from the environment only")
            cred = DefaultAzureCredential() if vm_metadata() else AzureCliCredential(process_timeout=60)
            self.fs = adlfs.AzureBlobFileSystem(account_name=account, credential=cred)
            self.base = self.root[len("az://"):]
        else:
            self.base = self.root
            Path(self.base).mkdir(parents=True, exist_ok=True)

    def _p(self, rel):
        return f"{self.base}/{rel}"

    def exists(self, rel):
        return self.fs.exists(self._p(rel)) if self.blob else Path(self._p(rel)).exists()

    def read(self, rel):
        return self.fs.cat_file(self._p(rel)) if self.blob else Path(self._p(rel)).read_bytes()

    def write(self, rel, data: bytes):
        """Whole-object write; a local file is written beside its name and renamed, so readers never see half."""
        if self.blob:
            self.fs.pipe_file(self._p(rel), data)
            return
        p = Path(self._p(rel))
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)

    def names(self, rel):
        if self.blob:
            if not self.fs.exists(self._p(rel)):
                return []
            return sorted(p.rsplit("/", 1)[-1] for p in self.fs.ls(self._p(rel), detail=False))
        p = Path(self._p(rel))
        return sorted(q.name for q in p.iterdir() if q.is_file() and not q.name.endswith(".tmp")) if p.is_dir() else []

    def delete(self, rel):
        if self.blob:
            if self.fs.exists(self._p(rel)):
                self.fs.rm_file(self._p(rel))
        else:
            Path(self._p(rel)).unlink(missing_ok=True)

    def delete_dir(self, rel):
        for n in self.names(rel):
            self.delete(f"{rel}/{n}")
