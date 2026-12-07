"""Run provenance and the results/*.json writer (PLAN.md rule 3)."""
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pennylane as qml  # hard import: a missing PennyLane must fail the run
import sklearn
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("HQCNN_OUT", ROOT))  # run_all.ps1 points this at rerun/ so a rerun never touches results/
RESULTS, FIGURES = OUT / "results", OUT / "figures"


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def run_info():
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", ".", ":!results")),  # new result files are not code changes
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "pennylane": qml.__version__,
            "sklearn": sklearn.__version__,
        },
    }


def save(name, config, metrics, seed=None):
    """Write results/<name>.json and return its path. Refuses to overwrite an existing file."""
    path = RESULTS / f"{name}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; results are never overwritten, pick a new name")
    rec = {"name": name, "timestamp": datetime.now(timezone.utc).isoformat(), **run_info(),
           "seed": seed, "config": config, "metrics": metrics}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2))
    return path
