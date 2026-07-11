"""Shared setup for all reproduction drivers.

Every driver imports this first. It sets the OpenMP guard, puts src/ on the
path, and defines the repo-relative paths to seqbanks and output dirs.
"""
import os
# OpenMP guard — must run before numpy/sklearn import on some conda builds.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_AFFINITY", "disabled")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_PROC_BIND", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
DATA = os.path.join(ROOT, "data")
SEQ = os.path.join(DATA, "seqbanks")           # shipped preprocessed sequences
RESULTS = os.path.join(ROOT, "results_repro")  # drivers write here (not over ours)
sys.path.insert(0, SRC)
os.makedirs(RESULTS, exist_ok=True)

# clean pipeline + baselines API (no absolute paths, no inlined code)
from pipeline import ProposedModel, HybridProposed          # noqa: E402
from baselines import TFOCSVM, TFIsolationForest             # noqa: E402
from experiment import prep, rms_normalize, choose_threshold, evaluate  # noqa: E402


def load_seqbank(name):
    """Load a shipped seqbank; fall back to data/ root if not under seqbanks/."""
    for cand in (os.path.join(SEQ, name), os.path.join(DATA, name)):
        if os.path.exists(cand):
            return np.load(cand)
    raise FileNotFoundError(
        f"{name} not found. Run scripts/build_seqbanks.py after downloading "
        f"raw data, or unzip the shipped data/seqbanks/ bundle.")


def check(label, got, expected, tol=0.03):
    ok = abs(got - expected) <= tol
    flag = "OK " if ok else "XX "
    print(f"  [{flag}] {label}: got {got:.3f}  (paper {expected:.3f})")
    return ok
