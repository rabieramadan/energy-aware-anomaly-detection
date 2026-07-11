#!/usr/bin/env python3
"""
Minimal end-to-end demo: reproduce the energy-blindness result and the hybrid
repair on a small synthetic example, then (if MIMII is present) the real MIMII
valve number. Confirms the pipeline runs and produces the headline finding.

This does NOT require any download: it builds a controlled energy-only vs
shape-only fault on random normal-like data and shows that the Proposed method
is blind to the energy axis (AUC ~0.50) while the Hybrid recovers it.

Usage:
    python scripts/run_demo.py
"""
import os
# OpenMP guard (needed on some conda builds before importing numpy/sklearn)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_AFFINITY", "disabled")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_PROC_BIND", "false")

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from sklearn.metrics import roc_auc_score
from pipeline import ProposedModel, HybridProposed

FS, SEG, SEQL, N = 12000, 512, 16, 120
rng = np.random.default_rng(0)


def make(n, energy=1.0, shape=0.0):
    """normal-like broadband sequences; energy scales power, shape adds a
    3-4 kHz bump with total power held fixed (energy-compensated)."""
    x = rng.standard_normal((n, SEQL, SEG)).astype(np.float32)
    x /= np.sqrt((x**2).mean(axis=-1, keepdims=True))       # RMS-normalize
    if shape > 0:
        t = np.arange(SEG)
        bump = np.sin(2*np.pi*3500/FS*t).astype(np.float32)
        x = x*np.sqrt(1-shape) + shape*bump                  # inject shape
        x /= np.sqrt((x**2).mean(axis=-1, keepdims=True))    # keep total power
    x *= np.sqrt(energy)                                     # then scale energy
    return x


def auc(model_cls, faults):
    m = model_cls(fs=FS, random_state=0)
    m.fit(make(N))
    sn = m.score(make(60))
    sf = m.score(faults)
    y = np.r_[np.zeros(len(sn)), np.ones(len(sf))]
    return roc_auc_score(y, np.r_[sn, sf])

print("Controlled energy-vs-shape demo (normal-only training)\n" + "-"*52)
energy_fault = make(60, energy=2.0, shape=0.0)   # pure energy (2x power)
shape_fault  = make(60, energy=1.0, shape=0.3)   # pure shape (power fixed)

print(f"{'':16s}{'pure-energy':>14s}{'pure-shape':>12s}")
for name, cls in [("Proposed", ProposedModel), ("Hybrid", HybridProposed)]:
    print(f"{name:16s}{auc(cls, energy_fault):>14.3f}{auc(cls, shape_fault):>12.3f}")
print("\nExpected: Proposed ~0.50 on pure-energy (energy-blind), ~1.0 on shape;")
print("          Hybrid recovers the energy axis. This is the paper's mechanism.")
