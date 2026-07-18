#!/usr/bin/env python3
"""
Family-level energy-blindness experiment (Figure 2 of the manuscript).

Demonstrates that the energy blind spot is a property of the whole
amplitude-normalized spectral-histogram FAMILY, not one architecture:
L1 (as in the studied detector), L2, and L_inf normalizers all score
ROC-AUC = 0.500 under an exact pure-energy fault, while an un-normalized
log-band-energy channel scores 1.000. On the orthogonal pure-shape axis
all four score 1.00.

Reproduces family_experiment.json. Deterministic (fixed seeds).
Requires: numpy, scikit-learn.
"""
import json
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
fs, n = 12000, 512
freqs = np.fft.rfftfreq(n, 1 / fs)

def make_normal(n_seq=150, seed=0):
    """Synthetic 'normal' vibration: three tonal components + light noise."""
    r = np.random.default_rng(seed)
    t = np.arange(n) / fs
    sigs = []
    for _ in range(n_seq):
        x = sum(a * np.sin(2 * np.pi * f0 * t + r.uniform(0, 2 * np.pi))
                for f0, a in [(1500, 1.0), (3000, 0.5), (4500, 0.25)])
        x = x + 0.05 * r.standard_normal(n)
        sigs.append(x)
    return np.array(sigs)

def amp_spec(sigs):
    return np.abs(np.fft.rfft(sigs, axis=1))

def clipbin(spec, lo, hi, K):
    m = (freqs >= lo) & (freqs < hi)
    band = spec[:, m]
    idx = np.array_split(np.arange(band.shape[1]), K)
    return np.stack([band[:, ii].sum(1) for ii in idx], axis=1)

def normalize(b, kind):
    if kind == "L1":   return b / (np.abs(b).sum(1, keepdims=True) + 1e-12)
    if kind == "L2":   return b / (np.sqrt((b ** 2).sum(1, keepdims=True)) + 1e-12)
    if kind == "Linf": return b / (np.abs(b).max(1, keepdims=True) + 1e-12)
    if kind == "raw-energy": return np.log(b + 1e-9)   # un-normalized repair channel
    raise ValueError(kind)

# Ensemble of D random frequency-clipped sub-bands (mirrors the studied detector).
D = 12
_b = [(rng.uniform(0, 3000), rng.integers(4, 10)) for _ in range(D)]
BANDS = [(lo, lo + rng.uniform(2000, 5000), K) for (lo, K) in _b]

def embed(sigs, kind):
    spec = amp_spec(sigs)
    return np.hstack([normalize(clipbin(spec, lo, hi, K), kind) for (lo, hi, K) in BANDS])

def auc_exact(kind, energy_gain, shape_delta, seed=1):
    """Prop-2 EXACT condition: fault = sqrt(gain) * (normal [+ energy-compensated shape bump])."""
    normal = make_normal(150, seed)
    t = np.arange(n) / fs
    base = normal.copy()
    if shape_delta > 0:                      # pure-shape: add bump, then renormalize power per sequence
        bump = shape_delta * np.sin(2 * np.pi * 3500 * t)[None, :]
        base = normal + bump
        base = base * np.sqrt((normal ** 2).sum(1, keepdims=True)
                              / ((base ** 2).sum(1, keepdims=True)))
    fault = base * np.sqrt(energy_gain)      # pure-energy: exact power scaling
    oc = OneClassSVM(kernel="rbf", nu=0.1, gamma="scale").fit(embed(normal, kind))
    sn = -oc.decision_function(embed(normal, kind))
    sf = -oc.decision_function(embed(fault, kind))
    y = np.r_[np.zeros(len(sn)), np.ones(len(sf))]
    return roc_auc_score(y, np.r_[sn, sf])

if __name__ == "__main__":
    gains = [0.25, 0.5, 2.0, 4.0]
    shapes = [0.1, 0.3, 0.6]
    kinds = ["L1", "L2", "Linf", "raw-energy"]
    energy = {k: [auc_exact(k, g, 0.0) for g in gains] for k in kinds}
    shape  = {k: [auc_exact(k, 1.0, s) for s in shapes] for k in kinds}

    print("PURE-ENERGY axis (shape=0), AUC per normalizer:")
    for k in kinds:
        print(f"  {k:<11}" + "  ".join(f"{a:.4f}" for a in energy[k]))
    print("PURE-SHAPE axis (energy-compensated), AUC per normalizer:")
    for k in kinds:
        print(f"  {k:<11}" + "  ".join(f"{a:.3f}" for a in shape[k]))

    json.dump({"gains": gains, "shapes": shapes, "energy": energy, "shape": shape},
              open("family_experiment.json", "w"), indent=1)

    # --- self-checks against the paper (Corollary 1 / Fig. 2) ---
    def chk(name, cond):
        print(f"[OK ] {name}" if cond else f"[XX ] {name}")
    for k in ["L1", "L2", "Linf"]:
        chk(f"{k} energy-blind (AUC=0.50 +/-0.01 all gains)",
            all(abs(a - 0.5) < 0.01 for a in energy[k]))
    chk("un-normalized channel energy-sensitive (AUC=1.00)",
        all(a > 0.99 for a in energy["raw-energy"]))
    chk("all front ends shape-sensitive (AUC=1.00)",
        all(a > 0.99 for k in kinds for a in shape[k]))
    print("wrote family_experiment.json")
