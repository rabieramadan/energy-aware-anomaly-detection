#!/usr/bin/env python3
"""Energy x shape 2D fault-plane transition map (manuscript Fig. 5).

Detection ROC-AUC over a grid of power gain x spectral-shape deviation for the
L1 detector vs the hybrid. Shows the L1 blind STRIPE along the pure-energy row
(delta=0) at every gain, and the hybrid filling it. Reproduces exp_2dmap.json.

Self-contained (synthesizes its own signals); deterministic (fixed seeds).
Reproduces exp_2dmap.json. Requires: numpy, scikit-learn.
"""
import json
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

fs, n = 12000, 512
freqs = np.fft.rfftfreq(n, 1 / fs)
rng = np.random.default_rng(0)

def make_normal(n_seq=150, seed=0):
    r = np.random.default_rng(seed); t = np.arange(n) / fs; sigs = []
    for _ in range(n_seq):
        x = sum(a * np.sin(2 * np.pi * f0 * t + r.uniform(0, 2 * np.pi))
                for f0, a in [(1500, 1.0), (3000, 0.5), (4500, 0.25)])
        x = x + 0.05 * r.standard_normal(n); sigs.append(x)
    return np.array(sigs)

def amp_spec(s): return np.abs(np.fft.rfft(s, axis=1))

def clipbin(spec, lo, hi, K):
    m = (freqs >= lo) & (freqs < hi); band = spec[:, m]
    idx = np.array_split(np.arange(band.shape[1]), K)
    return np.stack([band[:, ii].sum(1) for ii in idx], axis=1)

_D = 12
_bands_raw = [(rng.uniform(0, 3000), rng.integers(4, 10)) for _ in range(_D)]
BANDS = [(lo, lo + rng.uniform(2000, 5000), K) for (lo, K) in _bands_raw]

def hist_embed(sigs):
    spec = amp_spec(sigs)
    return np.hstack([(b := clipbin(spec, lo, hi, K)) / (b.sum(1, keepdims=True) + 1e-12)
                      for (lo, hi, K) in BANDS])

def logband_energy(sigs, B=4):
    spec = amp_spec(sigs); edges = np.linspace(0, fs / 2, B + 1); out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (freqs >= lo) & (freqs < hi); out.append(np.log((spec[:, m] ** 2).sum(1) + 1e-9))
    return np.column_stack(out + [np.log((spec ** 2).sum(1) + 1e-9)])

def make_fault(seed, gain, delta, n_seq=150):
    normal = make_normal(n_seq, seed); t = np.arange(n) / fs; base = normal.copy()
    if delta > 0:
        base = normal + delta * np.sin(2 * np.pi * 3500 * t)[None, :]
    base = base * np.sqrt((normal ** 2).sum(1, keepdims=True) / ((base ** 2).sum(1, keepdims=True)))
    return base * np.sqrt(gain)

def auc_for(kind, gain, delta, seed=1):
    normal = make_normal(150, seed)
    if kind == "L1":
        emb = hist_embed
    else:
        sc = StandardScaler().fit(logband_energy(normal))
        emb = lambda s: np.hstack([hist_embed(s), sc.transform(logband_energy(s))])
    oc = OneClassSVM(kernel="rbf", nu=0.1, gamma="scale").fit(emb(normal))
    sn = -oc.decision_function(emb(normal)); sf = -oc.decision_function(emb(make_fault(seed, gain, delta)))
    return roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(len(sf))], np.r_[sn, sf])

if __name__ == "__main__":
    gains = [0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0]; deltas = [0.0, 0.05, 0.1, 0.2, 0.4]
    L1 = [[auc_for("L1", g, d) for g in gains] for d in deltas]
    HY = [[auc_for("hybrid", g, d) for g in gains] for d in deltas]
    json.dump({"gains": gains, "deltas": deltas, "L1": L1, "hybrid": HY}, open("exp_2dmap.json", "w"), indent=1)
    def chk(name, cond): print(f"[OK ] {name}" if cond else f"[XX ] {name}")
    chk("L1 blind along entire delta=0 row", all(abs(a - 0.5) < 0.02 for a in L1[0]))
    chk("L1 detects all shape faults (delta>0)", all(a > 0.98 for row in L1[1:] for a in row))
    chk("hybrid fills blind stripe except no-fault origin",
        all(a > 0.98 for j, a in enumerate(HY[0]) if gains[j] != 1.0))
    print("wrote exp_2dmap.json")
