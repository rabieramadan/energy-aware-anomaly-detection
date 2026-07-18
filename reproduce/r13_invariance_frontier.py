#!/usr/bin/env python3
"""Invariance-sensitivity tunable frontier (manuscript Fig. 6).

Sweeps an energy-channel tolerance dead-zone delta and traces benign-gain
false-alarm rate against energy-fault detection AUC -- a tunable Pareto frontier
between the blind original and a gain-fragile hybrid. Reproduces exp_pareto.json.

Self-contained (synthesizes its own signals); deterministic (fixed seeds).
Reproduces exp_pareto.json. Requires: numpy, scikit-learn.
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

seed = 1
normal = make_normal(150, seed)
logE_mu = logband_energy(normal).mean(0)

def make_fault_subtle(seed, gain, n_seq=150):
    nrm = make_normal(n_seq, seed); r = np.random.default_rng(seed + 99)
    return nrm * np.sqrt(gain) * (1 + 0.02 * r.standard_normal((n_seq, 1)))

def etol_raw(sigs, delta):
    z = logband_energy(sigs) - logE_mu
    return np.sign(z) * np.maximum(0, np.abs(z) - delta)

def emb_tol(sigs, delta, w=0.5):
    return np.hstack([(1 - w) * hist_embed(sigs), w * etol_raw(sigs, delta)])

def frontier_point(delta, gain_benign=1.3, fault_gain=1.6):
    oc = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(emb_tol(normal, delta))
    s = -oc.decision_function(emb_tol(normal, delta)); thr = np.quantile(s, 0.95)
    fa = float(np.mean(-oc.decision_function(emb_tol(normal * np.sqrt(gain_benign), delta)) > thr))
    Xf = emb_tol(make_fault_subtle(seed, fault_gain), delta)
    y = np.r_[np.zeros(len(s)), np.ones(Xf.shape[0])]
    auc = roc_auc_score(y, np.r_[s, -oc.decision_function(Xf)])
    return fa, auc

if __name__ == "__main__":
    deltas = [0.0, 0.1, 0.2, 0.26, 0.3, 0.35, 0.4, 0.47, 0.6, 0.8]
    fa, au = zip(*[frontier_point(d) for d in deltas])
    json.dump({"delta_logunits": deltas, "false_alarm_gain": list(fa), "fault_auc": list(au),
               "gain_benign": 1.3, "fault_gain": 1.6}, open("exp_pareto.json", "w"), indent=1)
    def chk(name, cond): print(f"[OK ] {name}" if cond else f"[XX ] {name}")
    chk("delta=0 flags all benign gain changes (FA=1.0)", fa[0] > 0.95)
    chk("large delta suppresses benign false alarms (FA<0.15)", min(fa) < 0.15)
    chk("mid-delta keeps fault detection (AUC>0.95 at delta<=0.4)",
        all(a > 0.95 for d, a in zip(deltas, au) if d <= 0.4))
    chk("over-large delta swallows the fault (AUC->0.5)", au[-1] < 0.6)
    print("wrote exp_pareto.json")
