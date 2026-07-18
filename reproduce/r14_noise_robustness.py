#!/usr/bin/env python3
"""Noise robustness of the blindness and its repair (manuscript Fig. 7).

Traces detection AUC vs additive-noise SNR for L1 vs hybrid on both a
pure-energy and a pure-shape fault. Confirms L1 stays energy-blind at every SNR,
the hybrid repairs energy to -6 dB, and the energy channel is free on shape
faults. Reproduces exp_noise.json.

Self-contained (synthesizes its own signals); deterministic (fixed seeds).
Reproduces exp_noise.json. Requires: numpy, scikit-learn.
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

def add_noise(sigs, snr_db, seed=7):
    r = np.random.default_rng(seed)
    p_sig = (sigs ** 2).mean(1, keepdims=True); p_noise = p_sig / (10 ** (snr_db / 10))
    return sigs + np.sqrt(p_noise) * r.standard_normal(sigs.shape)

def auc_noisy_fair(kind, fault_kind, snr_db, seed=1):
    normal = make_normal(150, seed); nn = add_noise(normal, snr_db, 7)
    fault = make_fault(seed, 2.0, 0.0) if fault_kind == "energy" else make_fault(seed, 1.0, 0.2)
    nf = add_noise(fault, snr_db, 8)
    if kind == "L1":
        sc_h = StandardScaler().fit(hist_embed(nn)); emb = lambda s: sc_h.transform(hist_embed(s))
    else:
        sc_h = StandardScaler().fit(hist_embed(nn)); sc_e = StandardScaler().fit(logband_energy(nn))
        emb = lambda s: np.hstack([sc_h.transform(hist_embed(s)), sc_e.transform(logband_energy(s))])
    oc = OneClassSVM(kernel="rbf", nu=0.1, gamma="scale").fit(emb(nn))
    sn = -oc.decision_function(emb(nn)); sf = -oc.decision_function(emb(nf))
    return roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(len(sf))], np.r_[sn, sf])

if __name__ == "__main__":
    snrs = [-6, -3, 0, 3, 6, 10, 20]
    out = {"snr_db": snrs}
    for kind in ["L1", "hybrid"]:
        for fk in ["energy", "shape"]:
            out[f"{kind}_{fk}"] = [round(auc_noisy_fair(kind, fk, s), 3) for s in snrs]
    json.dump(out, open("exp_noise.json", "w"), indent=1)
    def chk(name, cond): print(f"[OK ] {name}" if cond else f"[XX ] {name}")
    chk("L1 energy-blind at every SNR (AUC<=0.55)", all(a <= 0.55 for a in out["L1_energy"]))
    chk("hybrid repairs energy down to -6 dB (AUC>0.95)", all(a > 0.95 for a in out["hybrid_energy"]))
    chk("energy channel free on shape faults (|L1-hybrid|<0.1 at >=6 dB)",
        all(abs(a - b) < 0.1 for a, b, s in zip(out["L1_shape"], out["hybrid_shape"], snrs) if s >= 6))
    print("wrote exp_noise.json")
