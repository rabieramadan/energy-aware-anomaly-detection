#!/usr/bin/env python3
"""
Converse-control baselines (Section on family-wide blindness).

Two further normal-only detectors on UN-normalized time-frequency features
-- Local Outlier Factor and PCA-reconstruction -- are run on the same
controlled pure-energy / pure-shape contrast used for Figure 2. Both detect
the pure-energy fault perfectly (ROC-AUC 1.000), confirming that energy is
recoverable by ANY detector whose front end retains it, and that the blind
spot is a property of the normalization step alone.

Reproduces extra_baselines.json. Deterministic (fixed seeds).
Requires: numpy, scikit-learn.
"""
import json
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

fs, n = 12000, 512
freqs = np.fft.rfftfreq(n, 1 / fs)

def make_normal(n_seq, seed):
    r = np.random.default_rng(seed)
    t = np.arange(n) / fs
    sigs = []
    for _ in range(n_seq):
        x = sum(a * np.sin(2 * np.pi * f0 * t + r.uniform(0, 2 * np.pi))
                for f0, a in [(1500, 1.0), (3000, 0.5), (4500, 0.25)])
        x = x + 0.05 * r.standard_normal(n)
        sigs.append(x)
    return np.array(sigs)

def make_fault_energy(n_seq, seed, gain):          # pure energy: exact rescale
    return make_normal(n_seq, seed) * np.sqrt(gain)

def make_fault_shape(n_seq, seed, delta):          # pure shape: energy-compensated
    normal = make_normal(n_seq, seed)
    t = np.arange(n) / fs
    b = normal + delta * np.sin(2 * np.pi * 3500 * t)[None, :]
    return b * np.sqrt((normal ** 2).sum(1, keepdims=True) / ((b ** 2).sum(1, keepdims=True)))

def tf_feats(sigs):
    """7 un-normalized time-frequency statistics (retains absolute energy)."""
    spec = np.abs(np.fft.rfft(sigs, axis=1))
    out = []
    for x, S in zip(sigs, spec):
        rms = np.sqrt(np.mean(x ** 2)); energy = np.sum(x ** 2)
        cent = np.sum(freqs * S) / (S.sum() + 1e-9)
        peak = freqs[np.argmax(S)]; mf = cent
        out.append([x.mean(), x.var(), rms, cent, peak, mf, energy])
    return np.array(out)

def auc_detector(det, Xtr, Xn, Xf):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xn, Xf = sc.transform(Xtr), sc.transform(Xn), sc.transform(Xf)
    if det == "LOF":
        m = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Xtr)
        sn, sf = -m.decision_function(Xn), -m.decision_function(Xf)
    elif det == "PCA-recon":
        p = PCA(n_components=min(3, Xtr.shape[1])).fit(Xtr)
        rec = lambda X: ((X - p.inverse_transform(p.transform(X))) ** 2).sum(1)
        sn, sf = rec(Xn), rec(Xf)
    else:
        raise ValueError(det)
    y = np.r_[np.zeros(len(sn)), np.ones(len(sf))]
    return roc_auc_score(y, np.r_[sn, sf])

if __name__ == "__main__":
    seed = 1
    normal = make_normal(150, seed)
    Xtr = tf_feats(normal); Xn = tf_feats(normal)
    gains, shapes = [0.25, 0.5, 2.0, 4.0], [0.1, 0.3, 0.6]
    res = {}
    for det in ["LOF", "PCA-recon"]:
        res[det] = {
            "energy": [auc_detector(det, Xtr, Xn, tf_feats(make_fault_energy(150, seed, g))) for g in gains],
            "shape":  [auc_detector(det, Xtr, Xn, tf_feats(make_fault_shape(150, seed, s))) for s in shapes],
        }
        print(det, "energy:", [f"{a:.3f}" for a in res[det]["energy"]],
              "shape:", [f"{a:.3f}" for a in res[det]["shape"]])
    json.dump(res, open("extra_baselines.json", "w"), indent=1)

    # --- self-checks: un-normalized detectors SEE the pure-energy axis ---
    def chk(name, cond):
        print(f"[OK ] {name}" if cond else f"[XX ] {name}")
    for det in ["LOF", "PCA-recon"]:
        chk(f"{det} detects pure-energy fault (AUC=1.00 all gains)",
            all(a > 0.99 for a in res[det]["energy"]))
    print("wrote extra_baselines.json")
