#!/usr/bin/env python3
"""Reproduce energy_shape_2d.csv (Fig. 13, the mechanism / law).

Synthesize faults on RMS-normalized CWRU normal along orthogonal energy and
shape axes. Paper: Proposed AUC == 0.50 along the entire zero-shape column
regardless of energy gain; 1.00 with any shape change.
"""
import time, pandas as pd, numpy as np, os
from scipy.signal import butter, sosfilt
from sklearn.metrics import roc_auc_score
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (ProposedModel, HybridProposed, TFOCSVM, rms_normalize,
                     load_seqbank, RESULTS, check)

FS = 12000


def synth_2d(base, e_mag, s_mag, seed):
    rng = np.random.default_rng(seed)
    out = base.copy().astype(np.float64)
    n, L, S = out.shape
    sos = butter(6, (3000, 4000), btype="band", fs=FS, output="sos")
    for i in range(n):
        seq = out[i]
        p = (seq ** 2).mean()
        bump = sosfilt(sos, rng.normal(0, 1, size=(L, S)), axis=1)
        bump *= 1 / (np.sqrt((bump ** 2).mean()) + 1e-12)
        ss = seq + s_mag * bump * np.sqrt(p)
        ss *= np.sqrt(p / ((ss ** 2).mean() + 1e-12))   # hold total power
        out[i] = (1.0 + e_mag) * ss                     # then scale energy
    return out


def main():
    cw = load_seqbank("cwru_seqbank.npz")
    normal, normal_te = rms_normalize(cw["norm_train"]), rms_normalize(cw["norm_test"])
    e_mags = [0.0, 0.25, 0.5, 1.0, 2.0]
    s_mags = [0.0, 0.15, 0.3, 0.5, 0.8]
    models = {"Proposed": ProposedModel(fs=FS, random_state=0).fit(normal),
              "Hybrid": HybridProposed(fs=FS, mode="concat", random_state=0).fit(normal),
              "OC-SVM (TF)": TFOCSVM(fs=FS, nu=0.1).fit(normal)}
    scn = {n: m.score(normal_te) for n, m in models.items()}
    rows, t0 = [], time.time()
    for em in e_mags:
        for sm in s_mags:
            f = synth_2d(normal_te, em, sm, seed=42)
            y = np.r_[np.zeros(len(normal_te)), np.ones(len(f))]
            for n, m in models.items():
                rows.append({"e_mag": em, "s_mag": sm, "method": n,
                             "auc": roc_auc_score(y, np.r_[scn[n], m.score(f)])})
        print(f"e_mag {em} done [{time.time()-t0:.0f}s]")
    df = pd.DataFrame(rows)
    out = os.path.join(RESULTS, "energy_shape_2d.csv")
    df.to_csv(out, index=False)
    print("wrote", out)
    # the law: Proposed AUC ~0.50 for pure-energy (s_mag=0) at every energy gain
    pe = df[(df.method == "Proposed") & (df.s_mag == 0.0)]
    check("Proposed pure-energy AUC (should be ~0.50)", pe["auc"].max(), 0.50, tol=0.05)


if __name__ == "__main__":
    main()
