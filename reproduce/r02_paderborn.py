#!/usr/bin/env python3
"""Reproduce paderborn_results.csv (Fig. 10, real graded damage).

Paderborn, raw 64 kHz vibration, no synthetic noise. Normal-only training.
Paper F1: Proposed 0.967, Hybrid 0.989, OC-SVM 0.822, IsoForest 0.667.
"""
import pandas as pd, numpy as np, os
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (ProposedModel, HybridProposed, TFOCSVM, TFIsolationForest,
                     choose_threshold, evaluate, load_seqbank, RESULTS, check)


def make(name, FS):
    if name == "Proposed":        return ProposedModel(fs=FS, n_submodules=12, n_states=2, nu=0.1, random_state=0)
    if name == "Hybrid":          return HybridProposed(fs=FS, mode="concat", random_state=0)
    if name == "OC-SVM (TF)":     return TFOCSVM(fs=FS, nu=0.1)
    if name == "IsoForest (TF)":  return TFIsolationForest(fs=FS, random_state=0)


def main():
    pb = load_seqbank("paderborn_seqbank.npz")
    FS = 64000
    ntr, nte = pb["norm_train"], pb["norm_test"]
    dmg = [k for k in pb.files if "norm" not in k]
    rows = []
    for name in ["Proposed", "Hybrid", "OC-SVM (TF)", "IsoForest (TF)"]:
        m = make(name, FS).fit(ntr)
        thr = choose_threshold(m.score(ntr), 0.95)
        s_n = m.score(nte)
        # PER-BEARING evaluation (one damaged bearing vs normal), matches the
        # paper's paderborn_results.csv schema. Reported metric = mean over bearings.
        for c in dmg:
            ev = evaluate(s_n, m.score(pb[c]), thr)
            rows.append({"method": name, "bearing": c, **ev})
        mf1 = np.mean([r["f1"] for r in rows if r["method"] == name])
        mauc = np.mean([r["auc"] for r in rows if r["method"] == name])
        print(f"{name:16s} mean AUC {mauc:.3f}  mean F1 {mf1:.3f}")
    df = pd.DataFrame(rows)
    out = os.path.join(RESULTS, "paderborn_results.csv")
    df.to_csv(out, index=False)
    print("wrote", out)
    f1 = df.groupby("method")["f1"].mean()
    check("Proposed F1", f1["Proposed"], 0.967, tol=0.05)
    check("Hybrid F1", f1["Hybrid"], 0.989, tol=0.05)
    check("OC-SVM F1", f1["OC-SVM (TF)"], 0.822, tol=0.05)
    check("IsoForest F1", f1["IsoForest (TF)"], 0.667, tol=0.05)


if __name__ == "__main__":
    main()
