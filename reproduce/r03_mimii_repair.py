#!/usr/bin/env python3
"""Reproduce mimii_results.csv (energy blindness + hybrid repair).

MIMII valve id_00 at 6 dB, peak-normalized. Normal-only training.
Paper AUC: Proposed 0.541 (energy-blind), Hybrid 0.908 (repaired),
           OC-SVM 0.995, IsoForest 0.990.
"""
import pandas as pd, numpy as np, os
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (ProposedModel, HybridProposed, TFOCSVM, TFIsolationForest,
                     choose_threshold, evaluate, load_seqbank, RESULTS, check)


def make(name, FS):
    if name == "Proposed":        return ProposedModel(fs=FS, random_state=0)
    if name == "Hybrid":          return HybridProposed(fs=FS, mode="concat", random_state=0)
    if name == "OC-SVM (TF)":     return TFOCSVM(fs=FS, nu=0.1)
    if name == "IsoForest (TF)":  return TFIsolationForest(fs=FS, random_state=0)


def main():
    bank = load_seqbank("mimii_seqbank.npz")
    FS = 16000
    ntr, nte, abn = bank["norm_train"], bank["norm_test"], bank["abnormal"]
    rows = []
    for name in ["Proposed", "Hybrid", "OC-SVM (TF)", "IsoForest (TF)"]:
        m = make(name, FS).fit(ntr)
        thr = choose_threshold(m.score(ntr), 0.95)
        ev = evaluate(m.score(nte), m.score(abn), thr)
        rows.append({"method": name, **ev})
        print(f"{name:16s} AUC {ev['auc']:.3f}  F1 {ev['f1']:.3f}")
    df = pd.DataFrame(rows)
    out = os.path.join(RESULTS, "mimii_results.csv")
    df.to_csv(out, index=False)
    print("wrote", out)
    auc = df.set_index("method")["auc"]
    check("Proposed AUC (blind)", auc["Proposed"], 0.541, tol=0.05)
    check("Hybrid AUC (repaired)", auc["Hybrid"], 0.908, tol=0.05)
    check("OC-SVM AUC", auc["OC-SVM (TF)"], 0.995, tol=0.02)


if __name__ == "__main__":
    main()
