#!/usr/bin/env python3
"""Reproduce paderborn_crosscond.csv (Fig. 12, cross-operating-condition).

Train on one Paderborn operating condition, test on all four. Paper mean
cross-shift F1: Hybrid 0.910, Proposed 0.849, OC-SVM 0.695, IsoForest 0.675.
"""
import time, pandas as pd, numpy as np, os
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (ProposedModel, HybridProposed, TFOCSVM, TFIsolationForest,
                     choose_threshold, evaluate, load_seqbank, RESULTS, check)


def mk(name, FS):
    if name == "Proposed":        return ProposedModel(fs=FS, random_state=0)
    if name == "Hybrid":          return HybridProposed(fs=FS, mode="concat", random_state=0)
    if name == "OC-SVM (TF)":     return TFOCSVM(fs=FS, nu=0.1)
    if name == "IsoForest (TF)":  return TFIsolationForest(fs=FS, random_state=0)


def main():
    alld = load_seqbank("paderborn_allcond.npz")
    FS = 64000
    # keys are "{cond}__{key}"
    conds = sorted({k.split("__")[0] for k in alld.files})
    keys = sorted({k.split("__")[1] for k in alld.files})
    faults = [k for k in keys if k not in ("normal_train", "normal_test")]
    get = lambda c, k: alld[f"{c}__{k}"]
    rows, t0 = [], time.time()
    for tr in conds:
        for name in ["Proposed", "Hybrid", "OC-SVM (TF)", "IsoForest (TF)"]:
            m = mk(name, FS).fit(get(tr, "normal_train"))
            thr = choose_threshold(m.score(get(tr, "normal_train")), 0.95)
            for te in conds:
                s_n = m.score(get(te, "normal_test"))
                evs = [evaluate(s_n, m.score(get(te, fk)), thr) for fk in faults]
                rows.append({"train_cond": tr, "test_cond": te, "method": name,
                             "shift": "in-dist" if tr == te else "cross",
                             "auc": np.mean([e["auc"] for e in evs]),
                             "f1": np.mean([e["f1"] for e in evs])})
        print(f"trained-on {tr} done [{time.time()-t0:.0f}s]")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "paderborn_crosscond.csv"), index=False)
    print("wrote paderborn_crosscond.csv")
    cross = df[df["shift"] == "cross"].groupby("method")["f1"].mean()
    check("Hybrid cross-shift F1", cross["Hybrid"], 0.910, tol=0.05)
    check("Proposed cross-shift F1", cross["Proposed"], 0.849, tol=0.05)


if __name__ == "__main__":
    main()
