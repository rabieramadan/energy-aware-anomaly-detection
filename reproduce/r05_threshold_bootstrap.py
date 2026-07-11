#!/usr/bin/env python3
"""Reproduce threshold_sweep.csv and bootstrap_ci.csv (Fig. 14).

Paderborn (and MIMII for the repair CI). Paper: Hybrid F1 in [0.998,0.999]
across quantiles 0.90-0.99; MIMII Proposed AUC 0.542 [0.478,0.607] vs Hybrid
0.907 [0.853,0.951] (non-overlapping).
"""
import pandas as pd, numpy as np, os
from sklearn.metrics import f1_score, roc_auc_score
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (ProposedModel, HybridProposed, TFOCSVM, TFIsolationForest,
                     load_seqbank, RESULTS, check)


def fit_scores(bank, FS, abn_key=None):
    """abn_key=None -> pool every non-normal array as faults (Paderborn);
    abn_key='abnormal' -> use that single array (MIMII)."""
    ntr, nte = bank["norm_train"], bank["norm_test"]
    if abn_key is not None:
        dmg = [abn_key]
    else:
        dmg = [k for k in bank.files if "norm" not in k]
    out = {}
    for name, mk in [("Proposed", lambda: ProposedModel(fs=FS, random_state=0)),
                     ("Hybrid", lambda: HybridProposed(fs=FS, mode="concat", random_state=0)),
                     ("OC-SVM (TF)", lambda: TFOCSVM(fs=FS, nu=0.1)),
                     ("IsoForest (TF)", lambda: TFIsolationForest(fs=FS, random_state=0))]:
        m = mk().fit(ntr)
        out[name] = {"train": m.score(ntr), "norm": m.score(nte),
                     "fault": np.concatenate([m.score(bank[c]) for c in dmg])}
    return out


def boot_ci(y, s, metric, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y)); vals = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        vals.append(metric(y[b], s[b]))
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    pb = load_seqbank("paderborn_seqbank.npz")
    sc = fit_scores(pb, 64000, abn_key=None)
    qs = np.round(np.arange(0.90, 0.995, 0.01), 3)
    rows = []
    for name, s in sc.items():
        y = np.r_[np.zeros(len(s["norm"])), np.ones(len(s["fault"]))]
        sv = np.r_[s["norm"], s["fault"]]
        for q in qs:
            thr = np.quantile(s["train"], q)
            rows.append({"method": name, "quantile": q,
                         "f1": f1_score(y, (sv > thr).astype(int), zero_division=0)})
    ts = pd.DataFrame(rows); ts.to_csv(os.path.join(RESULTS, "threshold_sweep.csv"), index=False)
    print("wrote threshold_sweep.csv")
    hyb = ts[ts.method == "Hybrid"]["f1"]
    check("Hybrid F1 min over thresholds", hyb.min(), 0.998, tol=0.01)

    # bootstrap CIs: Paderborn F1 + MIMII AUC repair
    ci_rows = []
    for name, s in sc.items():
        y = np.r_[np.zeros(len(s["norm"])), np.ones(len(s["fault"]))]
        sv = np.r_[s["norm"], s["fault"]]
        thr = np.quantile(s["train"], 0.95)
        met = lambda yy, ss: f1_score(yy, (ss > thr).astype(int), zero_division=0)
        mu, lo, hi = boot_ci(y, sv, met)
        ci_rows.append({"dataset": "Paderborn", "method": name, "metric": "f1",
                        "mean": mu, "lo": lo, "hi": hi})
    mm = load_seqbank("mimii_seqbank.npz")
    scm = fit_scores(mm, 16000, abn_key="abnormal")
    for name, s in scm.items():
        y = np.r_[np.zeros(len(s["norm"])), np.ones(len(s["fault"]))]
        sv = np.r_[s["norm"], s["fault"]]
        mu, lo, hi = boot_ci(y, sv, roc_auc_score)
        ci_rows.append({"dataset": "MIMII", "method": name, "metric": "auc",
                        "mean": mu, "lo": lo, "hi": hi})
    ci = pd.DataFrame(ci_rows); ci.to_csv(os.path.join(RESULTS, "bootstrap_ci.csv"), index=False)
    print("wrote bootstrap_ci.csv")
    mci = ci[(ci.dataset == "MIMII")].set_index("method")
    check("MIMII Proposed AUC CI mean", mci.loc["Proposed", "mean"], 0.542, tol=0.05)
    check("MIMII Hybrid AUC CI mean", mci.loc["Hybrid", "mean"], 0.907, tol=0.05)


if __name__ == "__main__":
    main()
