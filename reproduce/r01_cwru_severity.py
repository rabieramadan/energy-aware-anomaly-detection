#!/usr/bin/env python3
"""Reproduce results_severity_main.csv (Fig. 2, severity x SNR).

CWRU, RMS-normalize + white noise. All methods trained normal-only.
Paper: Proposed mean AUC 0.844; OC-SVM 0.970; IsoForest 0.951.
"""
import time, pandas as pd, numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (ProposedModel, TFOCSVM, TFIsolationForest, prep,
                     choose_threshold, evaluate, load_seqbank, RESULTS, check)
import os

SNRS = [-14, -12, -10, -8, -6]
NS = 7777
SEV = {"007": 7, "014": 14, "021": 21}


def make(name, FS):
    if name == "Proposed":        return ProposedModel(fs=FS, n_submodules=12, n_states=2, nu=0.1, random_state=0)
    if name == "OC-SVM (TF)":     return TFOCSVM(fs=FS, nu=0.1)
    if name == "IsoForest (TF)":  return TFIsolationForest(fs=FS, random_state=0)


def main():
    bank = load_seqbank("cwru_seqbank.npz")
    FS = 12000
    ntr0, nte0 = bank["norm_train"], bank["norm_test"]
    fkeys = [k for k in bank.files if k not in ("norm_train", "norm_test")]
    rows, t0 = [], time.time()
    for name in ["Proposed", "OC-SVM (TF)", "IsoForest (TF)"]:
        for snr in SNRS:
            nt = prep(ntr0, snr, NS)
            m = make(name, FS).fit(nt)
            thr = choose_threshold(m.score(nt), 0.95)
            s_n = m.score(prep(nte0, snr, NS + 1))
            for fk in fkeys:
                s_f = m.score(prep(bank[fk], snr, NS + 2))
                ft, sv = fk.split("_")
                rows.append({"method": name, "snr": snr, "ftype": ft, "sev": sv,
                             "sev_mils": SEV[sv], "thr": thr, **evaluate(s_n, s_f, thr)})
        print(f"{name:16s} done [{time.time()-t0:.0f}s]")
    df = pd.DataFrame(rows)
    out = os.path.join(RESULTS, "results_severity_main.csv")
    df.to_csv(out, index=False)
    print("wrote", out)
    means = df.groupby("method")["auc"].mean()
    check("Proposed mean AUC", means["Proposed"], 0.844)
    check("OC-SVM mean AUC", means["OC-SVM (TF)"], 0.970)
    check("IsoForest mean AUC", means["IsoForest (TF)"], 0.951)


if __name__ == "__main__":
    main()
