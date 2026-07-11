"""Reproduce the Deep SVDD baseline row of the operating-envelope map
(deep_svdd_baseline.csv / grand_summary.csv, Fig. 11 / Table 1).

Deep SVDD (Ruff et al., ICML 2018) is a modern deep one-class detector, trained
normal-only, evaluated on the same three regimes as the other envelope-map
methods: CWRU white-noise (mean AUC over SNRs x fault keys), MIMII 6 dB, and
Paderborn real damage (per-bearing mean).

Requires PyTorch (CPU is fine). Run from the repo root:
    python reproduce/r08_deep_svdd.py
"""
import os, sys, json, time
# OpenMP guard (must precede numpy on some conda builds)
for k, v in dict(OMP_NUM_THREADS="1", KMP_AFFINITY="disabled", MKL_NUM_THREADS="1",
                 OMP_PROC_BIND="false", OPENBLAS_NUM_THREADS="1").items():
    os.environ.setdefault(k, v)
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score

# Resolve repo paths WITHOUT importing _common (which pulls in hmmlearn via
# pipeline). Deep SVDD only needs the seqbanks, the white-noise `prep`, and the
# threshold helper — so we import just those, keeping this driver runnable in a
# torch-only environment.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
SEQ = os.path.join(DATA, "seqbanks")
RESULTS = os.path.join(ROOT, "results_repro")
sys.path.insert(0, os.path.join(ROOT, "src"))
from experiment import prep, choose_threshold   # noqa: E402  (no hmmlearn dep)
from deep_svdd import DeepSVDD                   # noqa: E402


def load_seqbank(name):
    for cand in (os.path.join(SEQ, name), os.path.join(DATA, name)):
        if os.path.exists(cand):
            return np.load(cand)
    raise FileNotFoundError(name + " not found; unzip data/seqbanks/ or build it.")


def check(label, got, expected, tol=0.05):
    ok = abs(got - expected) <= tol
    print(f"  [{'OK ' if ok else 'XX '}] {label}: got {got:.3f}  (paper {expected:.3f})")
    return ok

SNRS = [-14, -12, -10, -8, -6]
NS = 0


def auc_f1(s_tr, s_n, s_f):
    thr = choose_threshold(s_tr, 0.95)
    y = np.r_[np.zeros(len(s_n)), np.ones(len(s_f))]
    s = np.r_[s_n, s_f]
    return roc_auc_score(y, s), f1_score(y, (s > thr).astype(int), zero_division=0)


def main():
    t0 = time.time(); out = {}

    # CWRU white noise
    cw = load_seqbank("cwru_seqbank.npz")
    ntr0, nte0 = cw["norm_train"], cw["norm_test"]
    fkeys = [k for k in cw.files if k not in ("norm_train", "norm_test")]
    aucs = []
    for snr in SNRS:
        nt = prep(ntr0, snr, NS)
        m = DeepSVDD(seg_len=512, random_state=0).fit(nt)
        s_tr = m.score(nt); s_n = m.score(prep(nte0, snr, NS + 1))
        for fk in fkeys:
            a, _ = auc_f1(s_tr, s_n, m.score(prep(cw[fk], snr, NS + 2))); aucs.append(a)
    out["CWRU_whitenoise_AUC"] = round(float(np.mean(aucs)), 3)

    # MIMII 6 dB
    mm = load_seqbank("mimii_seqbank.npz")
    m = DeepSVDD(seg_len=1024, random_state=0).fit(mm["norm_train"])
    a, _ = auc_f1(m.score(mm["norm_train"]), m.score(mm["norm_test"]), m.score(mm["abnormal"]))
    out["MIMII_6dB_AUC"] = round(float(a), 3)

    # Paderborn real (per-bearing mean)
    pb = load_seqbank("paderborn_seqbank.npz")
    m = DeepSVDD(seg_len=2048, random_state=0).fit(pb["norm_train"])
    s_tr = m.score(pb["norm_train"]); s_n = m.score(pb["norm_test"])
    pa, pf = [], []
    for bk in [k for k in pb.files if k not in ("norm_train", "norm_test")]:
        a, f = auc_f1(s_tr, s_n, m.score(pb[bk])); pa.append(a); pf.append(f)
    out["Paderborn_real_AUC"] = round(float(np.mean(pa)), 3)
    out["Paderborn_real_F1"] = round(float(np.mean(pf)), 3)

    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(os.path.join(RESULTS, "deep_svdd_results.json"), "w"), indent=2)
    print(f"  Deep SVDD done [{time.time()-t0:.0f}s]: {json.dumps(out)}")
    # self-checks against the paper values (looser tol; deep training has run-to-run spread)
    check("Deep SVDD CWRU white-noise AUC", out["CWRU_whitenoise_AUC"], 0.703, tol=0.05)
    check("Deep SVDD MIMII 6dB AUC", out["MIMII_6dB_AUC"], 0.995, tol=0.05)
    check("Deep SVDD Paderborn AUC", out["Paderborn_real_AUC"], 0.839, tol=0.06)


if __name__ == "__main__":
    main()
