"""Shared experiment harness: reproducible preprocessing + noise injection +
threshold-based evaluation at a common operating point (train-on-normal-only).

Design rationale
----------------
Raw CWRU fault signals are ~7x higher amplitude than the normal baseline, so any
amplitude feature (RMS/variance/energy) separates classes trivially (AUC=1.0) --
which does NOT match the source paper's regime, where normal and small-leak
signals have nearly equal amplitude and must be told apart by *signal shape*.
We therefore (1) per-sequence RMS-normalize every signal to remove the loudness
shortcut (standard gain/coupling normalization), then (2) add white Gaussian
noise at a controlled SNR to create the noise-prone, low-signature condition the
paper studies. Detection difficulty is then governed by SNR, and fault severity
(defect diameter) modulates how far above the noise floor the fault signature
sits -- giving the graded detection-vs-severity axis this study characterizes.
"""
import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score


def rms_normalize(seqs):
    """Per-sequence RMS normalization -> unit RMS, removing amplitude cues."""
    r = np.sqrt((seqs ** 2).mean(axis=(1, 2), keepdims=True))
    return seqs / (r + 1e-12)


def add_noise(seqs, snr_db, seed):
    """Additive white Gaussian noise at `snr_db` relative to per-sequence power."""
    rng = np.random.default_rng(seed)
    p_sig = (seqs ** 2).mean(axis=(1, 2), keepdims=True)
    p_noise = p_sig / (10 ** (snr_db / 10))
    return seqs + rng.normal(0, np.sqrt(p_noise), size=seqs.shape)


def add_bandlimited_noise(seqs, snr_db, seed, fs=12000, cutoff=1500):
    """Low-frequency (band-limited) Gaussian noise below `cutoff` Hz, modeling
    machinery interference (pumps/compressors). Kept for cross-check; the main
    experiments use white noise as the canonical robustness axis."""
    rng = np.random.default_rng(seed)
    sos = butter(6, cutoff, btype="low", fs=fs, output="sos")
    n_seq, seq_len, seg = seqs.shape
    colored = sosfilt(sos, rng.normal(0, 1, size=(n_seq * seq_len, seg)),
                      axis=1).reshape(n_seq, seq_len, seg)
    p_sig = (seqs ** 2).mean(axis=(1, 2), keepdims=True)
    p_cur = (colored ** 2).mean(axis=(1, 2), keepdims=True) + 1e-12
    colored *= np.sqrt((p_sig / (10 ** (snr_db / 10))) / p_cur)
    return seqs + colored


def prep(seqs, snr_db, seed):
    """Standard preprocessing pipeline: RMS-normalize then add white noise."""
    return add_noise(rms_normalize(seqs), snr_db, seed)


def choose_threshold(scores_norm_train, quantile=0.95):
    """Anomaly threshold = high quantile of the normal-only training scores
    (semi-supervised: no leak data used to set the operating point)."""
    return float(np.quantile(scores_norm_train, quantile))


def evaluate(scores_norm, scores_fault, thr):
    y = np.r_[np.zeros(len(scores_norm)), np.ones(len(scores_fault))]
    s = np.r_[scores_norm, scores_fault]
    pred = (s > thr).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, s),
        "recall_fault": float((pred[len(scores_norm):] == 1).mean()),
        "fpr_norm": float((pred[:len(scores_norm)] == 1).mean()),
    }
