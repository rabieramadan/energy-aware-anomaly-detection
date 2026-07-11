#!/usr/bin/env python
"""r07_invariance.py -- Verify the mathematical model's two propositions numerically.

Proposition 1 (amplitude-scale invariance): the L1-normalized clip-bin feature map,
and the whole-model score, are invariant to any positive gain a>0.
Proposition 2 (pure-energy AUC = 1/2): a pure-energy fault (x_fault = a*x_normal,
same spectral shape) is undetectable -> ROC-AUC exactly 0.5.
"""
import os, sys
os.environ.update(OMP_NUM_THREADS="1", KMP_AFFINITY="disabled", MKL_NUM_THREADS="1",
                  OMP_PROC_BIND="false", OPENBLAS_NUM_THREADS="1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _common import load_seqbank, check
from pipeline import amplitude_spectrum, clipped_binned_histogram, ProposedModel
from experiment import rms_normalize

FS = 12000
rng = np.random.default_rng(0)
seg = rng.normal(0, 1, 512)

# --- Proposition 1: feature-map invariance ---
freq, mag = amplitude_spectrum(seg, FS)
h1 = clipped_binned_histogram(freq, mag, 100.0, 5000.0, 64)
worst = 0.0
for a in [0.1, 0.5, 2.0, 10.0, 100.0]:
    f2, m2 = amplitude_spectrum(a * seg, FS)
    ha = clipped_binned_histogram(f2, m2, 100.0, 5000.0, 64)
    worst = max(worst, float(np.max(np.abs(ha - h1))))
print(f"P1 feature map: max|h(a*x)-h(x)| = {worst:.2e}")
check("P1 feature-map invariance (< 1e-10)", worst, 0.0, tol=1e-10)

# --- Proposition 1 at model level ---
bank = load_seqbank("cwru_seqbank.npz")
m = ProposedModel(fs=FS, random_state=0).fit(rms_normalize(bank["norm_train"][:120]))
X = rms_normalize(bank["norm_test"][:60])
d = float(np.max(np.abs(m.score(X) - m.score(50.0 * X))))
print(f"P1 model score: max|s(50x)-s(x)| = {d:.2e}")
check("P1 model-score invariance (< 1e-8)", d, 0.0, tol=1e-8)

# --- Proposition 2: pure-energy AUC = 0.5 ---
from sklearn.metrics import roc_auc_score
normal = rms_normalize(bank["norm_test"][:60])
fault = 2.0 * normal                      # pure-energy contrast: x2 gain, identical shape
s_n, s_f = m.score(normal), m.score(fault)
y = np.r_[np.zeros(len(s_n)), np.ones(len(s_f))]
auc = roc_auc_score(y, np.r_[s_n, s_f])
print(f"P2 pure-energy AUC = {auc:.4f}")
check("P2 pure-energy AUC = 0.5", auc, 0.5, tol=0.02)
