"""
Baseline anomaly detectors from Park et al. (IEEE Access 2025), all trained
NORMAL-only, wrapped behind a common `.fit(normal_seqs)` / `.score(seqs)` API so
they are evaluated identically to the proposed model.

Common feature set for the classical baselines (OC-SVM / Isolation Forest),
per the paper Sec. V-A: per-segment time-domain features (mean, variance, RMS)
and frequency-domain features (spectral centroid, peak frequency, mean
frequency, signal energy); a sequence is summarized by the mean feature vector
over its segments.
"""
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def _seg_features(seg, fs):
    mean = seg.mean()
    var = seg.var()
    rms = np.sqrt(np.mean(seg ** 2))
    freq = np.fft.rfftfreq(len(seg), 1 / fs)
    mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    p = mag / (mag.sum() + 1e-12)
    centroid = float(np.sum(freq * p))
    peak_freq = float(freq[np.argmax(mag)])
    mean_freq = float(freq.mean())
    energy = float(np.sum(mag ** 2))
    return np.array([mean, var, rms, centroid, peak_freq, mean_freq, energy])


def sequence_features(sequences, fs):
    """(n_seq, seq_len, seg_len) -> (n_seq, 7) mean per-segment feature vector."""
    out = []
    for seq in sequences:
        feats = np.array([_seg_features(s, fs) for s in seq])
        out.append(feats.mean(axis=0))
    return np.asarray(out)


class TFOCSVM:
    """OC-SVM on time+frequency features."""
    def __init__(self, fs, nu=0.1, gamma="scale"):
        self.fs = fs; self.nu = nu; self.gamma = gamma
        self.scaler = StandardScaler(); self.model = None

    def fit(self, normal_seqs):
        X = self.scaler.fit_transform(sequence_features(normal_seqs, self.fs))
        self.model = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma).fit(X)
        return self

    def score(self, seqs):
        X = self.scaler.transform(sequence_features(seqs, self.fs))
        return -self.model.decision_function(X)  # higher = anomalous


class TFIsolationForest:
    """Isolation Forest on time+frequency features."""
    def __init__(self, fs, n_estimators=200, random_state=0):
        self.fs = fs; self.n_estimators = n_estimators; self.random_state = random_state
        self.scaler = StandardScaler(); self.model = None

    def fit(self, normal_seqs):
        X = self.scaler.fit_transform(sequence_features(normal_seqs, self.fs))
        self.model = IsolationForest(n_estimators=self.n_estimators,
                                     random_state=self.random_state).fit(X)
        return self

    def score(self, seqs):
        X = self.scaler.transform(sequence_features(seqs, self.fs))
        return -self.model.decision_function(X)


# ---- 1D-CNN autoencoder (reconstruction-error) --------------------------------
def build_cnn_ae(seg_len, latent=16):
    import torch, torch.nn as nn

    class CNNAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv1d(1, 16, 9, stride=4, padding=4), nn.ReLU(),
                nn.Conv1d(16, 32, 9, stride=4, padding=4), nn.ReLU(),
                nn.Conv1d(32, 64, 9, stride=4, padding=4), nn.ReLU(),
                nn.AdaptiveAvgPool1d(4), nn.Flatten(),
                nn.Linear(64 * 4, latent),
            )
            self.dec_fc = nn.Linear(latent, 64 * 4)
            self.dec = nn.Sequential(
                nn.Upsample(scale_factor=4), nn.Conv1d(64, 32, 9, padding=4), nn.ReLU(),
                nn.Upsample(scale_factor=4), nn.Conv1d(32, 16, 9, padding=4), nn.ReLU(),
                nn.Upsample(scale_factor=4), nn.Conv1d(16, 1, 9, padding=4),
            )
            self.seg_len = seg_len

        def forward(self, x):
            z = self.enc(x)
            h = self.dec_fc(z).view(x.size(0), 64, 4)
            out = self.dec(h)
            if out.size(-1) != self.seg_len:
                out = torch.nn.functional.interpolate(out, size=self.seg_len)
            return out, z
    return CNNAE()


class CNNAutoencoder:
    """1D-CNN autoencoder; anomaly score = per-segment reconstruction MSE,
    averaged over the sequence.  (Paper's 1D-CNN-AE baseline.)"""
    def __init__(self, seg_len, fs, epochs=30, lr=1e-3, batch=128, random_state=0):
        self.seg_len = seg_len; self.fs = fs; self.epochs = epochs
        self.lr = lr; self.batch = batch; self.random_state = random_state
        self.model = None; self.mu = 0.0; self.sd = 1.0

    def _prep(self, sequences):
        segs = sequences.reshape(-1, self.seg_len).astype(np.float32)
        return segs

    def fit(self, normal_seqs):
        import torch
        torch.manual_seed(self.random_state); np.random.seed(self.random_state)
        segs = self._prep(normal_seqs)
        self.mu, self.sd = segs.mean(), segs.std() + 1e-8
        segs = (segs - self.mu) / self.sd
        X = torch.tensor(segs).unsqueeze(1)
        self.model = build_cnn_ae(self.seg_len)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        lossf = torch.nn.MSELoss()
        n = len(X)
        self.model.train()
        for ep in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.batch):
                idx = perm[i:i + self.batch]
                xb = X[idx]
                opt.zero_grad()
                out, _ = self.model(xb)
                loss = lossf(out, xb)
                loss.backward(); opt.step()
        return self

    def score(self, sequences):
        import torch
        self.model.eval()
        n_seq, seq_len, _ = sequences.shape
        segs = (self._prep(sequences) - self.mu) / self.sd
        X = torch.tensor(segs).unsqueeze(1)
        with torch.no_grad():
            out, _ = self.model(X)
            mse = ((out - X) ** 2).mean(dim=(1, 2)).numpy()
        return mse.reshape(n_seq, seq_len).mean(axis=1)  # higher = anomalous


class CUSUMDetector:
    """One-sided CUSUM change-point detector over a per-segment embedding.

    Operates on the SAME ensemble-OCSVM signed-distance embedding as the GHMM,
    but replaces the learned HMM with a classical sequential change-point test:
    per segment, the anomaly evidence is the fraction of submodule votes that are
    'abnormal' (signed distance < 0); the CUSUM statistic accumulates evidence
    above a reference k, and the sequence anomaly score is the running maximum
    of the statistic. This isolates the value of a *learned* temporal model
    (GHMM) versus a *fixed* sequential aggregator (CUSUM)."""
    def __init__(self, feature_extractor, k=0.05):
        self.fe = feature_extractor
        self.k = k

    def fit(self, normal_emb_seqs=None):
        return self  # non-parametric; reference set by k

    def score_sequences(self, emb_seqs):
        scores = []
        for seq in emb_seqs:
            evid = (seq < 0).mean(axis=1)          # per-segment abnormal-vote fraction
            s = 0.0; peak = 0.0
            for e in evid:
                s = max(0.0, s + (e - self.k))
                peak = max(peak, s)
            scores.append(peak)
        return np.asarray(scores)
