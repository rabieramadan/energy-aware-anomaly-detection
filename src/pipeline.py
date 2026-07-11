"""
Reimplementation of the ensemble-OCSVM + Gaussian-HMM anomaly-detection pipeline
from Park, Ryu, Lee & Yoo, "Anomaly Detection for Small Gas Pipeline Leaks Using
an Acoustic Emission Sensor," IEEE Access 13 (2025), DOI 10.1109/ACCESS.2025.3648738.

All models train on NORMAL data only (semi-supervised).

Pipeline (faithful to the paper, Sec. III):
  waveform -> N segments
  each segment -> DFT amplitude spectrum
              -> randomized frequency clipping [fmin,fmax] + binning (size B)
                 into a normalized amplitude-spectrum histogram
  D submodules, each = {randomized (fmin,fmax,B)} + one OC-SVM (RBF)
                trained on bootstrap sample of normal histograms
  per-segment feature vector x_n = [ f_d(h_n^d) ]_{d=0..D-1}
                (signed distance to each OC-SVM decision boundary)
  sequence X = [x_0..x_{N-1}]  ->  2-state Gaussian HMM
                trained (Baum-Welch) on normal sequences only
  anomaly score of a test sequence = negative HMM log-likelihood
                (low likelihood under the normal model => anomaly)
"""
import numpy as np
from dataclasses import dataclass, field
from sklearn.svm import OneClassSVM
from hmmlearn import hmm


# ----------------------------------------------------------------------------
# Segmentation
# ----------------------------------------------------------------------------
def segment_signal(sig, seg_len, n_segments, hop=None, start=0):
    """Cut `sig` into `n_segments` contiguous windows of `seg_len` samples."""
    hop = hop or seg_len
    segs = []
    for k in range(n_segments):
        a = start + k * hop
        b = a + seg_len
        if b > len(sig):
            break
        segs.append(sig[a:b])
    return np.asarray(segs, dtype=np.float64)


def make_sequences(sig, seg_len, seq_len, n_seq, rng, jitter=True):
    """
    Build `n_seq` sequences, each of `seq_len` consecutive segments of `seg_len`.
    Sequences are drawn from random offsets in the signal (data augmentation),
    matching the paper's 200 sequences x 16 segments construction.
    """
    win = seg_len * seq_len
    max_start = len(sig) - win
    if max_start <= 0:
        raise ValueError("signal too short for requested sequence window")
    seqs = []
    for _ in range(n_seq):
        s0 = rng.integers(0, max_start) if jitter else 0
        segs = segment_signal(sig, seg_len, seq_len, start=s0)
        if len(segs) == seq_len:
            seqs.append(segs)
    return np.asarray(seqs)  # (n_seq, seq_len, seg_len)


# ----------------------------------------------------------------------------
# Feature extractor: randomized-binning histogram + OC-SVM distance embedding
# ----------------------------------------------------------------------------
def amplitude_spectrum(segment, fs):
    """Single-sided amplitude spectrum and its frequency axis."""
    W = len(segment)
    mag = np.abs(np.fft.rfft(segment * np.hanning(W)))
    freq = np.fft.rfftfreq(W, 1.0 / fs)
    return freq, mag


def clipped_binned_histogram(freq, mag, fmin, fmax, n_bins):
    """
    Clip amplitude spectrum to [fmin,fmax], bin into `n_bins` equal-width bins
    (summing magnitude), then L1-normalize.  Eq. (6)-(7) of the paper.
    """
    m = (freq >= fmin) & (freq < fmax)
    if not np.any(m):
        return np.zeros(n_bins)
    f, a = freq[m], mag[m]
    edges = np.linspace(fmin, fmax, n_bins + 1)
    idx = np.clip(np.digitize(f, edges) - 1, 0, n_bins - 1)
    h = np.zeros(n_bins)
    np.add.at(h, idx, a)
    s = h.sum()
    return h / s if s > 0 else h


@dataclass
class Submodule:
    fmin: float
    fmax: float
    n_bins: int
    ocsvm: OneClassSVM = None


class EnsembleFeatureExtractor:
    """
    D submodules, each with random (fmin, fmax, n_bins) and a bootstrap-trained
    OC-SVM.  transform() returns the D-dim signed-distance embedding per segment.
    """
    def __init__(self, n_submodules=12, fs=12000, nyq=None,
                 bins_choices=(32, 64, 96, 128),
                 band_min_frac=0.05, band_span_frac=(0.15, 0.6),
                 nu=0.1, gamma="scale", random_state=0):
        self.D = n_submodules
        self.fs = fs
        self.nyq = nyq or fs / 2.0
        self.bins_choices = bins_choices
        self.band_min_frac = band_min_frac
        self.band_span_frac = band_span_frac
        self.nu = nu
        self.gamma = gamma
        self.rng = np.random.default_rng(random_state)
        self.submodules = []

    def _sample_band(self):
        nyq = self.nyq
        span = self.rng.uniform(*self.band_span_frac) * nyq
        fmin = self.rng.uniform(self.band_min_frac * nyq, nyq - span)
        fmax = fmin + span
        n_bins = int(self.rng.choice(self.bins_choices))
        return fmin, fmax, n_bins

    def fit(self, normal_segments):
        """normal_segments: (M, seg_len) array of normal-state segments."""
        self.submodules = []
        M = len(normal_segments)
        # precompute spectra once
        specs = [amplitude_spectrum(s, self.fs) for s in normal_segments]
        for d in range(self.D):
            fmin, fmax, n_bins = self._sample_band()
            H = np.array([clipped_binned_histogram(f, m, fmin, fmax, n_bins)
                          for f, m in specs])
            # bootstrap sample for robustness (paper Sec. III-C)
            boot = self.rng.integers(0, M, size=M)
            svm = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma)
            svm.fit(H[boot])
            self.submodules.append(Submodule(fmin, fmax, n_bins, svm))
        return self

    def transform_segments(self, segments):
        """(M, seg_len) -> (M, D) signed-distance embedding."""
        specs = [amplitude_spectrum(s, self.fs) for s in segments]
        cols = []
        for sm in self.submodules:
            H = np.array([clipped_binned_histogram(f, m, sm.fmin, sm.fmax, sm.n_bins)
                          for f, m in specs])
            cols.append(sm.ocsvm.decision_function(H))
        return np.column_stack(cols)  # (M, D)

    def transform_sequences(self, sequences):
        """(n_seq, seq_len, seg_len) -> (n_seq, seq_len, D)."""
        n_seq, seq_len, _ = sequences.shape
        flat = sequences.reshape(n_seq * seq_len, -1)
        emb = self.transform_segments(flat)
        return emb.reshape(n_seq, seq_len, self.D)


# ----------------------------------------------------------------------------
# Gaussian HMM over the feature sequence
# ----------------------------------------------------------------------------
class GHMMDetector:
    """
    2-state Gaussian HMM trained (Baum-Welch) on NORMAL feature sequences only.
    Anomaly score = -log_likelihood under the normal model.
    """
    def __init__(self, n_states=2, cov_type="diag", n_iter=100, random_state=0):
        self.n_states = n_states
        self.cov_type = cov_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.model = None

    def fit(self, normal_emb_seqs):
        """normal_emb_seqs: (n_seq, seq_len, D)."""
        n_seq, seq_len, D = normal_emb_seqs.shape
        X = normal_emb_seqs.reshape(-1, D)
        lengths = [seq_len] * n_seq
        self.model = hmm.GaussianHMM(
            n_components=self.n_states, covariance_type=self.cov_type,
            n_iter=self.n_iter, random_state=self.random_state, tol=1e-3)
        self.model.fit(X, lengths)
        return self

    def score_sequences(self, emb_seqs):
        """Return per-sequence anomaly score (higher = more anomalous)."""
        scores = []
        for seq in emb_seqs:
            ll = self.model.score(seq)            # log-likelihood
            scores.append(-ll / len(seq))         # length-normalized neg-LL
        return np.asarray(scores)

    def running_loglik(self, seq):
        """
        Cumulative per-prefix log-likelihood for latency analysis:
        returns array of length seq_len where entry t = logL(seq[:t+1]).
        """
        return np.array([self.model.score(seq[:t + 1]) for t in range(len(seq))])


# ----------------------------------------------------------------------------
# Full proposed model wrapper
# ----------------------------------------------------------------------------
class ProposedModel:
    def __init__(self, fs=12000, n_submodules=12, n_states=2,
                 nu=0.1, random_state=0):
        self.fs = fs
        self.fe = EnsembleFeatureExtractor(
            n_submodules=n_submodules, fs=fs, nu=nu, random_state=random_state)
        self.ghmm = GHMMDetector(n_states=n_states, random_state=random_state)

    def fit(self, normal_sequences):
        # train feature extractor on all normal segments
        n_seq, seq_len, seg_len = normal_sequences.shape
        segs = normal_sequences.reshape(-1, seg_len)
        self.fe.fit(segs)
        emb = self.fe.transform_sequences(normal_sequences)
        self.ghmm.fit(emb)
        return self

    def score(self, sequences):
        emb = self.fe.transform_sequences(sequences)
        return self.ghmm.score_sequences(emb)

    def embed(self, sequences):
        return self.fe.transform_sequences(sequences)


# ----------------------------------------------------------------------------
# Hybrid energy-aware variant (this study's methodological contribution)
# ----------------------------------------------------------------------------
def _log_band_energy(segment, fs, n_bands=4):
    """Coarse log-energy in `n_bands` linear frequency bands + total log-energy.
    This is the cue the L1-normalized histograms discard. Returned as an
    (n_bands+1,) vector. NOT L1-normalized -> retains absolute-energy info."""
    freq, mag = amplitude_spectrum(segment, fs)
    power = mag ** 2
    edges = np.linspace(0, fs / 2.0, n_bands + 1)
    feats = []
    for i in range(n_bands):
        m = (freq >= edges[i]) & (freq < edges[i + 1])
        feats.append(np.log10(power[m].sum() + 1e-12))
    feats.append(np.log10(power.sum() + 1e-12))          # total log-energy
    return np.asarray(feats)


class HybridProposed:
    """Energy-aware repair of the ensemble-histogram + GHMM pipeline.

    Two fusion modes:
      mode="concat"  -> append a per-segment log-band-energy vector to the
                        gain-invariant OC-SVM distance embedding BEFORE the GHMM.
                        The GHMM then models normal joint (shape, energy) dynamics.
      mode="latefuse" -> keep the original shape-only GHMM score, and add a
                        standardized global-energy OC-SVM score. Final anomaly
                        score = z(shape_score) + w * z(energy_score).

    "concat" is the primary contribution; it retains the histogram ensemble's
    gain-invariance for the SHAPE channel while restoring an explicit energy
    channel, so the detector is no longer energy-blind.
    """
    def __init__(self, fs=12000, n_submodules=12, n_states=2, nu=0.1,
                 n_energy_bands=4, mode="concat", latefuse_w=1.0, random_state=0):
        self.fs = fs
        self.mode = mode
        self.n_energy_bands = n_energy_bands
        self.latefuse_w = latefuse_w
        self.fe = EnsembleFeatureExtractor(
            n_submodules=n_submodules, fs=fs, nu=nu, random_state=random_state)
        self.ghmm = GHMMDetector(n_states=n_states, random_state=random_state)
        self._emu = None
        self._esd = None
        # late-fusion energy detector
        self._energy_svm = None
        self._sh_mu = self._sh_sd = self._en_mu = self._en_sd = None

    def _energy_seq(self, sequences):
        """(n_seq, seq_len, seg_len) -> (n_seq, seq_len, n_energy_bands+1)."""
        n_seq, seq_len, seg_len = sequences.shape
        flat = sequences.reshape(-1, seg_len)
        E = np.array([_log_band_energy(s, self.fs, self.n_energy_bands) for s in flat])
        return E.reshape(n_seq, seq_len, -1)

    def _augmented_emb(self, sequences):
        shape_emb = self.fe.transform_sequences(sequences)          # (n,L,D)
        E = self._energy_seq(sequences)                             # (n,L,b+1)
        En = (E - self._emu) / (self._esd + 1e-9)                   # standardize energy
        return np.concatenate([shape_emb, En], axis=2)

    def fit(self, normal_sequences):
        segs = normal_sequences.reshape(-1, normal_sequences.shape[-1])
        self.fe.fit(segs)
        if self.mode == "concat":
            E = self._energy_seq(normal_sequences)
            flatE = E.reshape(-1, E.shape[-1])
            self._emu, self._esd = flatE.mean(0), flatE.std(0)
            self.ghmm.fit(self._augmented_emb(normal_sequences))
        else:  # latefuse
            self.ghmm.fit(self.fe.transform_sequences(normal_sequences))
            from sklearn.svm import OneClassSVM
            flatE = self._energy_seq(normal_sequences)
            flatE = flatE.reshape(len(normal_sequences), -1)        # per-seq energy summary
            self._energy_svm = OneClassSVM(kernel="rbf", nu=0.1, gamma="scale").fit(flatE)
            sh = self.ghmm.score_sequences(self.fe.transform_sequences(normal_sequences))
            en = -self._energy_svm.decision_function(flatE)
            self._sh_mu, self._sh_sd = sh.mean(), sh.std()
            self._en_mu, self._en_sd = en.mean(), en.std()
        return self

    def score(self, sequences):
        if self.mode == "concat":
            return self.ghmm.score_sequences(self._augmented_emb(sequences))
        sh = self.ghmm.score_sequences(self.fe.transform_sequences(sequences))
        E = self._energy_seq(sequences).reshape(len(sequences), -1)
        en = -self._energy_svm.decision_function(E)
        z_sh = (sh - self._sh_mu) / (self._sh_sd + 1e-9)
        z_en = (en - self._en_mu) / (self._en_sd + 1e-9)
        return z_sh + self.latefuse_w * z_en
