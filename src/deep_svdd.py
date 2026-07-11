"""Deep SVDD (Ruff et al., ICML 2018): a modern deep one-class detector.

A 1D-convolutional encoder is trained to map normal segments close to a fixed
hypersphere centre c; the anomaly score is the squared distance to c, averaged
over the sequence. Mechanistically distinct from the kernel OC-SVM and the
reconstruction autoencoder. Requires PyTorch (CPU is fine).
"""
import numpy as np


def _enc(seg_len, rep=32):
    import torch, torch.nn as nn
    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1, 16, 8, stride=4, padding=2, bias=False), nn.BatchNorm1d(16), nn.LeakyReLU(0.1),
                nn.Conv1d(16, 32, 8, stride=4, padding=2, bias=False), nn.BatchNorm1d(32), nn.LeakyReLU(0.1),
                nn.AdaptiveAvgPool1d(4), nn.Flatten())
            with torch.no_grad():
                d = self.net(torch.zeros(1, 1, seg_len)).shape[1]
            self.fc = nn.Linear(d, rep, bias=False)
        def forward(self, x): return self.fc(self.net(x))
    return Enc()


class DeepSVDD:
    def __init__(self, seg_len, fs=None, epochs=40, lr=1e-3, batch=256, rep=32, random_state=0):
        self.seg_len = seg_len; self.epochs = epochs; self.lr = lr
        self.batch = batch; self.rep = rep; self.seed = random_state
        self.net = None; self.c = None; self.mu = 0.0; self.sd = 1.0

    def _segs(self, seqs): return seqs.reshape(-1, self.seg_len).astype(np.float32)

    def fit(self, normal_seqs):
        import torch
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        segs = self._segs(normal_seqs)
        self.mu, self.sd = segs.mean(), segs.std() + 1e-8
        X = torch.tensor((segs - self.mu) / self.sd).unsqueeze(1)
        self.net = _enc(self.seg_len, self.rep); self.net.eval()
        with torch.no_grad():
            c = self.net(X).mean(0)
        c[(abs(c) < 1e-6)] = 1e-6
        self.c = c
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-6)
        n = len(X); self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.batch):
                xb = X[perm[i:i + self.batch]]
                opt.zero_grad()
                loss = ((self.net(xb) - self.c) ** 2).sum(dim=1).mean()
                loss.backward(); opt.step()
        return self

    def score(self, seqs):
        import torch
        self.net.eval()
        n_seq, seq_len, _ = seqs.shape
        X = torch.tensor((self._segs(seqs) - self.mu) / self.sd).unsqueeze(1)
        with torch.no_grad():
            d = ((self.net(X) - self.c) ** 2).sum(dim=1).numpy()
        return d.reshape(n_seq, seq_len).mean(axis=1)  # higher = anomalous
