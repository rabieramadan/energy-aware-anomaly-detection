#!/usr/bin/env python3
"""Build the preprocessed seqbanks from raw downloaded data.

The repo SHIPS the seqbanks under data/seqbanks/ so you can reproduce every
result without this step. Run this only if you want to regenerate them from the
raw .mat / .wav files (after running the scripts/download_*.py downloaders).

A "seqbank" is an .npz of shape (n_sequences, SEQ_LEN, SEG_LEN) float arrays,
one per class, that the pipeline consumes directly.

    CWRU:      data/cwru/*.mat        -> data/seqbanks/cwru_seqbank.npz
    MIMII:     data/mimii/*.wav       -> data/seqbanks/mimii_seqbank.npz
    Paderborn: data/paderborn/extracted/<CODE>/*.mat -> paderborn_seqbank.npz
                                                     -> paderborn_allcond.npz

Usage:
    python scripts/build_seqbanks.py --dataset cwru
    python scripts/build_seqbanks.py --dataset paderborn
"""
import os, sys, glob, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_AFFINITY", "disabled")
import numpy as np
import scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from pipeline import make_sequences  # noqa: E402

SEQ = os.path.join(ROOT, "data", "seqbanks")
os.makedirs(SEQ, exist_ok=True)


def build_cwru(n_per=150):
    """CWRU 12k drive-end. SEG_LEN=512, SEQ_LEN=16.
    norm_train=250 seq, norm_test=150 seq from Normal files; each IR/B x
    007/014/021 fault -> 150 seq. Signal key ends in '_DE_time'."""
    SEG, L, FS = 512, 16, 12000
    d = os.path.join(ROOT, "data", "cwru")

    def load(fp):
        m = sio.loadmat(fp)
        k = [k for k in m if k.endswith("_DE_time")]
        return m[k[0]].ravel().astype(np.float64) if k else None

    rng = np.random.default_rng(0)
    normals = [load(f) for f in sorted(glob.glob(os.path.join(d, "*Normal*.mat")))]
    normals = [x for x in normals if x is not None]
    cat = np.concatenate(normals)
    bank = {"norm_train": make_sequences(cat, SEG, L, 250, rng),
            "norm_test": make_sequences(cat, SEG, L, 150, rng)}
    for fp in sorted(glob.glob(os.path.join(d, "*_IR*.mat")) +
                     glob.glob(os.path.join(d, "*_B*.mat"))):
        x = load(fp)
        if x is None:
            continue
        base = os.path.basename(fp)
        # name -> {IR,B}_{007,014,021} ; keep first per (type,sev)
        for tok in ("IR007", "IR014", "IR021", "B007", "B014", "B021"):
            if tok in base:
                key = tok[:-3] + "_" + tok[-3:]  # IR_007
                if key not in bank:
                    bank[key] = make_sequences(x, SEG, L, n_per, rng)
                break
    out = os.path.join(SEQ, "cwru_seqbank.npz")
    np.savez_compressed(out, **bank)
    print("wrote", out, {k: v.shape for k, v in bank.items()})


def build_paderborn(n_per_file=3):
    """Paderborn 64 kHz vibration_1. SEG_LEN=2048, SEQ_LEN=16, condition
    N09_M07_F10. norm_train=K001+K002, norm_test=K003, 7 damaged bearings."""
    SEG, L, FS, OPCON = 2048, 16, 64000, "N09_M07_F10"
    d = os.path.join(ROOT, "data", "paderborn", "extracted")
    meta = {"K001": ("healthy",), "K002": ("healthy",), "K003": ("healthy",),
            "KI04": ("inner", 1), "KI18": ("inner", 2), "KI16": ("inner", 3),
            "KA22": ("outer", 1), "KA16": ("outer", 2),
            "KB23": ("combined", 2), "KB24": ("combined", 3)}

    def load_vib(fp):
        m = sio.loadmat(fp, squeeze_me=True, struct_as_record=False)
        key = [k for k in m if not k.startswith("__")][0]
        s = m[key]
        Y = s.Y
        for ch in Y:
            if str(getattr(ch, "Name", "")) == "vibration_1":
                return np.asarray(ch.Data, dtype=np.float64).ravel()
        return None

    def bearing_seqs(code, seed):
        rng = np.random.default_rng(seed)
        files = sorted(glob.glob(os.path.join(d, code, f"{OPCON}_{code}_*.mat")))
        out = []
        for fp in files:
            x = load_vib(fp)
            if x is not None and len(x) >= SEG * L:
                out.append(make_sequences(x, SEG, L, n_per_file, rng))
        return np.concatenate([o for o in out if len(o)], axis=0) if out else np.empty((0, L, SEG))

    bank = {"norm_train": np.concatenate([bearing_seqs("K001", 10), bearing_seqs("K002", 11)]),
            "norm_test": bearing_seqs("K003", 12)}
    for code, m in meta.items():
        if m[0] == "healthy":
            continue
        bank[code] = bearing_seqs(code, 20 + hash(code) % 100)
    out = os.path.join(SEQ, "paderborn_seqbank.npz")
    np.savez_compressed(out, **bank)
    json.dump({"FS": FS, "SEG_LEN": SEG, "SEQ_LEN": L, "opcon": OPCON,
               "bearing_meta": {k: list(v) for k, v in meta.items()}},
              open(os.path.join(ROOT, "data", "paderborn_config.json"), "w"), indent=2)
    print("wrote", out, {k: v.shape for k, v in bank.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cwru", "paderborn"])
    a = ap.parse_args()
    {"cwru": build_cwru, "paderborn": build_paderborn}[a.dataset]()
    print("Note: MIMII seqbank is built inside download_mimii.py post-processing; "
          "the shipped mimii_seqbank.npz already contains it.")


if __name__ == "__main__":
    main()
