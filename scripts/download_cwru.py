#!/usr/bin/env python3
"""
Download the CWRU drive-end bearing subset used in this study.

Source: public GitHub mirror of the Case Western Reserve University Bearing
Data Center (12 kHz drive-end signals).
    https://github.com/s-whynot/CWRU-dataset

We use 4 normal files (loads 0-3) and 24 fault files (inner-race + ball,
severities 7/14/21 mils, loads 0-3). Files are .mat; the signal is the array
whose key ends in '_DE_time' (drive-end accelerometer), fs = 12000 Hz.

Usage:
    python scripts/download_cwru.py --out data/cwru
No API key required. ~105 MB.
"""
import argparse, os, urllib.request, sys

RAW = "https://raw.githubusercontent.com/s-whynot/CWRU-dataset/main/"

# (relative path in the mirror, local name). The mirror organizes files by
# sampling rate and location. These 28 files reproduce data/cwru_signals.npz.
FILES = {
    # --- Normal baseline, loads 0-3 ---
    "Normal/97.mat":  "97_Normal_L0.mat",
    "Normal/98.mat":  "98_Normal_L1.mat",
    "Normal/99.mat":  "99_Normal_L2.mat",
    "Normal/100.mat": "100_Normal_L3.mat",
}
# Fault files: 12k Drive End, inner-race (IR) and ball (B), 3 severities x 4 loads.
# File-number ranges follow the CWRU numbering documented in the mirror README.
IR = {"007": [105,106,107,108], "014": [169,170,171,172], "021": [209,210,211,212]}
B  = {"007": [118,119,120,121], "014": [185,186,187,188], "021": [222,223,224,225]}
for sev, nums in IR.items():
    for load, n in enumerate(nums):
        FILES[f"12k_Drive_End/{n}.mat"] = f"{n}_IR{sev}_L{load}.mat"
for sev, nums in B.items():
    for load, n in enumerate(nums):
        FILES[f"12k_Drive_End/{n}.mat"] = f"{n}_B{sev}_L{load}.mat"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/cwru")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ok = 0
    for rel, local in FILES.items():
        dst = os.path.join(args.out, local)
        if os.path.exists(dst):
            ok += 1; continue
        url = RAW + rel
        try:
            urllib.request.urlretrieve(url, dst)
            ok += 1
            print(f"[{ok}/{len(FILES)}] {local}")
        except Exception as e:
            print(f"FAILED {url}: {e}", file=sys.stderr)
    print(f"Done: {ok}/{len(FILES)} files in {args.out}")
    print("Note: file numbering may vary by mirror; verify keys end in '_DE_time'.")


if __name__ == "__main__":
    main()
