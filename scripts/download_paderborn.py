#!/usr/bin/env python3
"""
Download and extract the Paderborn bearing RAR archives used in this study.

Source: Paderborn University KAt DataCenter Bearing DataSet (Lessmeier et al.,
PHM Society 2016, DOI 10.36001/phme.2016.v3i1.1577).
    https://groups.uni-paderborn.de/kat/BearingDataCenter/<CODE>.rar

Bearings used (all REAL accelerated-lifetime fatigue damage; no artificial
defects):
    Healthy:  K001, K002, K003
    Inner:    KI04 (ext1), KI18 (ext2), KI16 (ext3)
    Outer:    KA22 (ext1), KA16 (ext2)
    Combined: KB23 (ext2), KB24 (ext3)

Each archive is ~160-190 MB (RAR4). Extraction needs `bsdtar` (libarchive) or
`unrar`. File naming inside: N{speed}_M{torque}_F{force}_{code}_{run}.mat,
80 recordings/bearing across 4 operating conditions. We use the accelerometer
channel `vibration_1` (256823 samples ~ 4 s at 64 kHz).

Usage:
    python scripts/download_paderborn.py --out data/paderborn
Requires network access to groups.uni-paderborn.de (may need allowlisting).
"""
import argparse, os, subprocess, shutil, sys, urllib.request

BASE = "https://groups.uni-paderborn.de/kat/BearingDataCenter/{code}.rar"
CODES = ["K001", "K002", "K003",           # healthy
         "KI04", "KI18", "KI16",           # inner-race, extents 1-3
         "KA22", "KA16",                    # outer-race, extents 1-2
         "KB23", "KB24"]                    # combined, extents 2-3


def extract(rar, dest):
    os.makedirs(dest, exist_ok=True)
    tool = shutil.which("bsdtar") or shutil.which("unrar") or shutil.which("7z")
    if tool is None:
        print("No bsdtar/unrar/7z found; install libarchive-tools.", file=sys.stderr)
        return False
    if "bsdtar" in tool:
        cmd = [tool, "-xf", rar, "-C", dest]
    elif "unrar" in tool:
        cmd = [tool, "x", "-y", rar, dest + os.sep]
    else:
        cmd = [tool, "x", f"-o{dest}", "-y", rar]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/paderborn")
    ap.add_argument("--codes", nargs="*", default=CODES)
    args = ap.parse_args()
    rar_dir = os.path.join(args.out, "rar")
    ext_dir = os.path.join(args.out, "extracted")
    os.makedirs(rar_dir, exist_ok=True)
    for code in args.codes:
        rar = os.path.join(rar_dir, code + ".rar")
        if not os.path.exists(rar):
            print(f"Downloading {code}.rar ...")
            try:
                urllib.request.urlretrieve(BASE.format(code=code), rar)
            except Exception as e:
                print(f"FAILED {code}: {e}", file=sys.stderr); continue
        if extract(rar, os.path.join(ext_dir, code)):
            print(f"Extracted {code}")
        else:
            print(f"Extraction failed for {code}", file=sys.stderr)
    print("Done ->", ext_dir)


if __name__ == "__main__":
    main()
