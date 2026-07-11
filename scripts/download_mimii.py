#!/usr/bin/env python3
"""
Download the MIMII valve (id_00) subset used in this study.

Source: MIMII Dataset, Zenodo record 3384388 (DOI 10.5281/zenodo.3384388).
    Purohit et al., "MIMII Dataset: Sound Dataset for Malfunctioning Industrial
    Machine Investigation and Inspection", DCASE 2019 (arXiv:1909.09347).

The per-machine ZIPs are large (6.9-10.9 GB each). To avoid downloading a full
ZIP, we stream individual WAV members out of the ZIP central directory using
HTTP range requests (the Zenodo file endpoint supports byte ranges). We fetch
the valve/id_00 normal and abnormal 10 s clips (16 kHz, 8 channels, int16).

Two modes:
  --mode range  (default) : range-request individual WAVs (needs no local disk
                            for the whole ZIP; slower per-file).
  --mode zip              : download the whole 6_dB_valve.zip and unzip locally
                            (needs ~7 GB free; faster if you want everything).

Usage:
    python scripts/download_mimii.py --snr 6 --machine valve --id id_00 \
        --n-normal 140 --n-abnormal 119 --out data/mimii
"""
import argparse, os, io, struct, zlib, sys, urllib.request

ZENODO = "https://zenodo.org/api/records/3384388/files/{name}.zip/content"


def _get_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _get_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def zip_central_dir(url, size):
    """Parse (ZIP64) end-of-central-directory and return member entries."""
    tail = _get_range(url, size - 65557, size - 1)
    # locate ZIP64 EOCD locator
    idx = tail.rfind(b"PK\x06\x07")
    if idx == -1:
        raise RuntimeError("no ZIP64 EOCD locator; use --mode zip")
    z64_off = struct.unpack("<Q", tail[idx + 8: idx + 16])[0]
    z64 = _get_range(url, z64_off, z64_off + 56)
    entries = struct.unpack("<Q", z64[32:40])[0]
    cd_size = struct.unpack("<Q", z64[40:48])[0]
    cd_off = struct.unpack("<Q", z64[48:56])[0]
    cd = _get_range(url, cd_off, cd_off + cd_size - 1)
    members, p = {}, 0
    while p < len(cd) and cd[p:p+4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p+10:p+12])[0]
        comp = struct.unpack("<I", cd[p+20:p+24])[0]
        usize = struct.unpack("<I", cd[p+24:p+28])[0]
        nlen = struct.unpack("<H", cd[p+28:p+30])[0]
        elen = struct.unpack("<H", cd[p+30:p+32])[0]
        clen = struct.unpack("<H", cd[p+32:p+34])[0]
        lho = struct.unpack("<I", cd[p+42:p+46])[0]
        name = cd[p+46:p+46+nlen].decode("utf-8", "replace")
        # ZIP64 extra: resolve 0xFFFFFFFF placeholders
        extra = cd[p+46+nlen:p+46+nlen+elen]
        if lho == 0xFFFFFFFF:
            ep = 0
            while ep < len(extra):
                hid, hsz = struct.unpack("<HH", extra[ep:ep+4]); ep += 4
                if hid == 1:
                    vals = extra[ep:ep+hsz]; off = 0
                    if usize == 0xFFFFFFFF: off += 8
                    if comp == 0xFFFFFFFF: off += 8
                    lho = struct.unpack("<Q", vals[off:off+8])[0]
                ep += hsz
        members[name] = (method, lho)
        p += 46 + nlen + elen + clen
    return members


def fetch_wav(url, method, lho):
    hdr = _get_range(url, lho, lho + 29)
    nlen = struct.unpack("<H", hdr[26:28])[0]
    elen = struct.unpack("<H", hdr[28:30])[0]
    comp = struct.unpack("<I", hdr[18:22])[0]
    data_off = lho + 30 + nlen + elen
    raw = _get_range(url, data_off, data_off + comp - 1)
    if method == 8:
        return zlib.decompress(raw, -15)
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=int, default=6)          # 6, 0, or -6
    ap.add_argument("--machine", default="valve")
    ap.add_argument("--id", default="id_00")
    ap.add_argument("--n-normal", type=int, default=140)
    ap.add_argument("--n-abnormal", type=int, default=119)
    ap.add_argument("--out", default="data/mimii")
    ap.add_argument("--mode", choices=["range", "zip"], default="range")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tag = f"{args.snr}_dB_{args.machine}" if args.snr >= 0 else f"-6_dB_{args.machine}"
    name = tag if args.snr != 6 else f"6_dB_{args.machine}"
    url = ZENODO.format(name=name)

    if args.mode == "zip":
        print("Downloading full ZIP (large). Consider --mode range.")
        urllib.request.urlretrieve(url, os.path.join(args.out, name + ".zip"))
        print("Unzip manually and pick", f"{args.machine}/{args.id}/{{normal,abnormal}}/*.wav")
        return

    size = _get_size(url)
    members = zip_central_dir(url, size)
    want = lambda kind: sorted(k for k in members
                               if f"{args.machine}/{args.id}/{kind}/" in k and k.endswith(".wav"))
    picks = want("normal")[:args.n_normal] + want("abnormal")[:args.n_abnormal]
    print(f"{len(picks)} WAVs to fetch from {name}.zip ({size/1e9:.1f} GB archive)")
    for i, k in enumerate(picks, 1):
        method, lho = members[k]
        rel = k.split(f"{args.id}/")[-1].replace("/", "_")  # normal_00000000.wav
        dst = os.path.join(args.out, f"{args.id}_{rel}")
        if os.path.exists(dst):
            continue
        try:
            wav = fetch_wav(url, method, lho)
            with open(dst, "wb") as f:
                f.write(wav)
            if i % 20 == 0:
                print(f"[{i}/{len(picks)}]")
        except Exception as e:
            print(f"retry needed {k}: {e}", file=sys.stderr)
    print("Done ->", args.out)


if __name__ == "__main__":
    main()
