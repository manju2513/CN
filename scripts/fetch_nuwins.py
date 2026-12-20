"""Download the public NUWiNS handover dataset file used in M3 (Zenodo 10.5281/zenodo.23677824, CC BY 4.0),
check its SHA-256 against the value pinned here, and extract it with tarfile's 'data' filter (no absolute paths,
links or devices).

usage: python scripts/fetch_nuwins.py [--dest data_external/nuwins] [--file trip2_2023_all_df.tar.gz]

The extracted pickle is untrusted data: read it only via phase5/safe_pickle.py, as
scripts/phase5_m3_extract_nuwins.py does. Default file: trip2_2023_all_df.tar.gz (about 222 MB compressed,
7.8 GB extracted).
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
import tarfile
import urllib.request

RECORD = "https://zenodo.org/records/23677824/files/{name}?download=1"
SHA256 = {   # copied from the record's SHA256SUMS.txt and checked on download (2026-12)
    "trip2_2023_all_df.tar.gz": "74844795ad0d8986e2d0c5675938224ff2a7a1867d6e8adf84885df66b45f05f",
    "processed_bundle_medium.tar.gz": "8d9a4a3b990f16f6650974207e469ed14538167117facad81beefaa66b12a3eb",
}


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data_external/nuwins")
    ap.add_argument("--file", default="trip2_2023_all_df.tar.gz", choices=sorted(SHA256))
    a = ap.parse_args()
    dest = pathlib.Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    arc = dest / a.file
    if not arc.exists():
        print(f"downloading {a.file} from Zenodo record 23677824 ...")
        urllib.request.urlretrieve(RECORD.format(name=a.file), arc)
    got = sha256(arc)
    if got != SHA256[a.file]:
        sys.exit(f"SHA-256 mismatch for {arc}: {got} (expected {SHA256[a.file]}); file left in place, not extracted")
    print(f"SHA-256 ok: {got}")
    with tarfile.open(arc) as t:      # trip2 holds a single pickle, trip2_2023_all_df.pkl
        t.extractall(dest, filter="data")
    print(f"extracted into {dest}")


if __name__ == "__main__":
    main()
