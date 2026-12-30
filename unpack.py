"""Unpacks archives/*.tar.xz into runs/ and checks every archive against archives/SHA256SUMS.   python unpack.py"""
import hashlib
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
for line in (HERE / "archives/SHA256SUMS").read_text().splitlines():
    digest, name = line.split()
    f = HERE / "archives" / name
    if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{name}: checksum differs, download it again")
    with tarfile.open(f) as t:
        t.extractall(HERE, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    print("unpacked", name)
