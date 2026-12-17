"""Download public datasets into gitignored data/agentic_layer/external/.

Does not run evaluations. The NASA archive is downloaded only with --nasa.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "data" / "agentic_layer" / "external"

SOURCES = {
    "secom.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom.data",
    "secom_labels.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom_labels.data",
    "nasa_battery.zip": "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip",
}


def _fetch(name: str, url: str) -> None:
    path = DEST / name
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(path.suffix + ".sha256").write_text(digest + "\n", encoding="utf-8")
    print(f"{name}: {path} bytes={path.stat().st_size} sha256={digest[:16]}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--nasa", action="store_true", help="Also download the NASA battery zip")
    args = parser.parse_args()
    names = ["secom.data", "secom_labels.data"]
    if args.nasa:
        names.append("nasa_battery.zip")
    for name in names:
        _fetch(name, SOURCES[name])


if __name__ == "__main__":
    main()
