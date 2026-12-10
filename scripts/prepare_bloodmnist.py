"""Download BloodMNIST (224 x 224) and write the subset used in the paper.

Immature granulocytes (positive, MedMNIST label 3) and neutrophils (negative, label 6) are pooled
over the official train, validation, and test splits. With a seeded generator (seed 42), 546
neutrophils and 106 immature granulocytes are drawn, in this order, and resized to 40 x 40 pixels
(LANCZOS). The images go to data/bloodmnist/images/<class>/<class>_<index>.png, where <index> is
the position in the pooled arrays. Then run the split configuration:

    python -m scripts.prepare_bloodmnist
    python -m src.main configs/data/bloodmnist-splits.yaml

Needs only numpy and Pillow. The download (about 1.5 GB) is checked against the MD5 published by
MedMNIST v3.0.2 (Yang et al., Scientific Data 2023). An interrupted download resumes; a file
downloaded by hand to data/bloodmnist/bloodmnist_224.npz is used if its MD5 matches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://zenodo.org/records/10519652/files/bloodmnist_224.npz?download=1"
MD5 = "b718ff6835fcbdb22ba9eacccd7b2601"
SPLITS = ("train", "val", "test")
CLASSES = (
    ("neutrophil", 6, 546),
    ("immature_granulocytes", 3, 106),
)  # (name, MedMNIST label, count), drawn in this order
SEED = 42
SIZE = 40


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(npz: Path, retries: int = 30) -> None:
    """Download to <npz>.part, resuming after a stall or a dropped connection, then check the MD5."""
    if npz.exists() and md5(npz) == MD5:
        return
    npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz.with_suffix(".part")
    print(f"downloading {URL} -> {npz}")
    for attempt in range(retries):
        done = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={done}-"} if done else {}
        try:
            with urllib.request.urlopen(
                urllib.request.Request(URL, headers=headers), timeout=60
            ) as r:
                if (
                    done and r.status != 206
                ):  # the server ignored the range: start again
                    done = 0
                length = int(r.headers.get("Content-Length", -1))
                with tmp.open("ab" if done else "wb") as f:
                    shutil.copyfileobj(r, f)
            size = tmp.stat().st_size
            if (
                length < 0 or size == done + length
            ):  # complete (without a length, the MD5 decides)
                break
            print(
                f"connection closed at {size} of {done + length} bytes; retry {attempt + 1}"
            )
        except (OSError, urllib.error.URLError) as e:
            print(f"interrupted ({e}); retry {attempt + 1}")
        time.sleep(5)
    else:
        raise SystemExit(
            f"download failed; download {URL} to {npz} by hand and run again"
        )
    if md5(tmp) != MD5:
        tmp.unlink()
        raise SystemExit(f"MD5 mismatch for {tmp}: expected {MD5}")
    tmp.rename(npz)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--npz", type=Path, default=Path("data/bloodmnist/bloodmnist_224.npz")
    )
    p.add_argument("--out-dir", type=Path, default=Path("data/bloodmnist/images"))
    args = p.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} is not empty")
    download(args.npz)
    data = np.load(args.npz)
    images = np.concatenate([data[f"{s}_images"] for s in SPLITS])
    labels = (
        np.concatenate([data[f"{s}_labels"] for s in SPLITS]).reshape(-1).astype(int)
    )
    rng = np.random.default_rng(SEED)
    record = {
        "source": URL,
        "md5": MD5,
        "pooled_splits": list(SPLITS),
        "seed": SEED,
        "size": SIZE,
        "classes": {},
    }
    for name, label, count in CLASSES:
        picked = np.where(labels == label)[0]
        rng.shuffle(picked)
        picked = picked[:count]
        out = args.out_dir / name
        out.mkdir(parents=True, exist_ok=True)
        for j in picked:
            img = (
                Image.fromarray(images[j])
                .convert("RGB")
                .resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            )
            img.save(out / f"{name}_{int(j):06d}.png")
        record["classes"][name] = {
            "medmnist_label": label,
            "available": int((labels == label).sum()),
            "written": count,
        }
    (args.out_dir / "subset.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record["classes"]))


if __name__ == "__main__":
    main()
