"""Draw the synthetic images of the random-selection arms (`*__rand-d4`) from a generation run.

    python -m scripts.build_random_pool GENERATED_DIR OUT --split N [--n 300] [--expect 500]

GENERATED_DIR is the generated/ folder of split N's generation run, OUT the pool file the classifiers read
(e.g. experiments/generation-inhouse/pools/splitN/random_samples.json). Run from the repository root.

The candidates are the generated images sample_*.png in name order (the grid image generated_samples.png is
not a candidate). random.Random(f"random-select-split{N}").sample(candidates, n) draws n of them uniformly
at random, and OUT lists them in draw order, with paths relative to the repository root. The draw depends
only on N and the number of candidates, so the same generated images give the same pool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path


def draw(files: list[Path], split: int, n: int) -> list[Path]:
    """The n images of the random-selection arm of split `split`, in draw order."""
    return random.Random(f"random-select-split{split}").sample(sorted(files), n)


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("generated", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--n", type=int, default=300)
    p.add_argument(
        "--expect", type=int, help="fail unless there are exactly this many candidates"
    )
    a = p.parse_args()
    files = sorted(a.generated.glob("sample_*.png"))
    if a.expect is not None and len(files) != a.expect:
        raise SystemExit(f"{len(files)} candidates, expected {a.expect}")
    if len(files) < a.n:
        raise SystemExit(f"{len(files)} candidates, fewer than {a.n}")
    root = Path.cwd().absolute()
    rel = [Path(os.path.relpath(f.absolute(), root)).as_posix() for f in files]
    if any(r.startswith("../") for r in rel):
        raise SystemExit("GENERATED_DIR must lie inside the repository")
    rel_of = dict(zip(files, rel))
    listing = "".join(
        f"{f.name} {hashlib.sha256(f.read_bytes()).hexdigest()}\n" for f in files
    )
    drawn = draw(files, a.split, a.n)
    data = {
        "metadata": {
            "classes": {"abnormal": 1},
            "selection_mode": "random",
            "seed": f"random-select-split{a.split}",
            "n_candidates": len(files),
            "n_selected": a.n,
            "candidates_sha256": hashlib.sha256(listing.encode()).hexdigest(),
        },
        "train": [{"path": rel_of[f], "label": 1} for f in drawn],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"{a.out}: {a.n} of {len(files)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
