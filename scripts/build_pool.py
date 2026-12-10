"""Turn a selection run's accepted_samples.json into the pool the classifiers read.

    python -m scripts.build_pool SELECTION GENERATED_DIR OUT [--cleanup] [--expect N]

SELECTION is reports/accepted_samples.json of a selection run, GENERATED_DIR the generated/ folder it
ranked, OUT the pool file (may equal SELECTION; the selection is then kept as accepted_samples.raw.json).
Run from the repository root.

1. With --cleanup (BloodMNIST): drop the grid image generated_samples.png (the generation run writes it
   next to the samples, so it is a candidate of the selection), drop duplicate paths (keeping the lowest
   score), rank by (score, path), and keep the top ceil(n_generated * selection_value / 100), where
   n_generated counts sample_*.png. Without --cleanup (in-house), the selection is kept as it is.
2. Image paths go from absolute (as the selection wrote them) to relative to the repository root.
Entry order, labels, and scores are otherwise unchanged. Every image must exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

GRID = "generated_samples.png"


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("selection", type=Path)
    p.add_argument("generated", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cleanup", action="store_true")
    p.add_argument(
        "--expect", type=int, help="fail unless the pool has exactly this many images"
    )
    a = p.parse_args()
    raw_path = a.selection.with_name("accepted_samples.raw.json")
    src = (
        raw_path
        if a.out.resolve() == a.selection.resolve() and raw_path.exists()
        else a.selection
    )
    raw = src.read_bytes()
    data = json.loads(raw)
    meta, entries = data["metadata"], data["train"]
    if a.cleanup:
        n_gen = len(list(a.generated.glob("sample_*.png")))
        cutoff = math.ceil(n_gen * meta["selection_value"] / 100)
        best: dict[str, dict] = {}
        for e in entries:
            if Path(e["path"]).name == GRID:
                continue
            if e["path"] not in best or e["score"] < best[e["path"]]["score"]:
                best[e["path"]] = e
        entries = sorted(best.values(), key=lambda e: (e["score"], e["path"]))[:cutoff]
        meta["cleanup"] = {
            "rule": "drop grid image and duplicates, rank by (score, path), keep ceil(n * value / 100)",
            "n_generated": n_gen,
            "kept": len(entries),
        }
    root = Path.cwd().resolve()
    for e in entries:
        path = Path(e["path"])
        if path.is_absolute():
            e["path"] = path.resolve().relative_to(root).as_posix()
        if not (root / e["path"]).exists():
            raise SystemExit(f"missing image {e['path']}")
    if a.expect is not None and len(entries) != a.expect:
        raise SystemExit(f"{len(entries)} images, expected {a.expect}")
    meta["path_remap"] = {
        "relative_to": "repository root",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
    }
    data["train"] = entries
    if a.out.resolve() == a.selection.resolve() and not raw_path.exists():
        raw_path.write_bytes(raw)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2))
    print(f"{a.out}: {len(entries)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
