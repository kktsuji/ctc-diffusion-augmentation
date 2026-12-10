#!/usr/bin/env python3
"""Build the BloodMNIST data of the budget sweep (Supplementary Table S3): nested splits per level and one fixed test set.

Does "synthetic images do not outperform upsampling" still hold when the number of real images grows?
At every level N, the generator and the classifier are trained on the same real images.

Design (deterministic given --seed):
  * Pool = official BloodMNIST train + validation splits; test = official test split (disjoint).
  * Test = fixed across levels: all 666 neutrophils + round(666 / RATIO) immature granulocytes.
  * Levels N = number of immature granulocytes (train + validation); neutrophils = round(N * RATIO),
    RATIO = 546 / 106 as in the main BloodMNIST experiments.
  * Nested: per class one permutation; the first v_max go to a validation region and the rest to a
    training region. Level N takes the first v(N) and t(N) of them, so level N is a subset of level 2N.

Writes (under --out, default data/bloodmnist/budget):
  data/{pool,test}/<class>/<class>_<officialsplit>_<idx>.png   (40 x 40, LANCZOS from 224)
  splits/budget_n{N}.json
  levels.json   (counts, generator epochs for the fixed step budget, pool sizes, doses)

Run from the repository root after scripts/prepare_bloodmnist.py has downloaded the npz:
  python -m scripts.prepare_bloodmnist_budget
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

NPZ = Path("data/bloodmnist/bloodmnist_224.npz")
# name -> (MedMNIST label, project label). IG = abnormal (1), neutrophil = hard negative (0).
CLASSES = {"neutrophil": (6, 0), "immature_granulocytes": (3, 1)}
MINORITY = "immature_granulocytes"
MAJORITY = "neutrophil"
RATIO = 546 / 106  # as in the main BloodMNIST experiments
LEVELS = [64, 128, 256, 512]
VAL_FRACTION = 0.15
SIZE = 40

# Generator: fixed optimizer-step budget = the generator of the main experiments
# (200 epochs x ceil(442 / batch 8) = 200 x 56 = 11,200 steps). Epochs are derived per
# level; validation / image-logging intervals are scaled so every level validates
# (and can pick best_model) the same ~8 times.
REF_EPOCHS, REF_TRAIN, ADM_BATCH, REF_VAL_EVERY = 200, 442, 8, 25
REF_STEPS = REF_EPOCHS * math.ceil(REF_TRAIN / ADM_BATCH)

# Classifier doses, relative to the level's real minority TRAIN count.
DOSES = {"d1x": 1, "d4x": 4}
SELECT_PERCENTILE = 80  # the selection keeps the best 80%, as in the main experiments


def _save(img: np.ndarray, path: Path) -> None:
    im = (
        Image.fromarray(img)
        .convert("RGB")
        .resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    )
    im.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=Path("data/bloodmnist/budget"))
    ap.add_argument("--npz", type=Path, default=NPZ)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="rebuild even if data/ exists")
    args = ap.parse_args()

    data_dir = args.out / "data"
    if data_dir.exists() and any(data_dir.rglob("*.png")) and not args.force:
        raise SystemExit(f"{data_dir} already populated; pass --force to rebuild")

    # Materialize every array ONCE: indexing an NpzFile re-decompresses the whole member
    # on every access (12k x 224x224x3 per image -> hours instead of seconds).
    with np.load(args.npz) as f:
        npz = {k: f[k] for k in f.files}
    rng = np.random.default_rng(args.seed)
    n_test_min = round(666 / RATIO)
    max_level = max(LEVELS)

    # ---- per-class pool / test index lists (official split, index) ----
    per_class: dict[str, dict] = {}
    for name, (mlab, _) in CLASSES.items():
        pool = [
            (s, int(i))
            for s in ("train", "val")
            for i in np.where(npz[f"{s}_labels"].ravel() == mlab)[0]
        ]
        test = [
            ("test", int(i)) for i in np.where(npz["test_labels"].ravel() == mlab)[0]
        ]
        per_class[name] = {"pool": pool, "test": test}

    need = {MINORITY: max_level, MAJORITY: round(max_level * RATIO)}
    for name, n in need.items():
        if len(per_class[name]["pool"]) < n:
            raise SystemExit(
                f"{name}: pool {len(per_class[name]['pool'])} < needed {n}"
            )

    # ---- fixed test set ----
    test_pick = {
        MAJORITY: per_class[MAJORITY]["test"],
        MINORITY: [
            per_class[MINORITY]["test"][j]
            for j in rng.permutation(len(per_class[MINORITY]["test"]))[:n_test_min]
        ],
    }

    # ---- nested val/train regions ----
    regions: dict[str, tuple[list, list]] = {}
    for name in CLASSES:
        pool = per_class[name]["pool"]
        perm = [pool[j] for j in rng.permutation(len(pool))]
        n_max = need[name]
        v_max = round(VAL_FRACTION * n_max)
        regions[name] = (perm[:v_max], perm[v_max:n_max])

    # ---- materialize PNGs (only what any level or the test set uses) ----
    def png_path(kind: str, name: str, split: str, idx: int) -> Path:
        return data_dir / kind / name / f"{name}_{split}_{idx:06d}.png"

    written = 0
    for name in CLASSES:
        (data_dir / "pool" / name).mkdir(parents=True, exist_ok=True)
        (data_dir / "test" / name).mkdir(parents=True, exist_ok=True)
        val_r, train_r = regions[name]
        for split, idx in val_r + train_r:
            _save(npz[f"{split}_images"][idx], png_path("pool", name, split, idx))
            written += 1
        for split, idx in test_pick[name]:
            _save(npz["test_images"][idx], png_path("test", name, split, idx))
            written += 1

    def entry(kind: str, name: str, split: str, idx: int) -> dict:
        return {
            "path": png_path(kind, name, split, idx).as_posix(),
            "label": CLASSES[name][1],
        }

    test_entries = [entry("test", n, s, i) for n in CLASSES for s, i in test_pick[n]]

    # ---- per-level split files + levels.json ----
    splits_dir = args.out / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    levels_meta = []
    for N in LEVELS:
        counts = {}
        train, val = [], []
        for name in CLASSES:
            n_c = N if name == MINORITY else round(N * RATIO)
            v_c = round(VAL_FRACTION * n_c)
            t_c = n_c - v_c
            val_r, train_r = regions[name]
            assert v_c <= len(val_r) and t_c <= len(train_r)
            val += [entry("pool", name, s, i) for s, i in val_r[:v_c]]
            train += [entry("pool", name, s, i) for s, i in train_r[:t_c]]
            counts[name] = {
                "total": n_c + len(test_pick[name]),
                "train": t_c,
                "val": v_c,
                "test": len(test_pick[name]),
            }

        split = {
            "metadata": {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "total_samples": len(train) + len(val) + len(test_entries),
                "train_samples": len(train),
                "val_samples": len(val),
                "test_samples": len(test_entries),
                "classes": {n: lab for n, (_, lab) in CLASSES.items()},
                "class_samples": counts,
                "source_paths": {
                    "pool": (data_dir / "pool").as_posix(),
                    "test": (data_dir / "test").as_posix(),
                },
                "mode": "budget_nested",
                "budget_level": N,
                "ratio": RATIO,
                "val_fraction": VAL_FRACTION,
                "seed": args.seed,
                "pool_official_splits": "train,val",
                "test_official_split": "test",
            },
            "train": train,
            "val": val,
            "test": test_entries,
        }
        sp = splits_dir / f"budget_n{N}.json"
        sp.write_text(json.dumps(split, indent=2), encoding="utf-8")

        n_train = len(train)
        spe = math.ceil(n_train / ADM_BATCH)
        epochs = round(REF_STEPS / spe)
        # same validation spacing in STEPS as the reference (25 epochs x 56 steps = 1,400)
        val_every = max(
            1, round(REF_VAL_EVERY * math.ceil(REF_TRAIN / ADM_BATCH) / spe)
        )
        t_min = counts[MINORITY]["train"]
        doses = {k: m * t_min for k, m in DOSES.items()}
        gen = math.ceil(max(doses.values()) * 100 / SELECT_PERCENTILE)
        levels_meta.append(
            {
                "level": N,
                "split_file": sp.as_posix(),
                "train_total": n_train,
                "train_minority": t_min,
                "train_majority": counts[MAJORITY]["train"],
                "val_minority": counts[MINORITY]["val"],
                "val_majority": counts[MAJORITY]["val"],
                "adm_epochs": epochs,
                "adm_steps": epochs * spe,
                "adm_val_every": val_every,
                "gen_samples": gen,
                "doses": doses,
            }
        )

    levels = {
        "ref_steps": REF_STEPS,
        "adm_batch": ADM_BATCH,
        "select_percentile": SELECT_PERCENTILE,
        "test": {
            MINORITY: len(test_pick[MINORITY]),
            MAJORITY: len(test_pick[MAJORITY]),
        },
        "levels": levels_meta,
    }
    (args.out / "levels.json").write_text(
        json.dumps(levels, indent=2), encoding="utf-8"
    )

    print(f"wrote {written} PNGs under {data_dir}")
    print(
        f"test (fixed): IG {len(test_pick[MINORITY])} / neu {len(test_pick[MAJORITY])}"
    )
    print(
        f"{'N':>4} {'trIG':>5} {'trNeu':>6} {'vIG':>4} {'vNeu':>5} {'epochs':>6} {'steps':>6} {'valEv':>5} {'gen':>5} doses"
    )
    for m in levels_meta:
        print(
            f"{m['level']:>4} {m['train_minority']:>5} {m['train_majority']:>6} {m['val_minority']:>4} "
            f"{m['val_majority']:>5} {m['adm_epochs']:>6} {m['adm_steps']:>6} {m['adm_val_every']:>5} "
            f"{m['gen_samples']:>5} {m['doses']}"
        )


if __name__ == "__main__":
    main()
