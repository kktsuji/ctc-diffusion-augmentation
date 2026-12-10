"""How close are the synthetic images to the real training images? (pool novelty, Fig. 1 and Section 3.2)

For each dataset and split, in the InceptionV3 (ImageNet) feature space used by the sample selection:
  syn  = distance from each pool image to its nearest real positive training image
  test = distance from each real positive test image to its nearest real positive training image
         (a new real cell: the reference for "as novel as a real image")
  loo  = distance from each real positive training image to its nearest other training positive
Reads the split files and the pools (experiments/generation-*/pools/split{N}/accepted_samples.json, best
first); image paths are relative to --root. Writes per_split.csv, summary.csv, examples_<dataset>.npz, and
examples.png/.pdf (pool ranks 1, 100, 200, 300, 400 of split 0 with their nearest training image, and five
real test images).

    python -m scripts.analysis.novelty [--root .] [--out results/novelty]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.experiments.classifier.models.inceptionv3 import InceptionV3Classifier
from src.utils.data.transforms import get_val_transforms

SETS = {
    "in-house": (
        "data/inhouse/splits/cv_binary_split{n}.json",
        "experiments/generation-inhouse/pools/split{n}",
    ),
    "BloodMNIST": (
        "data/bloodmnist/splits/cv_blood_imgn_neu_split{n}.json",
        "experiments/generation-bloodmnist/pools/split{n}",
    ),
}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TF = get_val_transforms(image_size=299, crop_size=299, normalize="imagenet")


@torch.no_grad()
def feats(model: InceptionV3Classifier, root: Path, paths: list) -> np.ndarray:
    out = []
    for i in range(0, len(paths), 64):
        x = torch.stack(
            [
                cast(torch.Tensor, TF(Image.open(root / p).convert("RGB")))
                for p in paths[i : i + 64]
            ]
        ).to(DEV)
        out.append(model.extract_features(x).cpu().numpy())
    return np.concatenate(out)


def nn_dist(
    a: np.ndarray, b: np.ndarray, exclude_self: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    if exclude_self:
        np.fill_diagonal(d, np.inf)
    return d.min(1), d.argmin(1)


def examples_figure(root: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    rows = ["Synthetic", "Nearest real\n(training)", "Real\n(test)"]
    sets = [
        ("In-house", np.load(out / "examples_in-house.npz")),
        ("BloodMNIST", np.load(out / "examples_BloodMNIST.npz")),
    ]
    fig, axes = plt.subplots(
        3,
        11,
        figsize=(7.09, 2.2),
        gridspec_kw={"width_ratios": [1] * 5 + [0.25] + [1] * 5},
    )
    for k, (name, d) in enumerate(sets):
        c0 = 0 if k == 0 else 6
        cols = [d["syn"], d["nearest"], d["test"]]
        for r in range(3):
            for j in range(5):
                ax = axes[r, c0 + j]
                ax.imshow(
                    np.asarray(Image.open(root / str(cols[r][j])).convert("RGB")),
                    interpolation="nearest",
                )
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_linewidth(0.4)
                if r == 0:
                    ax.set_title(f"rank {int(d['ranks'][j])}", fontsize=6, pad=2)
                if j == 0 and k == 0:
                    ax.set_ylabel(rows[r], fontsize=6.5)
        axes[0, c0 + 2].annotate(
            name,
            (0.5, 1.45),
            xycoords="axes fraction",
            ha="center",
            fontsize=7.5,
            weight="bold",
        )
    for r in range(3):
        axes[r, 5].axis("off")
    fig.subplots_adjust(
        left=0.08, right=0.995, top=0.84, bottom=0.01, wspace=0.06, hspace=0.08
    )
    fig.savefig(out / "examples.png", dpi=300)
    fig.savefig(out / "examples.pdf")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("results/novelty"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model = InceptionV3Classifier(num_classes=2, pretrained=True).to(DEV).eval()
    rows = []
    for ds, (split_t, pool_t) in SETS.items():
        for n in range(10):
            split = json.loads((a.root / split_t.format(n=n)).read_text())
            tr = [e["path"] for e in split["train"] if e["label"] == 1]
            te = [e["path"] for e in split["test"] if e["label"] == 1]
            syn = [
                e["path"]
                for e in json.loads(
                    (a.root / pool_t.format(n=n) / "accepted_samples.json").read_text()
                )["train"]
            ]
            f_tr, f_te, f_syn = (
                feats(model, a.root, tr),
                feats(model, a.root, te),
                feats(model, a.root, syn),
            )
            d_syn, i_syn = nn_dist(f_syn, f_tr)
            d_te, _ = nn_dist(f_te, f_tr)
            d_loo, _ = nn_dist(f_tr, f_tr, exclude_self=True)
            rows.append(
                {
                    "dataset": ds,
                    "split": n,
                    "n_train_pos": len(tr),
                    "n_test_pos": len(te),
                    "n_pool": len(syn),
                    "syn_median": np.median(d_syn),
                    "test_median": np.median(d_te),
                    "loo_median": np.median(d_loo),
                    "syn_best352_median": np.median(d_syn[:352]),
                    "frac_syn_below_test_min": float((d_syn < d_te.min()).mean()),
                    "frac_syn_below_test_p10": float(
                        (d_syn < np.percentile(d_te, 10)).mean()
                    ),
                }
            )
            if n == 0:
                ranks = [0, 99, 199, 299, len(syn) - 1]
                np.savez(
                    a.out / f"examples_{ds}.npz",
                    syn=np.array([str(syn[r]) for r in ranks]),
                    nearest=np.array([tr[i_syn[r]] for r in ranks]),
                    syn_dist=d_syn[ranks],
                    test=np.array(te[:5]),
                    test_dist=d_te[:5],
                    ranks=np.array(ranks) + 1,
                )
            print(
                ds,
                n,
                f"syn {rows[-1]['syn_median']:.3f} test {rows[-1]['test_median']:.3f}",
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "per_split.csv", index=False)
    cols = [
        "syn_median",
        "test_median",
        "loo_median",
        "syn_best352_median",
        "frac_syn_below_test_min",
        "frac_syn_below_test_p10",
    ]
    s = pd.DataFrame(df.groupby("dataset")[cols].agg(["mean", "min", "max"]))
    s.columns = ["_".join(c) for c in s.columns]
    s["ratio_syn_to_test_mean"] = (
        (df.syn_median / df.test_median).groupby(df.dataset).mean()
    )
    s.to_csv(a.out / "summary.csv")
    examples_figure(a.root, a.out)
    print(s.T.round(3).to_string())


if __name__ == "__main__":
    main()
