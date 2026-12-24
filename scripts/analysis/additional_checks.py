"""Supplementary Table S4: three additional checks that address limitations of the paper.

  A  synthetic dK - upsampling that adds as many duplicated positives (`*__usadd-dK`), K = 1 to 3, and that
     upsampling - upsampling to balance the classes, at the same depth, for all five cells
  B  synthetic d4 - upsampling, both training all layers at a learning rate of 1e-5 (`ft-full__d4`, `ft-full__us`)
  C  d4 with 300 of the 500 generated images drawn at random (`*__rand-d4`) - d4 with the best 300, and
     - upsampling at the same depth (ResNet50, both datasets)

Same statistics as scripts.analysis.comparisons (split-level means over the five seeds, corrected resampled
t-test). Output: <out>/additional_checks.csv.

    python -m scripts.analysis.additional_checks [--root .] [--out results]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.analysis.comparisons import CELLS, SPLIT_FILES, Runs, stats_row

METRICS = ["pr_auc", "f1_1", "recall_1", "balanced_accuracy"]
D3 = ["d1", "d2", "d3"]


def comparisons() -> list[dict]:
    out = []
    for name, c in CELLS.items():
        exp, us_arm = c["oneliners"]["upsampling"]
        depth = us_arm.removesuffix("__us")
        us = (exp, us_arm)
        for d in D3:
            usadd = (exp, f"{depth}__usadd-{d}")
            out.append(
                dict(
                    family="A",
                    contrast="synth - usadd",
                    cell=name,
                    dose=d,
                    ref=usadd,
                    treat=c["synth"][d],
                )
            )
            out.append(
                dict(
                    family="A",
                    contrast="usadd - us",
                    cell=name,
                    dose=d,
                    ref=us,
                    treat=usadd,
                )
            )
        out.append(
            dict(
                family="B",
                contrast="full synth d4 - full us",
                cell=name,
                dose="d4",
                ref=(exp, "ft-full__us"),
                treat=(exp, "ft-full__d4"),
            )
        )
        if exp in ("inhouse-resnet50", "bloodmnist-resnet50"):
            rand = (exp, f"{depth}__rand-d4")
            out.append(
                dict(
                    family="C",
                    contrast="random d4 - ranked d4",
                    cell=name,
                    dose="d4",
                    ref=c["synth"]["d4"],
                    treat=rand,
                )
            )
            out.append(
                dict(
                    family="C",
                    contrast="random d4 - us",
                    cell=name,
                    dose="d4",
                    ref=us,
                    treat=rand,
                )
            )
    return out


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="folder holding experiments/ and data/",
    )
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    R = Runs(a.root)
    rho = {k: R.ratio(k) for k in SPLIT_FILES}
    rows = []
    for c in comparisons():
        data = CELLS[c["cell"]]["data"]
        for m in METRICS:
            rows.append(
                stats_row(
                    R.values(c["ref"], m),
                    R.values(c["treat"], m),
                    rho[data],
                    m,
                    family=c["family"],
                    contrast=c["contrast"],
                    cell=c["cell"],
                    data=data,
                    dose=c["dose"],
                    reference=c["ref"][1],
                    treatment=c["treat"][1],
                )
            )
    df = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "additional_checks.csv", index=False)
    pr = df[df.metric == "pr_auc"]
    print(
        "PR-AUC: min / max difference, max corrected 90% upper limit, CIs (95%, corrected) excluding zero"
    )
    print(
        pr.groupby(["family", "contrast"], sort=False)
        .apply(
            lambda g: pd.Series(
                {
                    "delta_min": g.delta.min(),
                    "delta_max": g.delta.max(),
                    "corr_ci90_hi_max": g.corr_ci90_hi.max(),
                    "n_sig": int(((g.corr_ci95_lo > 0) | (g.corr_ci95_hi < 0)).sum()),
                }
            ),
            include_groups=False,
        )
        .round(4)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
