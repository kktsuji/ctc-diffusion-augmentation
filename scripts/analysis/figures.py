"""Figs. 2-4 of the paper from results/decomposition.csv (scripts/analysis/comparisons.py).

    python -m scripts.analysis.figures [--width single|double] [--csv results/decomposition.csv] [--out results/figures]

All values are differences in the split-level mean with the corrected resampled t CI (Nadeau and Bengio).
Fig. 2 = c1, Fig. 3 = comp, Fig. 4 = depth.
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts in the PDF figures
import pandas as pd  # noqa: E402

DEFAULT_CSV = Path("results/decomposition.csv")
MARGIN = 0.02
WIDTH_IN = {"single": 3.54, "double": 7.09}  # 90 mm, 180 mm

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3

CELLS = [
    ("inhouse-rn50", "In-house, ResNet50"),
    ("inhouse-incv3", "In-house, InceptionV3"),
    ("inhouse-swin_t", "In-house, Swin-T"),
    ("blood-rn50", "BloodMNIST, ResNet50"),
    ("blood-incv3", "BloodMNIST, InceptionV3"),
]
CNN_CELLS = [c for c in CELLS if not c[0].endswith("swin_t")]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "text.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0,
    }
)


def row(d, cell, metric, contrast, dose=None):
    m = (d.cell == cell) & (d.metric == metric) & (d.contrast == contrast)
    m &= d.dose.isna() if dose is None else (d.dose == dose)
    r = d[m]
    assert len(r) == 1, (cell, metric, contrast, dose, len(r))
    return r.iloc[0]


def reference_lines(ax, margins):
    ax.axvline(0, color=TEXT2, lw=0.6, zorder=0)
    for x in margins:
        ax.axvline(x, color=TEXT2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=-1)


def interval(ax, y, r, color, marker, thick90=False):
    ax.plot(
        [r.corr_ci95_lo, r.corr_ci95_hi],
        [y, y],
        color=color,
        lw=1.0,
        solid_capstyle="round",
        zorder=2,
    )
    if thick90:
        ax.plot(
            [r.corr_ci90_lo, r.corr_ci90_hi],
            [y, y],
            color=color,
            lw=2.6,
            solid_capstyle="round",
            zorder=2,
        )
    ax.plot(
        r.delta, y, marker=marker, ms=4.2, color=color, mec="white", mew=0.8, zorder=3
    )


def group_axis(ax, labels_y, group_spans):
    ax.set_yticks([y for y, _ in labels_y], [t for _, t in labels_y])
    for y0, _, name in group_spans:
        ax.text(
            0.0,
            y0 - 0.75,
            name,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=7,
            color=TEXT,
            fontweight="bold",
        )
    ax.invert_yaxis()


def fig_c1(d, width):
    fig, ax = plt.subplots(figsize=(WIDTH_IN[width], 4.0))
    y, ticks, spans = 0, [], []
    for cell, name in CELLS:
        y0 = y
        for dose in ("d1", "d2", "d3", "d4"):
            interval(
                ax,
                y,
                row(d, cell, "pr_auc", "synth - us", dose),
                BLUE,
                "o",
                thick90=True,
            )
            ticks.append((y, dose))
            y += 1
        spans.append((y0, y - 1, name))
        y += 1.2
    group_axis(ax, ticks, spans)
    ax.tick_params(axis="y", pad=2)
    reference_lines(ax, [MARGIN])
    ax.set_ylim(y - 1.0, -1.6)
    ax.text(
        MARGIN, -1.6, "margin 0.02", ha="center", va="bottom", fontsize=6.5, color=TEXT2
    )
    ax.set_xlabel("Synthetic − upsampling at the same depth (PR-AUC)")
    handles = [
        plt.Line2D([], [], color=BLUE, lw=2.6, label="90% CI"),
        plt.Line2D([], [], color=BLUE, lw=1.0, label="95% CI"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        frameon=False,
        fontsize=6.5,
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
    )
    fig.subplots_adjust(
        left=0.1 if width == "single" else 0.06, right=0.97, top=0.9, bottom=0.1
    )
    return fig


def fig_comp(d, width):
    series = [
        ("synth - base", "d4", "Synthetic − baseline\n(apparent effect)", BLUE, "o"),
        (
            "us - base",
            None,
            "Upsampling − baseline\n(depth and learning rate)",
            ORANGE,
            "s",
        ),
        ("synth - us", "d4", "Synthetic − upsampling\n(synthetic images)", AQUA, "D"),
    ]
    metrics = [("pr_auc", "PR-AUC"), ("recall_1", "Recall")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN["double"], 2.9), sharey=True)
    for ax, (metric, mname) in zip(axes, metrics):
        y, ticks = 0, []
        for cell, name in CNN_CELLS:
            for k, (con, dose, _, color, marker) in enumerate(series):
                interval(
                    ax,
                    y + (k - 1) * 0.24,
                    row(d, cell, metric, con, dose),
                    color,
                    marker,
                )
            ticks.append((y, name))
            y += 1
        ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.invert_yaxis() if ax is axes[0] else None
        reference_lines(ax, [])
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_xlabel(f"Difference ({mname})")
    handles = [
        plt.Line2D([], [], color=c, marker=m, lw=1.0, ms=4.2, mec="white", label=lab)
        for _, _, lab, c, m in series
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=6.5,
        bbox_to_anchor=(0.6, 1.0),
    )
    fig.subplots_adjust(left=0.2, right=0.98, top=0.8, bottom=0.15, wspace=0.08)
    return fig


def fig_depth(d, width):
    series = [
        ("head - us", "Head only − reference depth", BLUE, "o"),
        ("full - us", "All layers − reference depth", ORANGE, "s"),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH_IN[width], 2.6))
    ticks = []
    for i, (cell, name) in enumerate(CELLS):
        for k, (con, _, color, marker) in enumerate(series):
            interval(
                ax, i + (k - 0.5) * 0.3, row(d, cell, "pr_auc", con), color, marker
            )
        ticks.append((i, name))
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.invert_yaxis()
    reference_lines(ax, [-MARGIN, MARGIN])
    ax.set_xlabel("Difference from upsampling at the reference depth (PR-AUC)")
    handles = [
        plt.Line2D([], [], color=c, marker=m, lw=1.0, ms=4.2, mec="white", label=lab)
        for _, lab, c, m in series
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        frameon=False,
        fontsize=6.5,
        bbox_to_anchor=(0.0, 1.0),
        ncol=2,
    )
    fig.subplots_adjust(
        left=0.36 if width == "single" else 0.2, right=0.97, top=0.88, bottom=0.16
    )
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", choices=list(WIDTH_IN), default="double")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("c1", fig_c1), ("comp", fig_comp), ("depth", fig_depth)):
        fig = fn(d, a.width)
        fig.savefig(a.out / f"{name}.png", dpi=300)
        fig.savefig(
            a.out / f"{name}.pdf"
        )  # vector version for submission (Elsevier artwork rules)
        plt.close(fig)
        print("wrote", a.out / f"{name}.png", "and .pdf")


if __name__ == "__main__":
    main()
