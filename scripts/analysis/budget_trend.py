"""Supplementary Table S3: the BloodMNIST budget sweep, per level N.

Reads experiments/bloodmnist-budget/runs/split{N}/budget/n{N}-<arm>/seed{S}/reports/evaluation.json (the
fixed test set; the level N is the split index) and writes, per level, the mean and SD of every arm and the
seed-paired differences
  ft-layer34__d1x - ft-layer34__us   (synthetic, 1x, vs upsampling at the same depth)
  ft-layer34__d4x - ft-layer34__us   (synthetic, 4x)
  ft-layer34__us  - baseline__us     (depth effect)
with a 95% t CI over the seeds. Each level has one test set, so the CI covers only the seed spread: read it
as a trend, not as a test.

    python -m scripts.analysis.budget_trend [--root .] [--out results/budget]
Writes arms.csv, deltas.csv, trend.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

METRICS = ["pr_auc", "roc_auc", "f1_1", "precision_1", "recall_1", "balanced_accuracy"]
CONTROL = "ft-layer34__us"
CONTRASTS = [
    ("ft-layer34__d1x", CONTROL, "synth 1x - same-depth us"),
    ("ft-layer34__d4x", CONTROL, "synth 4x - same-depth us"),
    (CONTROL, "baseline__us", "depth effect (layer34 us - full us)"),
]
T95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
}


def load(runs: Path) -> dict:
    """-> {level: {arm: {seed: {metric: value}}}}"""
    out: dict = {}
    for f in sorted(runs.glob("split*/budget/*/seed*/reports/evaluation.json")):
        level = int(f.parts[-6].removeprefix("split"))
        arm = f.parts[-4].removeprefix(f"n{level}-")
        seed = int(f.parts[-3].removeprefix("seed"))
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("split") != "test":
            continue
        out.setdefault(level, {}).setdefault(arm, {})[seed] = {m: d[m] for m in METRICS}
    return out


def ci(xs: list[float]) -> tuple[float, float, float]:
    m = mean(xs)
    if len(xs) < 2:
        return m, math.nan, math.nan
    h = T95.get(len(xs) - 1, 1.96) * stdev(xs) / math.sqrt(len(xs))
    return m, m - h, m + h


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("results/budget"))
    a = ap.parse_args()
    data = load(a.root / "experiments/bloodmnist-budget/runs")
    if not data:
        raise SystemExit("no test evaluation.json found")
    a.out.mkdir(parents=True, exist_ok=True)
    levels = sorted(data)
    arm_rows, delta_rows = [], []
    for n in levels:
        for v, seeds in sorted(data[n].items()):
            for m in METRICS:
                xs = [s[m] for s in seeds.values()]
                arm_rows.append(
                    {
                        "level": n,
                        "variant": v,
                        "metric": m,
                        "n_seeds": len(xs),
                        "mean": mean(xs),
                        "sd": stdev(xs) if len(xs) > 1 else math.nan,
                    }
                )
        for a_v, b_v, label in CONTRASTS:
            if a_v not in data[n] or b_v not in data[n]:
                continue
            common = sorted(set(data[n][a_v]) & set(data[n][b_v]))
            for m in METRICS:
                diffs = [data[n][a_v][s][m] - data[n][b_v][s][m] for s in common]
                if not diffs:
                    continue
                d, lo, hi = ci(diffs)
                delta_rows.append(
                    {
                        "level": n,
                        "contrast": label,
                        "a": a_v,
                        "b": b_v,
                        "metric": m,
                        "n_pairs": len(diffs),
                        "delta": d,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "a_wins": sum(x > 0 for x in diffs),
                    }
                )
    for name, rows in (("arms.csv", arm_rows), ("deltas.csv", delta_rows)):
        with open(a.out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    md = [
        "# BloodMNIST budget sweep",
        "",
        "One fixed test set per level; the CI covers the seed spread only.",
        "",
    ]
    for m in ("pr_auc", "f1_1", "precision_1", "recall_1"):
        md += [
            f"## {m}",
            "",
            "| N | contrast | delta | 95% CI (seeds) | a wins |",
            "|---:|---|---:|---|---:|",
        ]
        md += [
            f"| {r['level']} | {r['contrast']} | {r['delta']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
            f"{r['a_wins']}/{r['n_pairs']} |"
            for r in delta_rows
            if r["metric"] == m
        ]
        md.append("")
    (a.out / "trend.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"levels={levels} -> {a.out}")


if __name__ == "__main__":
    main()
