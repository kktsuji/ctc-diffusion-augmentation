"""The seven-class in-house task with InceptionV3 (Section 3.3, supplement): two cross-split tables.

  vs-baseline  d1..d4 against the full fine-tuning baseline (baseline__us)
  vs-none      d1..d4 against the same depth without synthetic images (ft-mixed67__none)

Each table is src.experiments.classifier.cross_split_report on the runs of experiments/inhouse-inceptionv3-7class
restricted to the baseline and the four synthetic arms: paired t-test over the 10 splits (seeds averaged per
split) with the Benjamini-Hochberg correction over the table's rows.

    python -m scripts.analysis.seven_class [--root .] [--out results/seven_class]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.experiments.classifier import cross_split_report as csr

DOSES = [f"ft-mixed67__d{i}" for i in range(1, 5)]
TABLES = {"vs-baseline": "baseline__us", "vs-none": "ft-mixed67__none"}


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("results/seven_class"))
    a = p.parse_args()
    runs = a.root / "experiments/inhouse-inceptionv3-7class/runs"
    load = csr.load_per_split_results
    for name, baseline in TABLES.items():
        keep = {baseline, *DOSES}

        def filtered(*args, **kw):
            return {
                s: [r for r in res if r.get("experiment") in keep]
                for s, res in load(*args, **kw).items()
            }

        csr.load_per_split_results = filtered
        try:
            csr.generate_cross_split_report(
                base_dir=str(runs),
                family="test",
                output_dir=str(a.out / name),
                baseline_name=baseline,
            )
        finally:
            csr.load_per_split_results = load
        d = pd.read_csv(a.out / name / "cross_split_comparisons.csv")
        sig = d[d.p_ttest_corrected < 0.05]
        print(
            f"{name} (baseline {baseline}): {len(sig)}/{len(d)} BH-significant;",
            {t: g.metric.tolist() for t, g in sig.groupby("treatment")},
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
