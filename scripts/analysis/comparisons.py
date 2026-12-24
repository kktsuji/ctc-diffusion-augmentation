"""Paired comparisons of the paper (Table 2, Supplementary Tables S1 to S3 and S5, Figs. 2, 4 and 5) from the finished runs.

Reads experiments/<experiment>/runs/split{N}/test/<arm>/seed{S}/reports/{evaluation.json,predictions_test.npz}.
The split is the unit: the five seeds are averaged per split. For each comparison (treatment - reference,
positive = the treatment is better) and metric it gives the mean difference over the 10 splits, the paired
t-test, and the 90% and 95% CIs, both plain and with the corrected resampled t-test (Nadeau and Bengio 2003):
variance x (1/n + n_test/n_train), with n_test/n_train = test / (train + val) averaged over the split files.
For PR-AUC it adds TOST at margins 0.01, 0.02 (primary), and 0.03.

Outputs (under --out, default results/):
  equivalence.csv    families C1 (synthetic vs upsampling at the same depth), C1m (synthetic vs upsampling that
                     adds as many duplicated positives as the synthetic amount, ResNet50, d1 to d3; d4 against
                     upsampling to balance), C4 (synthetic vs each class balancing method at the same depth),
                     and B (strong augmentation, in-house ResNet50)
  decomposition.csv  claim 1: synthetic - upsampling; claim 2: synthetic - no balancing and synthetic -
                     full fine-tuning baseline, with their balancing / depth terms; claim 3: head only and
                     all layers - reference depth, and all layers (lr 1e-5) - the full fine-tuning baseline
                     (lr 1e-3) (Figs. 2, 4 and 5 read this file)
  arm_means.csv      split-level mean of every arm and metric (e.g., the classifiers trained with synthetic
                     positives only, arm *__tstr)

    python -m scripts.analysis.comparisons [--root .] [--out results]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.experiments.classifier.cross_split_report import (
    compute_split_means,
    load_per_split_results,
)

EVAL_METRICS = ["f1_1", "pr_auc", "balanced_accuracy", "recall_1"]
METRICS = EVAL_METRICS + ["sens_at_spec95"]
DOSES = ["d1", "d2", "d3", "d4"]
DELTAS = [0.01, 0.02, 0.03]
SPLIT_FILES = {
    "inhouse": "data/inhouse/splits/cv_binary_split{}.json",
    "blood": "data/bloodmnist/splits/cv_blood_imgn_neu_split{}.json",
}
FAMILY = "test"


def cell(exp: str, data: str, depth: str, extra: dict, matched: bool = False) -> dict:
    a = lambda arm: (exp, arm)  # noqa: E731
    return {
        "data": data,
        "synth": {d: a(f"{depth}__{d}") for d in DOSES},
        # upsampling by the same number of duplicated positives (d1-d3; d4 balances the classes)
        "matched": {d: a(f"{depth}__usadd-{d}") for d in DOSES[:3]} if matched else {},
        "oneliners": {
            "upsampling": a(f"{depth}__us"),
            "weighted sampler": a(f"{depth}__ws"),
            "focal loss": a(f"{depth}__focal"),
            "class-balanced CE": a(f"{depth}__cb"),
            "class-balanced focal": a(f"{depth}__cbfocal"),
        },
        "extra": {k: a(v) for k, v in extra.items()},
    }


DEPTH_ARMS = {
    "none": None,
    "base": "baseline__us",
    "head": "ft-head__us",
    "full": "ft-full__us",
}


def std_extra(depth: str) -> dict:
    return {k: (v or f"{depth}__none") for k, v in DEPTH_ARMS.items()}


CELLS = {
    "inhouse-rn50": cell(
        "inhouse-resnet50", "inhouse", "ft-layer4", std_extra("ft-layer4"), True
    ),
    "inhouse-incv3": cell(
        "inhouse-inceptionv3", "inhouse", "ft-mixed67", std_extra("ft-mixed67")
    ),
    "blood-incv3": cell(
        "bloodmnist-inceptionv3", "blood", "ft-mixed67", std_extra("ft-mixed67")
    ),
    "blood-rn50": cell(
        "bloodmnist-resnet50", "blood", "ft-layer34", std_extra("ft-layer34"), True
    ),
    "inhouse-swin_t": {
        "data": "inhouse",
        "synth": {d: ("inhouse-swin-t", f"ft-stage4__{d}") for d in DOSES},
        "oneliners": {"upsampling": ("inhouse-swin-t", "ft-stage4__us")},
        "extra": {
            "head": ("inhouse-swin-t", "ft-head__us"),
            "full": ("inhouse-swin-t", "ft-full__us"),
        },
    },
}
B_ARMS = {
    k: ("inhouse-resnet50", f"ft-layer4__{v}")
    for k, v in {
        "flip-us": "us",
        "flip-d4": "d4",
        "aug-us": "aug-us",
        "aug-d4": "aug-d4",
    }.items()
}
B_TABLES = {
    "synth_on_aug": ("aug-d4", "aug-us"),
    "aug_effect": ("aug-us", "flip-us"),
    "aug_vs_synth": ("aug-us", "flip-d4"),
    "aug_on_synth": ("aug-d4", "flip-d4"),
}


class Runs:
    """Split-level (seed-averaged) values of one metric for one arm."""

    def __init__(self, root: Path):
        self.root = root
        self._means: dict = {}
        self._sens: dict = {}

    def runs_dir(self, exp: str) -> Path:
        return self.root / "experiments" / exp / "runs"

    def values(self, arm: tuple, metric: str) -> dict:
        exp, name = arm
        if metric in EVAL_METRICS:
            if exp not in self._means:
                per_split = load_per_split_results(
                    base_dir=str(self.runs_dir(exp)), family=FAMILY
                )
                self._means[exp] = {
                    s: compute_split_means(res, EVAL_METRICS)
                    for s, res in per_split.items()
                }
            out = {}
            for s, m in self._means[exp].items():
                v = m.get(name, {}).get(metric)
                if v is not None and math.isfinite(v):
                    out[s] = v
            return out
        if arm not in self._sens:
            per: dict = {}
            for f in self.runs_dir(exp).glob(
                f"split*/{FAMILY}/{name}/seed*/reports/predictions_test.npz"
            ):
                split = int(f.parts[-6].removeprefix("split"))
                d = np.load(f)
                per.setdefault(split, []).append(
                    sens_at_spec(d["targets"], d["probs"][:, 1])
                )
            self._sens[arm] = {s: float(np.nanmean(v)) for s, v in per.items()}
        return self._sens[arm]

    def ratio(self, data: str) -> float:
        rs = []
        for i in range(10):
            d = json.loads((self.root / SPLIT_FILES[data].format(i)).read_text())
            rs.append(len(d["test"]) / (len(d["train"]) + len(d["val"])))
        return float(np.mean(rs))


def sens_at_spec(targets: np.ndarray, score: np.ndarray, spec: float = 0.95) -> float:
    """Largest sensitivity over thresholds whose specificity on these samples is >= spec."""
    neg = np.sort(score[targets == 0])
    pos = score[targets == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    thr = neg[int(math.ceil(spec * len(neg))) - 1]  # positive when score > thr
    return float((pos > thr).mean())


def stats_row(ref: dict, treat: dict, rho: float, metric: str, **meta) -> dict:
    splits = sorted(set(ref) & set(treat))
    d = np.array([treat[s] - ref[s] for s in splits])
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    row = {
        **meta,
        "metric": metric,
        "n_splits": n,
        "reference_mean": float(np.mean([ref[s] for s in splits])),
        "treat_mean": float(np.mean([treat[s] for s in splits])),
        "delta": mean,
        "sd": sd,
    }
    for name, se in (("", sd / math.sqrt(n)), ("corr_", sd * math.sqrt(1 / n + rho))):
        t90, t95 = stats.t.ppf(0.95, n - 1), stats.t.ppf(0.975, n - 1)
        row[f"{name}p"] = (
            float(2 * stats.t.sf(abs(mean / se), n - 1)) if se > 0 else float("nan")
        )
        row[f"{name}ci90_lo"], row[f"{name}ci90_hi"] = mean - t90 * se, mean + t90 * se
        row[f"{name}ci95_lo"], row[f"{name}ci95_hi"] = mean - t95 * se, mean + t95 * se
        if metric == "pr_auc":
            for dl in DELTAS:
                p = max(
                    stats.t.sf((mean + dl) / se, n - 1),
                    stats.t.cdf((mean - dl) / se, n - 1),
                )
                row[f"{name}tost_p_{dl}"] = float(p)
                row[f"{name}equiv_{dl}"] = bool(p < 0.05)
    return row


def equivalence(R: Runs, rho: dict) -> pd.DataFrame:
    rows = []
    for name, c in CELLS.items():
        for label, ref in c["oneliners"].items():
            for dose, syn in c["synth"].items():
                fams = (
                    ["C1"]
                    if name == "inhouse-swin_t"
                    else ["C4"] + (["C1"] if label == "upsampling" else [])
                )
                for fam in fams:
                    for m in METRICS:
                        rows.append(
                            stats_row(
                                R.values(ref, m),
                                R.values(syn, m),
                                rho[c["data"]],
                                m,
                                family=fam,
                                cell=name,
                                data=c["data"],
                                reference=label,
                                treatment=dose,
                            )
                        )
    for name, c in CELLS.items():
        if not c.get("matched"):
            continue
        for dose, syn in c["synth"].items():
            ref = c["matched"].get(dose, c["oneliners"]["upsampling"])
            for m in METRICS:
                rows.append(
                    stats_row(
                        R.values(ref, m),
                        R.values(syn, m),
                        rho[c["data"]],
                        m,
                        family="C1m",
                        cell=name,
                        data=c["data"],
                        reference="same amount",
                        treatment=dose,
                    )
                )
    for table, (t, ref) in B_TABLES.items():
        for m in METRICS:
            rows.append(
                stats_row(
                    R.values(B_ARMS[ref], m),
                    R.values(B_ARMS[t], m),
                    rho["inhouse"],
                    m,
                    family="B",
                    cell=table,
                    data="inhouse",
                    reference=ref,
                    treatment=t,
                )
            )
    return pd.DataFrame(rows)


def decomposition(R: Runs, rho: dict) -> pd.DataFrame:
    def row(treat: dict, ref: dict, rh: float, **meta) -> dict:
        r = stats_row(ref, treat, rh, meta.pop("metric"), **meta)
        keep = [
            "delta",
            "sd",
            "p",
            "ci95_lo",
            "ci95_hi",
            "ci90_lo",
            "ci90_hi",
            "corr_p",
            "corr_ci95_lo",
            "corr_ci95_hi",
            "corr_ci90_lo",
            "corr_ci90_hi",
        ]
        return {
            **{
                k: r[k]
                for k in ("cell", "metric", "claim", "contrast", "dose", "n_splits")
            },
            **{k: r[k] for k in keep},
        }

    rows = []
    for name, c in CELLS.items():
        rh = rho[c["data"]]
        for m in ["pr_auc", "recall_1", "balanced_accuracy", "f1_1"]:
            us = R.values(c["oneliners"]["upsampling"], m)
            arms = {k: R.values(v, m) for k, v in c["extra"].items()}
            meta = dict(cell=name, metric=m)
            for dose, arm in c["synth"].items():
                t = R.values(arm, m)
                rows.append(
                    row(t, us, rh, **meta, claim=1, contrast="synth - us", dose=dose)
                )
                for ref in ("none", "base"):
                    if ref in arms:
                        rows.append(
                            row(
                                t,
                                arms[ref],
                                rh,
                                **meta,
                                claim=2,
                                contrast=f"synth - {ref}",
                                dose=dose,
                            )
                        )
            for ref in ("none", "base"):
                if ref in arms:
                    rows.append(
                        row(
                            us,
                            arms[ref],
                            rh,
                            **meta,
                            claim=2,
                            contrast=f"us - {ref}",
                            dose="",
                        )
                    )
            for arm in ("head", "full"):
                rows.append(
                    row(
                        arms[arm],
                        us,
                        rh,
                        **meta,
                        claim=3,
                        contrast=f"{arm} - us",
                        dose="",
                    )
                )
            if "base" in arms:  # the learning rate alone: all layers at 1e-5 vs 1e-3
                rows.append(
                    row(
                        arms["full"],
                        arms["base"],
                        rh,
                        **meta,
                        claim=3,
                        contrast="full - base",
                        dose="",
                    )
                )
    return pd.DataFrame(rows)


def arm_means(R: Runs) -> pd.DataFrame:
    rows = []
    for exp_dir in sorted((R.root / "experiments").glob("*/runs")):
        exp = exp_dir.parent.name
        per_split = load_per_split_results(base_dir=str(exp_dir), family=FAMILY)
        if not per_split:
            continue
        means = {
            s: compute_split_means(res, EVAL_METRICS) for s, res in per_split.items()
        }
        for arm in sorted({a for m in means.values() for a in m}):
            for metric in EVAL_METRICS:
                v = [
                    m[arm][metric]
                    for m in means.values()
                    if arm in m and math.isfinite(m[arm].get(metric, math.nan))
                ]
                rows.append(
                    {
                        "experiment": exp,
                        "arm": arm,
                        "metric": metric,
                        "n_splits": len(v),
                        "mean": float(np.mean(v)),
                        "sd": float(np.std(v, ddof=1)) if len(v) > 1 else math.nan,
                    }
                )
    return pd.DataFrame(rows)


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
    a.out.mkdir(parents=True, exist_ok=True)
    eq = equivalence(R, rho)
    eq.to_csv(a.out / "equivalence.csv", index=False)
    dec = decomposition(R, rho)
    dec.to_csv(a.out / "decomposition.csv", index=False)
    arm_means(R).to_csv(a.out / "arm_means.csv", index=False)
    (a.out / "ratio.json").write_text(json.dumps(rho, indent=2) + "\n")
    pr = dec[(dec.metric == "pr_auc") & (dec.claim == 1)]
    print(f"n_test/(n_train+n_val): {rho}")
    print(
        "synthetic - upsampling at the same depth (PR-AUC), per cell: min / max difference, max upper 90% CI (corrected)"
    )
    print(
        pr.groupby("cell")
        .agg(
            delta_min=("delta", "min"),
            delta_max=("delta", "max"),
            corr_ci90_hi_max=("corr_ci90_hi", "max"),
        )
        .round(4)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
