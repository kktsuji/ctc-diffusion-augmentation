"""Evaluation Report Generator

Aggregates evaluation.json files from all classifier experiments
into comparison tables for analyzing synthetic augmentation effectiveness.

Supports both single-seed (legacy) and multi-seed layouts:
  - Single-seed: {base_dir}/{experiment}/reports/evaluation.json
  - Multi-seed:  {base_dir}/{experiment}/seed{N}/reports/evaluation.json

When multi-seed results are detected, the report includes:
  - Mean +/- std across seeds for each metric
  - Statistical significance table (paired t-test + Cohen's d)

Usage:
    python -m src.experiments.classifier.evaluation_report [--output-dir outputs/evaluation_report]
"""

import json
import logging
import math
from collections import Counter
from glob import glob
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.utils.statistical_testing import (
    compute_raw_comparisons,
    finalize_comparisons,
)

_logger = logging.getLogger(__name__)


def key_metrics(positive_class: int = 1) -> List[str]:
    """Key metrics for comparison, ordered by importance for imbalanced
    classification.

    The per-class metric names (recall/f1/precision) are parametrized by the
    positive (abnormal/minority) class index, which defaults to 1 for the
    binary task so legacy reports are unchanged.

    Args:
        positive_class: Index of the positive/abnormal class.

    Returns:
        Ordered list of metric column names.
    """
    pc = positive_class
    return [
        f"recall_{pc}",  # Positive (abnormal) class recall
        "balanced_accuracy",
        f"f1_{pc}",  # Positive (abnormal) class F1
        "pr_auc",
        "roc_auc",
        "accuracy",
        f"precision_{pc}",
        "loss",
        # Hard-core direct evaluation (abnormal-vs-suspicious restricted PR-AUC).
        # Present only for multi-class runs that resolved a contrast class; older
        # runs lack these columns and are filtered out by the `in df.columns`
        # guards downstream. See src.experiments.classifier.hard_core.
        # Only the two PR-AUC variants are surfaced here (main table +
        # significance test): renorm is the primary, raw the sanity check.
        # hardcore_roc_auc_renorm and hardcore_leak_rate are intentionally
        # omitted to keep the headline table focused -- they remain in the JSON
        # and in the dedicated hard_core_analysis report.
        "hardcore_pr_auc_renorm",
        "hardcore_pr_auc_raw",
    ]


def resolve_positive_class(
    results: List[Dict[str, Any]], override: Optional[int] = None
) -> int:
    """Resolve the positive/abnormal class index for a set of results.

    Reads the ``positive_class`` field written into each evaluation.json (by
    ``src/main.py``). Legacy results without the field default to 1 (binary).
    An explicit ``override`` (e.g. a CLI flag) always wins. If aggregated
    results disagree, the most common value is used and a warning is emitted.

    Args:
        results: Loaded evaluation result dicts.
        override: Explicit positive class index, or None to auto-detect.

    Returns:
        The resolved positive class index (defaults to 1).

    Raises:
        ValueError: If the resolved index is negative or out of range for the
            ``num_classes`` recorded in the results.
    """
    # evaluation.json now records num_classes; use it to reject indices that
    # would silently drop recall_{pc}/f1_{pc} and fall back to unrelated columns.
    num_classes = {
        int(r["num_classes"]) for r in results if r.get("num_classes") is not None
    }

    def _validate(candidate: int) -> int:
        if candidate < 0:
            raise ValueError(f"positive_class must be non-negative, got {candidate}")
        if num_classes and any(candidate >= n for n in num_classes):
            raise ValueError(
                f"positive_class={candidate} is out of range for "
                f"num_classes={sorted(num_classes)}. "
                "Pass a valid --positive-class-index."
            )
        return candidate

    if override is not None:
        return _validate(override)

    values = [
        int(r["positive_class"]) for r in results if r.get("positive_class") is not None
    ]
    if not values:
        return 1

    distinct = set(values)
    if len(distinct) > 1:
        most_common = Counter(values).most_common(1)[0][0]
        _logger.warning(
            "Evaluation results report differing positive_class values %s; "
            "using %s. Pass --positive-class-index to override.",
            sorted(distinct),
            most_common,
        )
        return _validate(most_common)
    return _validate(values[0])


# Dose ladder: number of synthetic abnormal images added per dose level. This
# dict is the canonical definition of the ladder — the counts live nowhere else
# in the repo. Each dose token (d0..d4) is encoded in the experiment name and
# corresponds to the `--data.synthetic_augmentation.limit.max_samples` value the
# classifier was launched with for that dose (d0/baseline adds nothing). Keep
# this in sync with the max_samples values used to run the dose-response sweep.
DOSE_ADDED = {"d0": 0, "d1": 42, "d2": 84, "d3": 168, "d4": 352}


def _parse_experiment_name(exp_name: str) -> Dict[str, str]:
    """Parse experiment name into dimension components.

    Dimensions are separated by "__" (double underscore). Hyphens and single
    underscores may appear within a dimension value (e.g., "n100-gs3").

    Expected formats:
        - Synthetic: {train}__{gen}__{sel}__{dose}  e.g. "us__n1000-gs2__topk__d2"
        - Baseline:  baseline__{strategy}           e.g. "baseline__vanilla" (dose D0)
        - Transfer:  ft-{depth}__{balancing}        e.g. "ft-mixed7__ws" (frozen-depth sweep)

    Returns:
        Dictionary with keys: type, diffusion_variant, gen_config, selection,
        aug_limit, dose (number of synthetic images added; "-" if unknown).
    """
    parts = exp_name.split("__")

    if parts[0] == "baseline" and len(parts) == 2:
        return {
            "type": "baseline",
            "diffusion_variant": "-",
            "gen_config": "-",
            "selection": "-",
            "aug_limit": "-",
            "dose": "0",
            "baseline_strategy": parts[1],
        }

    # Transfer-learning frozen-depth sweep (real data only): the first dimension
    # encodes the unfreeze depth (ft-head / ft-mixed7 / ...) and the second the
    # balancing strategy. Tagged "transfer" so it is paired-tested against the
    # baseline like synthetic experiments.
    if len(parts) == 2 and parts[0].startswith("ft-"):
        return {
            "type": "transfer",
            "diffusion_variant": parts[0],
            "gen_config": "-",
            "selection": "-",
            "aug_limit": "-",
            "dose": "-",
            "baseline_strategy": parts[1],
        }

    if len(parts) == 4:
        return {
            "type": "synthetic",
            "diffusion_variant": parts[0],
            "gen_config": parts[1],
            "selection": parts[2],
            "aug_limit": parts[3],
            "dose": str(DOSE_ADDED.get(parts[3], "-")),
            "baseline_strategy": "-",
        }

    return {
        "type": "unknown",
        "diffusion_variant": exp_name,
        "gen_config": "-",
        "selection": "-",
        "aug_limit": "-",
        "dose": "-",
        "baseline_strategy": "-",
    }


def load_evaluation_results(
    base_dir: str = "outputs/classifier",
    report_name: str = "evaluation.json",
) -> List[Dict[str, Any]]:
    """Scan for evaluation report JSON files and load all results.

    Supports both single-seed and multi-seed directory layouts.
    For multi-seed, each result includes a "seed" field.

    Args:
        base_dir: Base directory containing classifier experiment outputs.
        report_name: Report filename to scan for. Defaults to the canonical
            held-out-test ``evaluation.json``; pass ``evaluation_{split}.json``
            to load a non-test split's reports (e.g. for a val-only sweep).

    Returns:
        List of dictionaries, each containing experiment name + metrics.
    """
    results: List[Dict[str, Any]] = []

    # Try multi-seed pattern first
    multi_seed_pattern = f"{base_dir}/*/seed*/reports/{report_name}"
    multi_seed_paths = sorted(glob(multi_seed_pattern))

    if multi_seed_paths:
        for json_path in multi_seed_paths:
            path = Path(json_path)
            # path: base_dir/exp_name/seed{N}/reports/evaluation.json
            seed_dir = path.parent.parent.name  # "seed0", "seed1", etc.
            exp_name = path.parent.parent.parent.name

            try:
                seed_num = int(seed_dir.replace("seed", ""))
            except ValueError:
                _logger.warning(f"Cannot parse seed from {seed_dir}, skipping")
                continue

            entry = _load_single_result(json_path, exp_name)
            if entry is not None:
                entry["seed"] = seed_num
                results.append(entry)

    # Also load single-seed results (backward compatibility)
    multi_seed_experiments = {r["experiment"] for r in results}
    single_seed_pattern = f"{base_dir}/*/reports/{report_name}"
    for json_path in sorted(glob(single_seed_pattern)):
        path = Path(json_path)
        exp_name = path.parent.parent.name
        # Skip if this experiment already has multi-seed results
        if exp_name in multi_seed_experiments:
            continue

        entry = _load_single_result(json_path, exp_name)
        if entry is not None:
            results.append(entry)

    return results


def _load_single_result(json_path: str, exp_name: str) -> Optional[Dict[str, Any]]:
    """Load a single evaluation.json file.

    Args:
        json_path: Path to the evaluation.json file.
        exp_name: Experiment name.

    Returns:
        Dictionary with experiment metadata + metrics, or None on error.
    """
    try:
        with open(json_path, encoding="utf-8") as f:
            metrics = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        _logger.warning(f"Skipping malformed file {json_path}: {e}")
        return None
    if not isinstance(metrics, dict):
        _logger.warning(
            "Skipping malformed file %s: expected a JSON object, got %s",
            json_path,
            type(metrics).__name__,
        )
        return None

    entry: Dict[str, Any] = {"experiment": exp_name}
    entry.update(_parse_experiment_name(exp_name))

    # Prevent evaluation.json keys from overwriting metadata columns
    reserved_keys = set(entry.keys())
    conflicts = reserved_keys & metrics.keys()
    if conflicts:
        _logger.warning(f"Skipping reserved keys in {json_path}: {conflicts}")
        metrics = {k: v for k, v in metrics.items() if k not in conflicts}

    entry.update(metrics)
    return entry


def build_comparison_dataframe(
    results: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Build a pandas DataFrame from evaluation results.

    Args:
        results: List of experiment result dictionaries.

    Returns:
        DataFrame with one row per experiment.
    """
    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    return df


def aggregate_multi_seed(
    df: pd.DataFrame,
    metric_names: List[str],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Aggregate multi-seed results by experiment name.

    Groups rows by experiment name, sorts by seed, and collects metric values.
    A special "_seeds" key stores the sorted seed indices for pairing validation.

    Args:
        df: DataFrame with "experiment", "seed", and metric columns.
        metric_names: List of metric column names to aggregate.

    Returns:
        Dict mapping experiment_name -> {metric_name -> np.ndarray of seed values,
        "_seeds" -> np.ndarray of seed indices}.
        Only includes experiments with >= 2 seeds.
    """
    if "seed" not in df.columns:
        return {}

    aggregated: Dict[str, Dict[str, np.ndarray]] = {}

    for exp_name, group in df.groupby("experiment"):
        if len(group) < 2:
            continue

        if group["seed"].duplicated().any():
            _logger.warning(f"Experiment {exp_name!r} has duplicate seeds, skipping")
            continue

        # Sort by seed to ensure consistent pairing across experiments
        group = group.sort_values("seed")

        metric_arrays: Dict[str, np.ndarray] = {}
        metric_arrays["_seeds"] = np.array(group["seed"].values, dtype=np.int64)

        for metric in metric_names:
            if metric in group.columns:
                values = np.array(group[metric].values, dtype=np.float64)
                if len(values) >= 2 and not np.any(np.isnan(values)):
                    metric_arrays[metric] = values

        if len(metric_arrays) > 1:  # more than just "_seeds"
            aggregated[str(exp_name)] = metric_arrays

    return aggregated


def build_mean_std_dataframe(
    df: pd.DataFrame,
    metric_names: List[str],
    nan_tolerant: bool = False,
) -> pd.DataFrame:
    """Build a DataFrame with mean +/- std for multi-seed experiments.

    For experiments with multiple seeds, computes mean and std.
    For single-seed experiments, uses the original values.

    Args:
        df: DataFrame with evaluation results (may include "seed" column).
        metric_names: Metrics to include.
        nan_tolerant: When False (default), a metric with any NaN seed is dropped
            for that experiment (the standard report's policy). When True, each
            metric is averaged over only its finite seeds and a ``{metric}_n_seeds``
            column records how many seeds backed it, so the headline ``n_seeds``
            (total seeds attempted) is never mistaken for the metric's support.
            Used by the hard-core report, whose metrics are legitimately NaN for a
            degenerate restricted set.

    Returns:
        DataFrame with one row per unique experiment, metrics as mean values,
        and {metric}_std columns for multi-seed experiments. In ``nan_tolerant``
        mode each included metric also gets a {metric}_n_seeds finite-count column.
    """
    if "seed" not in df.columns:
        return df

    rows: List[Dict[str, Any]] = []
    meta_cols = [
        "experiment",
        "type",
        "diffusion_variant",
        "gen_config",
        "selection",
        "aug_limit",
        "dose",
        "baseline_strategy",
    ]

    for exp_name, group in df.groupby("experiment"):
        # Mirror aggregate_multi_seed strictness: reject duplicate seeds
        if group["seed"].duplicated().any():
            _logger.warning(
                "Experiment %r has duplicate seeds; omitting from aggregated tables",
                exp_name,
            )
            continue

        row: Dict[str, Any] = {}
        # Copy metadata from first entry
        for col in meta_cols:
            if col in group.columns:
                row[col] = group.iloc[0][col]

        row["n_seeds"] = len(group)

        for metric in metric_names:
            if metric not in group.columns:
                continue
            values = group[metric]
            if nan_tolerant:
                # Average over the finite seeds only (a NaN seed is a degenerate
                # restricted set, not a missing metric). Record the finite count
                # so the reader sees the actual support behind mean +/- std.
                arr = np.asarray(values, dtype=float)
                finite = arr[np.isfinite(arr)]
                row[metric] = float(finite.mean()) if finite.size else float("nan")
                if finite.size > 1:
                    row[f"{metric}_std"] = float(finite.std(ddof=1))
                row[f"{metric}_n_seeds"] = int(finite.size)
                continue
            # Mirror aggregate_multi_seed: require all seeds non-NaN
            if bool(values.isna().any()):
                _logger.warning(
                    "Experiment %r metric %r has NaN seeds; "
                    "omitting from aggregated tables",
                    exp_name,
                    metric,
                )
                continue
            row[metric] = float(values.mean())  # type: ignore[arg-type]
            if len(values) > 1:
                row[f"{metric}_std"] = float(values.std(ddof=1))  # type: ignore[arg-type]

            # Note: bootstrap CI columns are not preserved for multi-seed
            # aggregation because the CI of an average is not the average
            # of the CIs. Use {metric}_std with the t-distribution instead.

        rows.append(row)

    return pd.DataFrame(rows)


def generate_statistical_comparison_table(
    df: pd.DataFrame,
    alpha: float = 0.05,
    correction_method: str = "benjamini-hochberg",
    baseline_name: Optional[str] = None,
    positive_class: int = 1,
) -> str:
    """Generate table of paired t-test results comparing baselines to variants.

    For each baseline, compares against all non-baseline variants (synthetic
    augmentation and transfer-learning frozen-depth) across key metrics using
    paired t-test (paired by seed) and Cohen's d effect size.

    Args:
        df: DataFrame with multi-seed evaluation results (must have "seed" column).
        alpha: Significance threshold after correction. Must be in (0, 1).
        correction_method: P-value correction method.
        baseline_name: Specific baseline to use. If None, uses the best
            baseline (highest recall_{positive_class} mean).
        positive_class: One-vs-rest positive/abnormal class index used to pick
            the key metrics (e.g. recall_{positive_class}). Defaults to 1.

    Returns:
        Markdown-formatted table string, or empty string if not applicable.

    Raises:
        ValueError: If alpha is not in (0, 1).
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    if "seed" not in df.columns:
        return ""

    metric_names = [m for m in key_metrics(positive_class) if m in df.columns]
    if not metric_names:
        return ""

    aggregated = aggregate_multi_seed(df, metric_names)
    if not aggregated:
        return ""

    # Identify baselines and synthetics
    baselines = {
        name: vals
        for name, vals in aggregated.items()
        if _parse_experiment_name(name)["type"] == "baseline"
    }
    synthetics = {
        name: vals
        for name, vals in aggregated.items()
        if _parse_experiment_name(name)["type"] in ("synthetic", "transfer")
    }

    if not baselines or not synthetics:
        return ""

    # Select which baseline to compare against
    if baseline_name and baseline_name in baselines:
        selected_baseline = baseline_name
    else:
        if baseline_name:
            # Distinguish "not in data at all" vs "filtered out by aggregation"
            in_raw = baseline_name in df["experiment"].values
            if in_raw:
                _logger.warning(
                    f"Requested baseline {baseline_name!r} found in raw results "
                    f"but excluded during aggregation (needs >=2 seeds with no "
                    f"duplicates); falling back to auto-selection"
                )
            else:
                _logger.warning(
                    f"Requested baseline {baseline_name!r} not found in results; "
                    f"falling back to auto-selection"
                )
        # Rank baselines by mean positive-class recall. For tables whose frame
        # carries no recall_{pc} column (e.g. the hard-core report, which only
        # has hardcore_* metrics), fall back to the first available key metric so
        # the choice stays meaningful instead of degrading to dict-iteration
        # order. baselines iterates in sorted-name order (pandas groupby), so the
        # final next(iter(...)) fallback is at least deterministic.
        rank_key = f"recall_{positive_class}"
        if not any(rank_key in bl_vals for bl_vals in baselines.values()):
            rank_key = next(
                (
                    m
                    for m in metric_names
                    if any(m in bl_vals for bl_vals in baselines.values())
                ),
                None,
            )
        best_bl_name = None
        best_bl_score = -float("inf")
        if rank_key is not None:
            for bl_name, bl_vals in baselines.items():
                if rank_key in bl_vals:
                    mean_score = float(np.mean(bl_vals[rank_key]))
                    if mean_score > best_bl_score:
                        best_bl_score = mean_score
                        best_bl_name = bl_name
        selected_baseline = best_bl_name or next(iter(baselines))

    bl_values = baselines[selected_baseline]

    # Collect raw (uncorrected) results across ALL synthetics × metrics,
    # so multiple comparison correction is applied globally.
    all_raw_results: List[dict] = []
    all_raw_pvalues: List[float] = []
    syn_names_per_result: List[str] = []

    bl_seeds = bl_values["_seeds"]  # always set by aggregate_multi_seed

    for syn_name, syn_vals in sorted(synthetics.items()):
        # Validate seed pairing: both must have the same seed set
        syn_seeds = syn_vals["_seeds"]  # always set by aggregate_multi_seed
        if not np.array_equal(bl_seeds, syn_seeds):
            _logger.warning(
                f"Skipping {syn_name}: seed mismatch with baseline "
                f"(baseline seeds={bl_seeds.tolist()}, "
                f"treatment seeds={syn_seeds.tolist()})"
            )
            continue

        raw_results, raw_pvalues = compute_raw_comparisons(
            bl_values, syn_vals, metric_names
        )
        for _ in raw_results:
            syn_names_per_result.append(syn_name)
        all_raw_results.extend(raw_results)
        all_raw_pvalues.extend(raw_pvalues)

    if not all_raw_results:
        return ""

    # Apply global correction and build ComparisonResult objects
    comparison_results = finalize_comparisons(
        all_raw_results, all_raw_pvalues, alpha, correction_method
    )

    rows: List[Dict[str, Any]] = []
    sig_count = 0
    for syn_name, r in zip(syn_names_per_result, comparison_results):
        sig_marker = "*" if r.significant else ""
        rows.append(
            {
                "experiment": syn_name,
                "metric": r.metric,
                "baseline": f"{r.baseline_mean:.4f} +/- {r.baseline_std:.4f}",
                "variant": f"{r.treatment_mean:.4f} +/- {r.treatment_std:.4f}",
                "diff": f"{r.mean_diff:+.4f}",
                "cohens_d": (
                    f"{r.cohens_d:.3f} ({r.effect_size_interpretation})"
                    if math.isfinite(r.cohens_d)
                    else "N/A"
                ),
                "p_corrected": (
                    f"{r.p_value_corrected:.4f}{sig_marker}"
                    if math.isfinite(r.p_value_corrected)
                    else "N/A"
                ),
            }
        )
        if r.significant:
            sig_count += 1

    table_df = pd.DataFrame(rows)
    table_str: Optional[str] = table_df.to_markdown(index=False, disable_numparse=True)

    total = len(comparison_results)
    header_lines = [
        f"Baseline: **{selected_baseline}**",
        f"Correction: {correction_method} (global, n={total}), alpha={alpha}",
        f"Significant: {sig_count}/{total} comparisons",
        "",
    ]

    return "\n".join(header_lines) + (table_str or "")


def _format_value_with_ci(
    val: float,
    lo: Optional[float],
    hi: Optional[float],
    floatfmt: str = ".4f",
) -> str:
    """Format a single metric value with optional CI bounds.

    Args:
        val: Metric value.
        lo: CI lower bound (None or NaN to omit).
        hi: CI upper bound (None or NaN to omit).
        floatfmt: Float format string.

    Returns:
        Formatted string, e.g. "0.8500 [0.8200, 0.8800]" or "0.8500".
    """
    val_str = f"{float(val):{floatfmt}}"
    if lo is not None and hi is not None and bool(pd.notna(lo)) and bool(pd.notna(hi)):
        return f"{val_str} [{float(lo):{floatfmt}}, {float(hi):{floatfmt}}]"
    return val_str


def _format_with_ci(df: pd.DataFrame, metric: str, floatfmt: str = ".4f") -> pd.Series:
    """Format a metric column with CI bounds if available.

    If {metric}_ci_lower and {metric}_ci_upper exist in df, formats cells as
    "0.8500 [0.82, 0.88]". Otherwise returns the plain formatted values.

    Args:
        df: DataFrame with evaluation results.
        metric: Metric column name.
        floatfmt: Float format string.

    Returns:
        Series of formatted strings.
    """
    lower_col = f"{metric}_ci_lower"
    upper_col = f"{metric}_ci_upper"
    has_ci = lower_col in df.columns and upper_col in df.columns

    formatted = []
    for idx in df.index:
        val = df.loc[idx, metric]
        if pd.notna(val):
            lo = df.loc[idx, lower_col] if has_ci else None
            hi = df.loc[idx, upper_col] if has_ci else None
            formatted.append(_format_value_with_ci(val, lo, hi, floatfmt))
        else:
            formatted.append("")
    return pd.Series(formatted, index=df.index)


def _format_mean_std(df: pd.DataFrame, metric: str, floatfmt: str = ".4f") -> pd.Series:
    """Format a metric column as mean +/- std if std column exists.

    Args:
        df: DataFrame with evaluation results.
        metric: Metric column name.
        floatfmt: Float format string.

    Returns:
        Series of formatted strings.
    """
    std_col = f"{metric}_std"
    has_std = std_col in df.columns

    formatted = []
    for idx in df.index:
        val = df.loc[idx, metric]
        if pd.notna(val):
            val_str = f"{float(val):{floatfmt}}"
            if has_std:
                std_val = df.loc[idx, std_col]
                if pd.notna(std_val):
                    val_str = f"{val_str} +/- {float(std_val):{floatfmt}}"
            formatted.append(val_str)
        else:
            formatted.append("")
    return pd.Series(formatted, index=df.index)


def generate_classifier_table(df: pd.DataFrame, positive_class: int = 1) -> str:
    """Generate markdown table of classifier performance.

    For multi-seed results, shows mean +/- std across seeds.

    Args:
        df: DataFrame with evaluation results.
        positive_class: Index of the positive/abnormal class (for metric names
            and sort order).

    Returns:
        Markdown-formatted table string.
    """
    if df.empty:
        return "No evaluation results found.\n"

    display_cols = ["experiment", "type"]
    if "n_seeds" in df.columns:
        display_cols.append("n_seeds")
    metric_cols = [m for m in key_metrics(positive_class) if m in df.columns]
    cols = display_cols + metric_cols

    available = [c for c in cols if c in df.columns]
    subset = df[available].copy()

    # Sort by positive-class (abnormal) recall descending
    recall_col = f"recall_{positive_class}"
    sort_col = recall_col if recall_col in subset.columns else "balanced_accuracy"
    if sort_col in subset.columns:
        subset = subset.sort_values(by=sort_col, ascending=False)  # type: ignore[call-overload]

    # Format metric columns
    has_std = any(f"{m}_std" in df.columns for m in metric_cols)

    for metric in metric_cols:
        if metric in subset.columns:
            if has_std:
                subset[metric] = _format_mean_std(df.loc[subset.index], metric).values
            else:
                subset[metric] = _format_with_ci(df.loc[subset.index], metric).values

    # disable_numparse prevents tabulate from re-parsing formatted strings as numbers
    result: Optional[str] = subset.to_markdown(index=False, disable_numparse=True)
    return result if result is not None else ""


def generate_best_per_metric(df: pd.DataFrame, positive_class: int = 1) -> str:
    """Generate table showing best experiment per metric.

    Args:
        df: DataFrame with evaluation results.
        positive_class: Index of the positive/abnormal class (for metric names).

    Returns:
        Markdown-formatted table string.
    """
    if df.empty:
        return "No evaluation results found.\n"

    rows = []
    for metric in key_metrics(positive_class):
        if metric not in df.columns:
            continue

        if metric == "loss":
            best_idx = df[metric].idxmin()
        else:
            best_idx = df[metric].idxmax()

        if best_idx is not None and bool(pd.notna(best_idx)):
            best_row = df.loc[best_idx]
            value = best_row[metric]
            lo = best_row.get(f"{metric}_ci_lower")
            hi = best_row.get(f"{metric}_ci_upper")
            std_val = best_row.get(f"{metric}_std")

            if (
                lo is not None
                and hi is not None
                and bool(pd.notna(lo))
                and bool(pd.notna(hi))
            ):
                value_str = _format_value_with_ci(value, lo, hi)
            elif std_val is not None and bool(pd.notna(std_val)):
                value_str = f"{float(value):.4f} +/- {float(std_val):.4f}"
            else:
                value_str = f"{float(value):.4f}"

            rows.append(
                {
                    "metric": metric,
                    "best_experiment": best_row["experiment"],
                    "value": value_str,
                    "type": best_row.get("type", "unknown"),
                }
            )

    result: Optional[str] = pd.DataFrame(rows).to_markdown(
        index=False,
        disable_numparse=True,
    )
    return result if result is not None else ""


def generate_report(
    base_dir: str = "outputs/classifier",
    output_dir: str = "outputs/evaluation_report",
    selection_summary_pattern: Optional[str] = None,
    alpha: float = 0.05,
    correction_method: str = "benjamini-hochberg",
    baseline_name: Optional[str] = None,
    positive_class: Optional[int] = None,
) -> None:
    """Generate full evaluation report.

    Args:
        base_dir: Base directory for classifier experiments.
        output_dir: Output directory for report files.
        selection_summary_pattern: Optional glob pattern for selection summary JSONs.
        alpha: Significance threshold for statistical testing.
        correction_method: P-value correction method.
        baseline_name: Specific baseline experiment to compare against. If None,
            the baseline with the highest mean positive-class recall is
            auto-selected.
        positive_class: Index of the positive/abnormal class. If None, it is
            auto-detected from the evaluation.json files (defaults to 1 for
            legacy binary results).
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load results
    results = load_evaluation_results(base_dir)
    _logger.info(f"Found {len(results)} evaluation results")

    if not results:
        _logger.warning("No evaluation results found. Run evaluations first.")
        return

    # Resolve which class is the positive (abnormal) one for metric naming.
    pos_class = resolve_positive_class(results, positive_class)
    metrics = key_metrics(pos_class)

    df = build_comparison_dataframe(results)

    # If multi-seed, aggregate to mean +/- std for tables 2 and 3
    is_multi_seed = "seed" in df.columns
    display_df = build_mean_std_dataframe(df, metrics) if is_multi_seed else df

    # Build report
    n_experiments = len(display_df)
    n_baselines = len(display_df[display_df["type"] == "baseline"])
    n_synthetic = len(display_df[display_df["type"] == "synthetic"])
    n_transfer = len(display_df[display_df["type"] == "transfer"])

    report_lines = [
        "# Evaluation Report: Synthetic Augmentation Effectiveness",
        "",
        f"Total experiments: {n_experiments}",
        f"Baselines: {n_baselines}",
        f"Synthetic augmentation: {n_synthetic}",
        f"Transfer (frozen-depth): {n_transfer}",
    ]
    if is_multi_seed and "n_seeds" in display_df.columns:
        seed_min = int(display_df["n_seeds"].min())  # type: ignore[arg-type]
        seed_max = int(display_df["n_seeds"].max())  # type: ignore[arg-type]
        report_lines.append(f"Seeds per experiment: {seed_min}-{seed_max}")
    report_lines.append("")

    # Table 1: Generation quality (from selection summaries)
    if selection_summary_pattern:
        report_lines.append("## Table 1: Generation Quality")
        report_lines.append("")
        gen_results = []
        for json_path in sorted(glob(selection_summary_pattern)):
            path = Path(json_path)
            try:
                with open(json_path, encoding="utf-8") as f:
                    summary = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                _logger.warning(f"Skipping malformed file {json_path}: {e}")
                continue
            if not isinstance(summary, dict):
                _logger.warning(
                    "Skipping malformed file %s: expected a JSON object, got %s",
                    json_path,
                    type(summary).__name__,
                )
                continue

            entry: Dict[str, Any] = {"path": str(path)}
            reserved_keys = set(entry.keys())
            conflicts = reserved_keys & summary.keys()
            if conflicts:
                _logger.warning(f"Skipping reserved keys in {json_path}: {conflicts}")
                summary = {k: v for k, v in summary.items() if k not in conflicts}
            entry.update(summary)
            gen_results.append(entry)

        if gen_results:
            gen_df = pd.DataFrame(gen_results)
            gen_table: Optional[str] = gen_df.to_markdown(index=False, floatfmt=".4f")
            report_lines.append(gen_table or "")
        else:
            report_lines.append("No generation quality data found.")
        report_lines.append("")

    # Table 2: Classifier performance
    report_lines.append("## Table 2: Classifier Performance")
    report_lines.append("")
    report_lines.append(generate_classifier_table(display_df, pos_class))
    report_lines.append("")

    # Table 3: Best config per metric
    report_lines.append("## Table 3: Best Configuration per Metric")
    report_lines.append("")
    report_lines.append(generate_best_per_metric(display_df, pos_class))
    report_lines.append("")

    # Key comparisons (best baseline vs best non-baseline variant: synthetic or transfer)
    baselines = display_df[display_df["type"] == "baseline"]
    synthetics = display_df[display_df["type"].isin(["synthetic", "transfer"])]

    if not baselines.empty and not synthetics.empty:
        report_lines.append("## Key Comparisons")
        report_lines.append("")

        # Best baseline vs best synthetic
        for metric in [
            f"recall_{pos_class}",
            "balanced_accuracy",
            f"f1_{pos_class}",
            "pr_auc",
        ]:
            if metric not in display_df.columns:
                continue

            bl_best_idx = baselines[metric].idxmax()  # type: ignore[union-attr]
            syn_best_idx = synthetics[metric].idxmax()  # type: ignore[union-attr]
            # Skip if either index is NaN (all-NaN column)
            if bool(pd.isna(bl_best_idx)) or bool(pd.isna(syn_best_idx)):
                continue

            best_baseline_val = float(baselines.loc[bl_best_idx, metric])
            best_synthetic_val = float(synthetics.loc[syn_best_idx, metric])
            best_baseline_name = baselines.loc[bl_best_idx, "experiment"]
            best_synthetic_name = synthetics.loc[syn_best_idx, "experiment"]
            delta = best_synthetic_val - best_baseline_val
            sign = "+" if delta >= 0 else ""

            # Format with CI if available
            lower_col = f"{metric}_ci_lower"
            upper_col = f"{metric}_ci_upper"
            bl_lo = (
                baselines.loc[bl_best_idx, lower_col]
                if lower_col in display_df.columns
                else None
            )
            bl_hi = (
                baselines.loc[bl_best_idx, upper_col]
                if upper_col in display_df.columns
                else None
            )
            syn_lo = (
                synthetics.loc[syn_best_idx, lower_col]
                if lower_col in display_df.columns
                else None
            )
            syn_hi = (
                synthetics.loc[syn_best_idx, upper_col]
                if upper_col in display_df.columns
                else None
            )

            bl_str = _format_value_with_ci(best_baseline_val, bl_lo, bl_hi)
            syn_str = _format_value_with_ci(best_synthetic_val, syn_lo, syn_hi)

            report_lines.append(
                f"- **{metric}**: best baseline={bl_str} "
                f"({best_baseline_name}), "
                f"best variant={syn_str} "
                f"({best_synthetic_name}), delta={sign}{delta:.4f}"
            )

        report_lines.append("")

    # Table 4: Statistical significance (multi-seed only)
    # Uses raw per-seed df (not aggregated display_df) for paired testing
    if is_multi_seed:
        stat_table = generate_statistical_comparison_table(
            df,
            alpha=alpha,
            correction_method=correction_method,
            baseline_name=baseline_name,
            positive_class=pos_class,
        )
        if stat_table:
            report_lines.append(
                "## Table 4: Statistical Significance (Paired t-test + Cohen's d)"
            )
            report_lines.append("")
            report_lines.append(stat_table)
            report_lines.append("")

    # Write report
    report_text = "\n".join(report_lines)

    # Save markdown
    report_md_path = output_path / "evaluation_report.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    _logger.info(f"Report saved to: {report_md_path}")

    # Save CSV
    csv_path = output_path / "evaluation_results.csv"
    display_df.to_csv(csv_path, index=False)
    _logger.info(f"CSV saved to: {csv_path}")

    # Log summary
    _logger.info("Report summary:\n%s", report_text)


def main() -> None:
    """CLI entry point for evaluation report generation."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate evaluation report")
    parser.add_argument(
        "--base-dir",
        default="outputs/classifier",
        help="Base directory for classifier experiments",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/evaluation_report",
        help="Output directory for report files",
    )
    parser.add_argument(
        "--selection-summary-pattern",
        default=None,
        help="Glob pattern for selection summary JSONs",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance threshold for statistical testing (default: 0.05)",
    )
    parser.add_argument(
        "--correction-method",
        default="benjamini-hochberg",
        choices=["benjamini-hochberg", "bonferroni"],
        help="P-value correction method (default: benjamini-hochberg)",
    )
    parser.add_argument(
        "--baseline-name",
        default=None,
        help=(
            "Specific baseline experiment to compare against "
            "(default: auto-select highest mean positive-class recall)"
        ),
    )
    parser.add_argument(
        "--positive-class-index",
        type=int,
        default=None,
        help=(
            "Index of the positive/abnormal class for per-class metrics "
            "(default: auto-detect from evaluation.json, falling back to 1)"
        ),
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    generate_report(
        base_dir=args.base_dir,
        output_dir=args.output_dir,
        selection_summary_pattern=args.selection_summary_pattern,
        alpha=args.alpha,
        correction_method=args.correction_method,
        baseline_name=args.baseline_name,
        positive_class=args.positive_class_index,
    )


if __name__ == "__main__":
    main()
