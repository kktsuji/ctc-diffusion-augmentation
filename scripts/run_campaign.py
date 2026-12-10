"""Run a research campaign defined by ``<campaign>/configs/sweep.yaml``.

``--sweep`` selects another ``sweep*.yaml`` file in ``configs/`` (for campaigns
with several stages, e.g. ``sweep-train.yaml`` then ``sweep.yaml``).

Expands the sweep into one config per (condition, split, seed), stores them
under ``<campaign>/configs/runs/`` with campaign-relative paths, and runs each
with ``python -m src.main`` from the repository root. Paths are resolved
against the campaign folder only at run time, so the campaign stays portable.
Runs whose done marker (e.g. ``reports/evaluation.json``) exists are skipped,
so an interrupted campaign resumes where it stopped.

Usage:
    python -m scripts.run_campaign experiments/<name> [--expand-only]
        [--only SUBSTRING] [--jobs N] [--force] [--sweep FILE]
"""

import argparse
import logging
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import IO, Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml

from scripts.campaign_config import Run, load_campaign, resolve_paths

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent


def write_run_configs(
    campaign_dir: Path,
    runs: List[Run],
    done_marker: str,
    rerun: Optional[Set[Tuple[str, int, int]]] = None,
) -> List[Run]:
    """Store every expanded per-run config (campaign-relative paths).

    The stored config of a completed run is the record of what actually ran,
    so it is never overwritten unless that run is about to be re-run (its
    ``(name, split, seed)`` is in ``rerun``, i.e. ``--force``). If the
    sweep now expands to a different config for a completed run, that run is
    returned as *stale*: its outputs no longer match the sweep definition.
    Runs that are not complete always get the current expansion written, since
    their stored config describes what will run next.

    Returns:
        Completed runs whose stored config differs from the current expansion.
    """
    stale: List[Run] = []
    for run in runs:
        path = campaign_dir / run.config_path
        if (
            path.exists()
            and is_done(campaign_dir, run, done_marker)
            and (run.name, run.split, run.seed) not in (rerun or set())
        ):
            with open(path, encoding="utf-8") as f:
                if yaml.safe_load(f) != run.config:
                    stale.append(run)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(run.config, f, sort_keys=False, allow_unicode=True)
    return stale


def is_done(campaign_dir: Path, run: Run, done_marker: str) -> bool:
    return (campaign_dir / run.output_dir / done_marker).exists()


def run_one(
    campaign_dir: Path,
    run: Run,
    path_keys: List[str],
    python: str = sys.executable,
    done_marker: Optional[str] = None,
) -> bool:
    """Run one config via ``python -m src.main``; returns True on success.

    The resolved (absolute-path) config is written to a temporary file that is
    removed afterwards; ``src.main`` itself snapshots it into the run's logs.
    If the run fails, its ``done_marker`` is removed even if the experiment
    wrote it before failing, so the run is retried rather than skipped.
    """
    resolved = resolve_paths(run.config, path_keys, campaign_dir)
    fd, tmp_name = tempfile.mkstemp(prefix="campaign-run-", suffix=".yaml")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yaml.safe_dump(resolved, f, sort_keys=False, allow_unicode=True)
        # Stream the child's output to temporary files instead of pipes, so a
        # long or chatty run (e.g. progress bars) never accumulates in memory;
        # only the tails are read back, and only on failure.
        with (
            tempfile.TemporaryFile() as out,
            tempfile.TemporaryFile() as err,
        ):
            try:
                returncode: Optional[int] = subprocess.run(
                    [python, "-m", "src.main", tmp_name],
                    cwd=REPO_ROOT,
                    stdout=out,
                    stderr=err,
                ).returncode
            except OSError as e:
                # The interpreter could not be started (missing, not executable):
                # a failure of this run, not of the whole campaign.
                returncode = None
                failure_output = f"could not start {python}: {e}"
            else:
                failure_output = (
                    format_failure_output(_tail_text(out), _tail_text(err))
                    if returncode != 0
                    else ""
                )
    finally:
        Path(tmp_name).unlink(missing_ok=True)
    if returncode != 0:
        if done_marker is not None:
            (campaign_dir / run.output_dir / done_marker).unlink(missing_ok=True)
        logger.error(
            f"FAILED {run.config_path} (exit {returncode}); "
            f"run logs: {campaign_dir / run.output_dir / 'logs'}\n{failure_output}"
        )
        return False
    return True


def _tail_text(f: IO[bytes], max_bytes: int = 65536) -> str:
    """Decode at most the last ``max_bytes`` of a binary file object."""
    f.seek(0, os.SEEK_END)
    f.seek(max(0, f.tell() - max_bytes))
    return f.read().decode("utf-8", errors="replace")


def format_failure_output(stdout: Optional[str], stderr: Optional[str]) -> str:
    """Tail of a failed run's output.

    ``src.main`` logs (including the exception) to stdout, while stderr mostly
    carries library warnings and progress bars. So the stdout tail comes first,
    with the stderr tail after it.
    """
    parts = []
    for label, text, n in (("stdout", stdout, 8), ("stderr", stderr, 4)):
        lines = (text or "").strip().splitlines()
        if lines:
            parts.append(f"--- {label} (last {min(n, len(lines))} lines) ---")
            parts.extend(lines[-n:])
    return "\n".join(parts) if parts else "(no output)"


def run_campaign(
    campaign_dir: Path,
    expand_only: bool = False,
    only: Optional[str] = None,
    jobs: int = 1,
    force: bool = False,
    sweep_file: str = "sweep.yaml",
) -> Dict[str, Any]:
    """Expand and run a campaign; returns a summary dict."""
    campaign_dir = campaign_dir.resolve()
    sweep, runs = load_campaign(campaign_dir, sweep_file)
    selected = [r for r in runs if only is None or only in r.name]
    selected_ids = {(r.name, r.split, r.seed) for r in selected}
    # --expand-only runs nothing, so even with --force no record is replaced.
    forced = force and not expand_only
    rerun = selected_ids if forced else set()
    stale = write_run_configs(campaign_dir, runs, sweep["done_marker"], rerun)
    if forced:
        # Drop the old done markers of the runs about to be redone, so that a
        # failed re-run is retried later instead of being skipped as complete
        # with old outputs under its new stored config. Other outputs are kept.
        for run in selected:
            (campaign_dir / run.output_dir / sweep["done_marker"]).unlink(
                missing_ok=True
            )
    for run in stale:
        logger.warning(
            f"STALE {run.config_path}: the run is complete but the sweep now expands "
            "to a different config. Its stored config (what actually ran) is kept; "
            "re-run with --force to redo it under the new definition."
        )
    # The split file is a path too; resolve it even if path_keys omits it.
    path_keys = list(dict.fromkeys([sweep["splits"]["key"], *sweep["path_keys"]]))
    conditions = sorted({r.name for r in runs})
    logger.info(
        f"Campaign {campaign_dir.name}: {len(conditions)} conditions, "
        f"{len(runs)} runs; configs written to {campaign_dir / 'configs' / 'runs'}"
    )

    todo = [
        r
        for r in selected
        if forced or not is_done(campaign_dir, r, sweep["done_marker"])
    ]
    summary: Dict[str, Any] = {
        "conditions": len(conditions),
        "runs": len(runs),
        "selected": len(selected),
        "skipped_done": len(selected) - len(todo),
        "succeeded": 0,
        "failed": [],
        "stale": [str(r.config_path) for r in stale],
        "stale_selected": [
            str(r.config_path)
            for r in stale
            if (r.name, r.split, r.seed) in selected_ids
        ],
    }
    if expand_only:
        logger.info(
            f"Expand only: {len(todo)} of {len(selected)} selected runs pending"
        )
        return summary

    logger.info(
        f"Running {len(todo)} runs ({summary['skipped_done']} already done) with {jobs} job(s)"
    )
    start = time.time()

    def task(item: tuple[int, Run]) -> tuple[Run, bool]:
        index, run = item
        ok = run_one(campaign_dir, run, path_keys, done_marker=sweep["done_marker"])
        logger.info(
            f"[{index}/{len(todo)}] {'ok  ' if ok else 'FAIL'} {run.name} "
            f"split{run.split} seed{run.seed} ({time.time() - start:.0f}s elapsed)"
        )
        return run, ok

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for run, ok in pool.map(task, enumerate(todo, start=1)):
            if ok:
                summary["succeeded"] += 1
            else:
                summary["failed"].append(str(run.config_path))

    logger.info(
        f"Done in {time.time() - start:.0f}s: {summary['succeeded']} succeeded, "
        f"{len(summary['failed'])} failed, {summary['skipped_done']} skipped"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run a research campaign sweep")
    parser.add_argument(
        "campaign_dir", help="Experiment folder, e.g. experiments/bloodmnist-resnet50"
    )
    parser.add_argument(
        "--expand-only", action="store_true", help="Write per-run configs, run nothing"
    )
    parser.add_argument("--only", help="Run only conditions whose name contains this")
    parser.add_argument(
        "--jobs", type=int, default=1, help="Concurrent runs (default 1)"
    )
    parser.add_argument("--force", action="store_true", help="Re-run completed runs")
    parser.add_argument(
        "--sweep",
        default="sweep.yaml",
        help="Sweep file (sweep*.yaml) in the campaign's configs/ (default sweep.yaml)",
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be >= 1")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    summary = run_campaign(
        Path(args.campaign_dir),
        expand_only=args.expand_only,
        only=args.only,
        jobs=args.jobs,
        force=args.force,
        sweep_file=args.sweep,
    )
    # STALE runs outside an --only selection are warned about, not failed on.
    return 1 if summary["failed"] or summary["stale_selected"] else 0


if __name__ == "__main__":
    sys.exit(main())
