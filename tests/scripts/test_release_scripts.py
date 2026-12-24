"""Unit tests for the pool builder and the analysis helpers of the paper."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.analysis.budget_trend import load
from scripts.analysis.comparisons import sens_at_spec, stats_row


def _selection(
    tmp: Path, entries: list, n_samples: int, value: int = 80
) -> tuple[Path, Path]:
    gen = tmp / "gen"
    gen.mkdir()
    for i in range(n_samples):
        (gen / f"sample_{i:04d}.png").write_bytes(b"x")
    (gen / "generated_samples.png").write_bytes(b"x")
    sel = tmp / "reports" / "accepted_samples.json"
    sel.parent.mkdir()
    data = {"metadata": {"selection_value": value}, "train": entries}
    sel.write_text(json.dumps(data))
    return sel, gen


def _run(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    root = Path(__file__).resolve().parents[2]
    return subprocess.run(
        [sys.executable, "-m", "scripts.build_pool", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(root)},
    )


@pytest.mark.unit
def test_build_pool_cleanup_drops_grid_and_duplicates(tmp_path):
    g = tmp_path / "gen"
    entries = [
        {"path": str(g / "generated_samples.png"), "label": 1, "score": 0.0},
        {"path": str(g / "sample_0002.png"), "label": 1, "score": 0.5},
        {"path": str(g / "sample_0001.png"), "label": 1, "score": 0.3},
        {"path": str(g / "sample_0001.png"), "label": 1, "score": 0.2},
        {"path": str(g / "sample_0003.png"), "label": 1, "score": 0.9},
        {"path": str(g / "sample_0000.png"), "label": 1, "score": 0.5},
    ]
    sel, gen = _selection(tmp_path, entries, n_samples=4, value=50)
    out = tmp_path / "pool.json"
    r = _run(tmp_path, str(sel), str(gen), str(out), "--cleanup", "--expect", "2")
    assert r.returncode == 0, r.stderr
    pool = json.loads(out.read_text())
    # ceil(4 * 50 / 100) = 2: lowest score first, ties broken by path, duplicates keep the lowest score
    assert [e["path"] for e in pool["train"]] == [
        "gen/sample_0001.png",
        "gen/sample_0000.png",
    ]
    assert pool["train"][0]["score"] == 0.2
    assert pool["metadata"]["cleanup"]["n_generated"] == 4


@pytest.mark.unit
def test_build_pool_in_place_keeps_raw_and_is_rerunnable(tmp_path):
    g = tmp_path / "gen"
    entries = [
        {"path": str(g / f"sample_000{i}.png"), "label": 1, "score": i}
        for i in range(3)
    ]
    sel, gen = _selection(tmp_path, entries, n_samples=3)
    for _ in range(2):
        r = _run(tmp_path, str(sel), str(gen), str(sel))
        assert r.returncode == 0, r.stderr
    raw = json.loads(sel.with_name("accepted_samples.raw.json").read_text())
    assert raw["train"] == entries
    assert [e["path"] for e in json.loads(sel.read_text())["train"]] == [
        f"gen/sample_000{i}.png" for i in range(3)
    ]


@pytest.mark.unit
def test_build_pool_rejects_wrong_count(tmp_path):
    g = tmp_path / "gen"
    entries = [{"path": str(g / "sample_0000.png"), "label": 1, "score": 0.1}]
    sel, gen = _selection(tmp_path, entries, n_samples=1)
    r = _run(tmp_path, str(sel), str(gen), str(tmp_path / "p.json"), "--expect", "2")
    assert r.returncode != 0
    assert not (tmp_path / "p.json").exists()


@pytest.mark.unit
def test_sens_at_spec():
    targets = np.array([0] * 20 + [1] * 4)
    score = np.concatenate([np.linspace(0, 1, 20), [0.99, 2.0, 3.0, 0.1]])
    # threshold = the 19th lowest negative (ceil(0.95 * 20) - 1 = 18): positives above it
    assert sens_at_spec(targets, score) == pytest.approx(0.75)
    assert np.isnan(sens_at_spec(np.zeros(3, int), np.arange(3.0)))


@pytest.mark.unit
def test_stats_row_corrected_ci_is_wider():
    ref = {i: 0.5 for i in range(10)}
    treat = {i: 0.5 + 0.01 * (i % 3) for i in range(10)}
    r = stats_row(ref, treat, 0.25, "pr_auc")
    assert r["delta"] == pytest.approx(np.mean([0.01 * (i % 3) for i in range(10)]))
    assert r["corr_ci95_hi"] - r["corr_ci95_lo"] > r["ci95_hi"] - r["ci95_lo"]
    assert r["n_splits"] == 10 and "corr_equiv_0.02" in r


@pytest.mark.unit
def test_budget_load_strips_level_prefix(tmp_path):
    m = {
        k: 0.5
        for k in [
            "pr_auc",
            "roc_auc",
            "f1_1",
            "precision_1",
            "recall_1",
            "balanced_accuracy",
        ]
    }
    for arm in ("ft-layer34__us", "ft-layer34__d1x"):
        f = tmp_path / f"split64/budget/n64-{arm}/seed0/reports/evaluation.json"
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps({**m, "split": "test"}))
    v = tmp_path / "split64/budget/n64-ft-layer34__us/seed1/reports/evaluation.json"
    v.parent.mkdir(parents=True)
    v.write_text(json.dumps({**m, "split": "val"}))
    data = load(tmp_path)
    assert set(data) == {64}
    assert set(data[64]) == {"ft-layer34__us", "ft-layer34__d1x"}
    assert set(data[64]["ft-layer34__us"]) == {0}


def _run_random(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    root = Path(__file__).resolve().parents[2]
    return subprocess.run(
        [sys.executable, "-m", "scripts.build_random_pool", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(root)},
    )


@pytest.mark.unit
def test_build_random_pool_draw_is_fixed_and_skips_grid(tmp_path):
    gen = tmp_path / "gen"
    gen.mkdir()
    for i in range(20):
        (gen / f"sample_{i:04d}.png").write_bytes(bytes([i]))
    (gen / "generated_samples.png").write_bytes(b"grid")
    out = tmp_path / "pool.json"
    r = _run_random(
        tmp_path, "gen", "pool.json", "--split", "3", "--n", "5", "--expect", "20"
    )
    assert r.returncode == 0, r.stderr
    data = json.loads(out.read_text())
    names = [Path(e["path"]).name for e in data["train"]]
    from scripts.build_random_pool import draw

    assert names == [f.name for f in draw(sorted(gen.glob("sample_*.png")), 3, 5)]
    assert len(set(names)) == 5 and "generated_samples.png" not in names
    assert all(e["path"].startswith("gen/") and e["label"] == 1 for e in data["train"])
    assert data["metadata"]["seed"] == "random-select-split3"


@pytest.mark.unit
def test_build_random_pool_rejects_wrong_count(tmp_path):
    (tmp_path / "gen").mkdir()
    (tmp_path / "gen" / "sample_0000.png").write_bytes(b"x")
    r = _run_random(
        tmp_path, "gen", "pool.json", "--split", "0", "--n", "1", "--expect", "2"
    )
    assert r.returncode != 0


@pytest.mark.unit
def test_additional_checks_covers_every_cell():
    from scripts.analysis.additional_checks import comparisons

    c = comparisons()
    fam = {f: sum(x["family"] == f for x in c) for f in "ABC"}
    assert fam == {"A": 30, "B": 5, "C": 4}
    assert {x["treat"][1] for x in c if x["family"] == "B"} == {"ft-full__d4"}
