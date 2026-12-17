"""Tests for dataset balancing utilities.

This module tests downsample_dataset() and upsample_dataset() functions
for handling imbalanced datasets.
"""

import pytest
import torch

from src.utils.data.balancing import (
    downsample_dataset,
    upsample_dataset,
    upsample_minority_by,
)
from src.utils.data.datasets import BaseDataset

# =============================================================================
# Helper: Mock Dataset
# =============================================================================


class MockImbalancedDataset(BaseDataset):
    """Mock dataset with configurable class distribution for testing."""

    def __init__(self, class_counts, return_labels=True):
        """Create a mock dataset with given class counts.

        Args:
            class_counts: Dict mapping class index to number of samples
            return_labels: Whether to return labels
        """
        self._targets = []
        self._classes = [f"class_{i}" for i in sorted(class_counts.keys())]
        self.return_labels = return_labels

        for cls_idx in sorted(class_counts.keys()):
            self._targets.extend([cls_idx] * class_counts[cls_idx])

    def __len__(self):
        return len(self._targets)

    def __getitem__(self, index):
        # Return dummy data
        image = torch.randn(3, 8, 8)
        label = self._targets[index]
        if self.return_labels:
            return image, label
        return image

    def get_classes(self):
        return list(self._classes)

    def get_class_counts(self):
        from collections import Counter

        counts = Counter(self._targets)
        return {self._classes[k]: v for k, v in counts.items()}

    @property
    def targets(self):
        return list(self._targets)

    @property
    def classes(self):
        return list(self._classes)


# =============================================================================
# Unit Tests: downsample_dataset
# =============================================================================


@pytest.mark.unit
class TestDownsampleDataset:
    """Test downsample_dataset function."""

    def test_equal_ratio_produces_equal_classes(self):
        """Test that target_ratio=1.0 produces equal class counts."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})
        subset = downsample_dataset(dataset, target_ratio=1.0, seed=42)

        # Count classes in the subset
        class_counts = {}
        for idx in subset.indices:
            label = dataset.targets[idx]
            class_counts[label] = class_counts.get(label, 0) + 1

        assert class_counts[0] == 20  # Majority downsampled to minority count
        assert class_counts[1] == 20  # Minority unchanged
        assert len(subset) == 40

    def test_half_ratio(self):
        """Test that target_ratio=0.5 produces 2:1 majority:minority ratio."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})
        subset = downsample_dataset(dataset, target_ratio=0.5, seed=42)

        class_counts = {}
        for idx in subset.indices:
            label = dataset.targets[idx]
            class_counts[label] = class_counts.get(label, 0) + 1

        # target_majority_count = minority_count / target_ratio = 20 / 0.5 = 40
        assert class_counts[0] == 40
        assert class_counts[1] == 20
        assert len(subset) == 60

    def test_reproducibility_same_seed(self):
        """Test that same seed produces same results."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})
        subset1 = downsample_dataset(dataset, target_ratio=1.0, seed=42)
        subset2 = downsample_dataset(dataset, target_ratio=1.0, seed=42)

        assert subset1.indices == subset2.indices

    def test_different_seed_different_results(self):
        """Test that different seeds produce different results."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})
        subset1 = downsample_dataset(dataset, target_ratio=1.0, seed=42)
        subset2 = downsample_dataset(dataset, target_ratio=1.0, seed=123)

        # Same class distribution but different indices
        assert subset1.indices != subset2.indices

    def test_does_not_corrupt_global_random_state(self):
        """Test that local generator doesn't affect global random state."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})

        # Set global state
        torch.manual_seed(99)
        expected = torch.randn(5)

        # Reset and run downsample
        torch.manual_seed(99)
        downsample_dataset(dataset, target_ratio=1.0, seed=42)
        actual = torch.randn(5)

        assert torch.allclose(expected, actual)

    def test_empty_dataset_raises(self):
        """Test that empty dataset raises ValueError."""
        dataset = MockImbalancedDataset({})
        dataset._targets = []
        with pytest.raises(ValueError, match="no samples"):
            downsample_dataset(dataset, target_ratio=1.0, seed=42)

    def test_no_targets_attribute_raises(self):
        """Test that dataset without targets raises AttributeError."""

        class NoTargets:
            pass

        with pytest.raises(AttributeError, match="targets"):
            downsample_dataset(NoTargets(), target_ratio=1.0, seed=42)  # type: ignore[arg-type]

    def test_already_balanced_dataset(self):
        """Test that already balanced dataset is unchanged in count."""
        dataset = MockImbalancedDataset({0: 50, 1: 50})
        subset = downsample_dataset(dataset, target_ratio=1.0, seed=42)

        class_counts = {}
        for idx in subset.indices:
            label = dataset.targets[idx]
            class_counts[label] = class_counts.get(label, 0) + 1

        assert class_counts[0] == 50
        assert class_counts[1] == 50


# =============================================================================
# Unit Tests: upsample_dataset
# =============================================================================


@pytest.mark.unit
class TestUpsampleDataset:
    """Test upsample_dataset function."""

    def test_equal_ratio_produces_equal_classes(self):
        """Test that target_ratio=1.0 produces equal class counts."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})
        subset = upsample_dataset(dataset, target_ratio=1.0, seed=42)

        class_counts = {}
        for idx in subset.indices:
            label = dataset.targets[idx]
            class_counts[label] = class_counts.get(label, 0) + 1

        assert class_counts[0] == 100  # Majority unchanged
        assert class_counts[1] == 100  # Minority upsampled
        assert len(subset) == 200

    def test_half_ratio(self):
        """Test that target_ratio=0.5 produces half the majority count for minority."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})
        subset = upsample_dataset(dataset, target_ratio=0.5, seed=42)

        class_counts = {}
        for idx in subset.indices:
            label = dataset.targets[idx]
            class_counts[label] = class_counts.get(label, 0) + 1

        # target_minority_count = majority_count * target_ratio = 100 * 0.5 = 50
        assert class_counts[0] == 100
        assert class_counts[1] == 50
        assert len(subset) == 150

    def test_reproducibility_same_seed(self):
        """Test that same seed produces same results."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})
        subset1 = upsample_dataset(dataset, target_ratio=1.0, seed=42)
        subset2 = upsample_dataset(dataset, target_ratio=1.0, seed=42)

        assert subset1.indices == subset2.indices

    def test_different_seed_different_results(self):
        """Test that different seeds produce different results."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})
        subset1 = upsample_dataset(dataset, target_ratio=1.0, seed=42)
        subset2 = upsample_dataset(dataset, target_ratio=1.0, seed=123)

        assert subset1.indices != subset2.indices

    def test_does_not_corrupt_global_random_state(self):
        """Test that local generator doesn't affect global random state."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})

        torch.manual_seed(99)
        expected = torch.randn(5)

        torch.manual_seed(99)
        upsample_dataset(dataset, target_ratio=1.0, seed=42)
        actual = torch.randn(5)

        assert torch.allclose(expected, actual)

    def test_already_balanced_no_extra(self):
        """Test that already balanced dataset gets no extra samples."""
        dataset = MockImbalancedDataset({0: 50, 1: 50})
        subset = upsample_dataset(dataset, target_ratio=1.0, seed=42)

        assert len(subset) == 100  # No extra samples added

    def test_duplicated_indices_come_from_minority(self):
        """Test that extra indices are from the minority class."""
        dataset = MockImbalancedDataset({0: 100, 1: 20})
        subset = upsample_dataset(dataset, target_ratio=1.0, seed=42)

        # Extra indices (beyond original) should all be minority class
        original_count = len(dataset)
        extra_indices = subset.indices[original_count:]
        for idx in extra_indices:
            assert dataset.targets[idx] == 1  # Minority class

    def test_empty_dataset_raises(self):
        """Test that empty dataset raises ValueError."""
        dataset = MockImbalancedDataset({})
        dataset._targets = []
        with pytest.raises(ValueError, match="no samples"):
            upsample_dataset(dataset, target_ratio=1.0, seed=42)


# =============================================================================
# Unit Tests: multi-class balancing (3+ classes)
# =============================================================================


def _class_counts(dataset, subset):
    """Count samples per class label within a Subset."""
    counts = {}
    for idx in subset.indices:
        label = dataset.targets[idx]
        counts[label] = counts.get(label, 0) + 1
    return counts


@pytest.mark.unit
class TestMultiClassBalancing:
    """Test that balancing generalizes correctly to 3+ classes."""

    def test_downsample_three_classes_equal_ratio(self):
        """Every class is reduced to the smallest class count at ratio=1.0."""
        dataset = MockImbalancedDataset({0: 100, 1: 20, 2: 50})
        subset = downsample_dataset(dataset, target_ratio=1.0, seed=42)

        counts = _class_counts(dataset, subset)
        # target_count = min_count / 1.0 = 20; every class capped at 20
        assert counts == {0: 20, 1: 20, 2: 20}
        assert len(subset) == 60

    def test_downsample_three_classes_keeps_smallest_whole(self):
        """Classes already at/below the target count are kept entirely."""
        dataset = MockImbalancedDataset({0: 100, 1: 20, 2: 50})
        # target_count = 20 / 0.5 = 40; class 1 (20) stays, others capped at 40
        subset = downsample_dataset(dataset, target_ratio=0.5, seed=42)

        counts = _class_counts(dataset, subset)
        assert counts == {0: 40, 1: 20, 2: 40}

    def test_upsample_three_classes_equal_ratio(self):
        """Every class is duplicated up to the largest class count at ratio=1.0."""
        dataset = MockImbalancedDataset({0: 100, 1: 20, 2: 50})
        subset = upsample_dataset(dataset, target_ratio=1.0, seed=42)

        counts = _class_counts(dataset, subset)
        # target_count = max_count * 1.0 = 100; every class brought up to 100
        assert counts == {0: 100, 1: 100, 2: 100}
        assert len(subset) == 300

    def test_upsample_three_classes_extra_from_correct_class(self):
        """Duplicated indices for each minority class come from that class."""
        dataset = MockImbalancedDataset({0: 100, 1: 20, 2: 50})
        subset = upsample_dataset(dataset, target_ratio=1.0, seed=42)

        # The first len(dataset) indices are the originals; the rest are extras.
        extra_indices = subset.indices[len(dataset) :]
        extra_labels = [dataset.targets[i] for i in extra_indices]
        # Class 0 needs no extras; classes 1 and 2 do.
        assert 0 not in extra_labels
        assert extra_labels.count(1) == 80  # 100 - 20
        assert extra_labels.count(2) == 50  # 100 - 50

    def test_downsample_multiclass_reproducible(self):
        """Same seed yields identical indices for multi-class downsampling."""
        dataset = MockImbalancedDataset({0: 100, 1: 20, 2: 50})
        s1 = downsample_dataset(dataset, target_ratio=1.0, seed=7)
        s2 = downsample_dataset(dataset, target_ratio=1.0, seed=7)
        assert s1.indices == s2.indices

    def test_upsample_multiclass_reproducible(self):
        """Same seed yields identical indices for multi-class upsampling."""
        dataset = MockImbalancedDataset({0: 100, 1: 20, 2: 50})
        s1 = upsample_dataset(dataset, target_ratio=1.0, seed=7)
        s2 = upsample_dataset(dataset, target_ratio=1.0, seed=7)
        assert s1.indices == s2.indices

    def test_non_positive_target_ratio_raises(self):
        """A non-positive target_ratio is rejected by both functions."""
        dataset = MockImbalancedDataset({0: 100, 1: 20, 2: 50})
        with pytest.raises(ValueError, match=r"target_ratio must be a number in"):
            downsample_dataset(dataset, target_ratio=0.0, seed=42)
        with pytest.raises(ValueError, match=r"target_ratio must be a number in"):
            upsample_dataset(dataset, target_ratio=-1.0, seed=42)

    def test_target_ratio_above_one_raises(self):
        """A target_ratio > 1.0 is rejected so the smallest/largest class is
        never crossed (matches the classifier config contract)."""
        dataset = MockImbalancedDataset({0: 100, 1: 20, 2: 50})
        with pytest.raises(ValueError, match=r"target_ratio must be a number in"):
            downsample_dataset(dataset, target_ratio=1.5, seed=42)
        with pytest.raises(ValueError, match=r"target_ratio must be a number in"):
            upsample_dataset(dataset, target_ratio=2.0, seed=42)

    def test_boolean_target_ratio_raises(self):
        """A boolean target_ratio is rejected (bool is a subclass of int)."""
        dataset = MockImbalancedDataset({0: 100, 1: 20, 2: 50})
        with pytest.raises(ValueError, match=r"target_ratio must be a number in"):
            downsample_dataset(dataset, target_ratio=True, seed=42)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"target_ratio must be a number in"):
            upsample_dataset(dataset, target_ratio=True, seed=42)  # type: ignore[arg-type]


@pytest.mark.unit
class TestUpsampleMinorityBy:
    """Test upsample_minority_by (a fixed number of duplicated minority samples)."""

    def _counts(self, dataset, subset):
        counts = {}
        for idx in subset.indices:
            label = dataset.targets[idx]
            counts[label] = counts.get(label, 0) + 1
        return counts

    def test_adds_exact_number_to_smallest_class(self):
        dataset = MockImbalancedDataset({0: 100, 1: 20})
        subset = upsample_minority_by(dataset, add_samples=42, seed=0)
        assert self._counts(dataset, subset) == {0: 100, 1: 62}
        assert len(subset) == 162

    def test_may_exceed_largest_class(self):
        # Unlike target_ratio, the minority can end up larger than the majority.
        dataset = MockImbalancedDataset({0: 30, 1: 10})
        subset = upsample_minority_by(dataset, add_samples=35, seed=0)
        assert self._counts(dataset, subset) == {0: 30, 1: 45}

    def test_originals_first_then_minority_duplicates(self):
        dataset = MockImbalancedDataset({0: 10, 1: 4})
        subset = upsample_minority_by(dataset, add_samples=6, seed=3)
        assert list(subset.indices[:14]) == list(range(14))
        assert all(dataset.targets[i] == 1 for i in subset.indices[14:])

    def test_reproducible_and_seed_dependent(self):
        dataset = MockImbalancedDataset({0: 50, 1: 10})
        a = upsample_minority_by(dataset, add_samples=20, seed=1).indices
        b = upsample_minority_by(dataset, add_samples=20, seed=1).indices
        c = upsample_minority_by(dataset, add_samples=20, seed=2).indices
        assert list(a) == list(b)
        assert list(a) != list(c)

    def test_does_not_touch_global_rng(self):
        dataset = MockImbalancedDataset({0: 50, 1: 10})
        torch.manual_seed(0)
        expected = torch.rand(1)
        torch.manual_seed(0)
        upsample_minority_by(dataset, add_samples=5, seed=9)
        assert torch.equal(torch.rand(1), expected)

    @pytest.mark.parametrize("bad", [0, -1, 1.5, True, None])
    def test_invalid_add_samples_rejected(self, bad):
        dataset = MockImbalancedDataset({0: 10, 1: 4})
        with pytest.raises(ValueError, match="add_samples must be a positive integer"):
            upsample_minority_by(dataset, add_samples=bad, seed=0)  # type: ignore[arg-type]

    def test_tied_smallest_classes_rejected(self):
        dataset = MockImbalancedDataset({0: 10, 1: 4, 2: 4})
        with pytest.raises(ValueError, match="single smallest class"):
            upsample_minority_by(dataset, add_samples=2, seed=0)

    def test_empty_dataset_rejected(self):
        dataset = MockImbalancedDataset({})
        with pytest.raises(ValueError, match="no samples"):
            upsample_minority_by(dataset, add_samples=2, seed=0)

    def test_missing_targets_rejected(self):
        with pytest.raises(AttributeError, match="targets"):
            upsample_minority_by(object(), add_samples=2, seed=0)  # type: ignore[arg-type]
