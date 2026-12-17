"""Factory functions for creating DataLoader instances.

This module provides factory functions that replace the ClassifierDataLoader
and DiffusionDataLoader wrapper classes. They create torch DataLoader instances
directly, with support for balancing strategies (weighted sampling, downsampling,
upsampling).
"""

import json
import logging
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import transforms

from src.utils.data.balancing import (
    downsample_dataset,
    upsample_dataset,
    upsample_minority_by,
)
from src.utils.data.datasets import SplitFileDataset
from src.utils.data.samplers import compute_weights_from_config, create_weighted_sampler

_logger = logging.getLogger(__name__)


def _make_worker_init_fn(seed: int) -> Callable[[int], None]:
    """Create a worker_init_fn that seeds each DataLoader worker deterministically."""

    def _worker_init_fn(worker_id: int) -> None:
        worker_seed = seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _worker_init_fn


def _class_filter_indices(targets: List[int], label: int, *, keep: bool) -> List[int]:
    """Return indices into ``targets`` selected by class label.

    Args:
        targets: Per-sample class labels (ints or anything castable via int()).
        label: Class label to compare against.
        keep: When True, keep indices whose label equals ``label``; when False,
            keep indices whose label differs from ``label``.
    """
    if keep:
        return [i for i, target in enumerate(targets) if int(target) == label]
    return [i for i, target in enumerate(targets) if int(target) != label]


def create_train_loader(
    split_file: str,
    batch_size: int,
    transform: transforms.Compose,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
    shuffle: bool = True,
    return_labels: bool = True,
    balancing_config: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> DataLoader:
    """Create a training DataLoader from a split JSON file.

    Args:
        split_file: Path to split JSON file
        batch_size: Number of samples per batch
        transform: Transform to apply to images
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        drop_last: Whether to drop the last incomplete batch
        shuffle: Whether to shuffle training data
        return_labels: Whether to return class labels
        balancing_config: Optional balancing configuration (weighted_sampler,
            downsampling, upsampling)
        seed: Random seed for balancing and DataLoader reproducibility.
            When provided, sets generator for shuffle and worker_init_fn
            for worker-process RNG seeding. When None, no seeding is applied.

    Returns:
        DataLoader for training data

    Raises:
        FileNotFoundError: If split file doesn't exist
        ValueError: If no valid images found in split
    """
    if not Path(split_file).exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    train_dataset = SplitFileDataset(
        split_file=str(split_file),
        split="train",
        transform=transform,
        return_labels=return_labels,
    )

    sampler = None
    dataset_to_use = train_dataset

    # Apply balancing strategy if configured
    if balancing_config:
        ws_config = balancing_config.get("weighted_sampler", {})
        ds_config = balancing_config.get("downsampling", {})
        us_config = balancing_config.get("upsampling", {})

        # Priority: weighted_sampler > downsampling > upsampling
        if ws_config.get("enabled"):
            _logger.info("Applying weighted_sampler balancing strategy")
            weights = compute_weights_from_config(
                targets=train_dataset.targets,
                method=ws_config["method"],
                beta=ws_config.get("beta", 0.999),
                manual_weights=ws_config.get("manual_weights"),
            )
            _logger.info(f"Computed class weights: {weights}")
            sampler = create_weighted_sampler(
                targets=train_dataset.targets,
                class_weights=weights,
                replacement=ws_config.get("replacement", True),
                num_samples=ws_config.get("num_samples"),
            )
            shuffle = False  # sampler and shuffle are mutually exclusive

        elif ds_config.get("enabled"):
            _logger.info("Applying downsampling balancing strategy")
            dataset_to_use = downsample_dataset(
                train_dataset,
                target_ratio=ds_config.get("target_ratio", 1.0),
                seed=seed if seed is not None else 0,
            )

        elif us_config.get("enabled") and us_config.get("add_samples") is not None:
            _logger.info("Applying upsampling balancing strategy (fixed count)")
            dataset_to_use = upsample_minority_by(
                train_dataset,
                add_samples=us_config["add_samples"],
                seed=seed if seed is not None else 0,
            )

        elif us_config.get("enabled"):
            _logger.info("Applying upsampling balancing strategy")
            dataset_to_use = upsample_dataset(
                train_dataset,
                target_ratio=us_config.get("target_ratio", 1.0),
                seed=seed if seed is not None else 0,
            )

    # Set up reproducible DataLoader when seed is provided
    generator = None
    worker_init_fn = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

        worker_init_fn = _make_worker_init_fn(seed)

    return DataLoader(
        dataset_to_use,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=worker_init_fn,
    )


def create_synthetic_augmentation_dataset(
    split_file: str,
    transform: transforms.Compose,
    return_labels: bool = True,
    limit_mode: Optional[str] = None,
    max_ratio: Optional[float] = None,
    max_samples: Optional[int] = None,
    real_train_size: int = 0,
    seed: Optional[int] = None,
    keep_class: Optional[int] = None,
) -> Union[SplitFileDataset, Subset]:
    """Create a dataset of synthetic (generated) images for augmentation.

    Loads generated images from a sample-selection output JSON file and
    optionally limits the number of samples via ratio or absolute cap.

    Args:
        split_file: Path to sample selection output JSON (SplitFileDataset format)
        transform: Transform to apply to images
        return_labels: Whether to return class labels
        limit_mode: Limiting strategy: None (use all), "max_ratio", or "max_samples"
        max_ratio: Max generated images as ratio of real training samples
        max_samples: Max absolute number of generated images
        real_train_size: Number of real training samples (used with max_ratio)
        seed: Random seed for reproducible subsampling
        keep_class: When set (TSTR "replace_minority" mode), only synthetic
            samples whose label equals this class are kept; samples of other
            classes are dropped before any limiting is applied, so the synthetic
            data substitutes for exactly one class. None (default) keeps all
            classes.

    Returns:
        Full dataset or a Subset if limiting (or class filtering) is applied
    """
    if not Path(split_file).exists():
        raise FileNotFoundError(
            f"Synthetic augmentation split file not found: {split_file}"
        )

    dataset: Union[SplitFileDataset, Subset] = SplitFileDataset(
        split_file=str(split_file),
        split="train",
        transform=transform,
        return_labels=return_labels,
    )

    if keep_class is not None:
        # Restrict the synthetic data to a single class before limiting, so the
        # generated images substitute for exactly that class and never augment
        # the other (kept) classes. The subsequent limiting logic composes with
        # this nested Subset.
        class_indices = _class_filter_indices(dataset.targets, keep_class, keep=True)
        if not class_indices:
            # No synthetic samples for the class being replaced: the real samples
            # of this class are dropped upstream, so a silent empty result would
            # leave the class with zero training data. Fail loudly, symmetric with
            # the real-side guards in create_augmented_train_loader.
            available = sorted({int(target) for target in dataset.targets})
            raise ValueError(
                f"synthetic_augmentation.replace_class={keep_class} has no synthetic "
                f"samples in split_file '{split_file}'; cannot substitute for the "
                f"removed real class. Available synthetic labels are {available}."
            )
        dataset = Subset(dataset, class_indices)

    if limit_mode is None or len(dataset) == 0:
        return dataset

    if limit_mode == "max_ratio" and max_ratio is not None:
        if real_train_size <= 0:
            raise ValueError(
                "real_train_size must be positive when using max_ratio limit mode"
            )
        max_n = int(real_train_size * max_ratio)
    elif limit_mode == "max_samples" and max_samples is not None:
        max_n = max_samples
    else:
        _logger.warning(
            "limit_mode=%r is set but the corresponding value is None "
            "(max_ratio=%r, max_samples=%r). Returning full dataset.",
            limit_mode,
            max_ratio,
            max_samples,
        )
        return dataset

    if max_n <= 0:
        _logger.warning(
            "Synthetic augmentation limit resolved to 0 samples "
            "(limit_mode=%s, max_ratio=%s, max_samples=%s, real_train_size=%d). "
            "Returning empty dataset.",
            limit_mode,
            max_ratio,
            max_samples,
            real_train_size,
        )
        return Subset(dataset, [])

    if max_n >= len(dataset):
        return dataset

    if limit_mode == "max_samples":
        # Deterministic top-N: the selection JSON is written as a quality
        # ranking (best/most-realistic first), so the first max_n entries are
        # the highest quality. This yields a nested dose ladder where each
        # larger dose is a superset of the smaller ones.
        return Subset(dataset, list(range(max_n)))

    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), max_n)
    return Subset(dataset, indices)


def create_augmented_train_loader(
    train_loader: DataLoader,
    synthetic_augmentation_config: Dict[str, Any],
    transform: transforms.Compose,
    shuffle: bool = True,
    seed: Optional[int] = None,
    replace_class: Optional[int] = None,
) -> DataLoader:
    """Combine an existing training DataLoader with synthetic augmentation data.

    Creates a synthetic dataset from the augmentation config, concatenates it
    with the original training dataset, and returns a new DataLoader with the
    same parameters as the original.

    Args:
        train_loader: Original training DataLoader (parameters are preserved)
        synthetic_augmentation_config: Config dict with keys: split_file, limit
        transform: Transform to apply to synthetic images
        shuffle: Whether to shuffle the combined dataset
        seed: Random seed for reproducibility
        replace_class: When set (TSTR "replace_minority" mode), the real samples
            of this class label are dropped, and the synthetic data is restricted
            to this same class (synthetic samples of other classes are ignored),
            so the synthetic images fully substitute for that class while the
            other real classes are kept untouched. None (default) keeps all real
            data and all synthetic classes ("augment" mode).

    Returns:
        New DataLoader over the combined (real + synthetic) dataset
    """
    limit_config = synthetic_augmentation_config.get("limit", {})

    real_dataset = train_loader.dataset
    if replace_class is not None:
        # Drop the real samples of replace_class so the synthetic data substitutes
        # for it. Balancing is mutually exclusive with synthetic_augmentation (config
        # validation), so train_loader.dataset is the raw SplitFileDataset and exposes
        # .targets aligned with sample order. Guard the invariant explicitly so a
        # bypassing caller (e.g. a pre-filtered Subset) gets a clear error instead of
        # a cryptic AttributeError.
        if not hasattr(real_dataset, "targets"):
            raise TypeError(
                "replace_minority mode requires train_loader.dataset to expose "
                ".targets (a raw SplitFileDataset); got "
                f"{type(real_dataset).__name__}, which does not. Synthetic "
                "augmentation and balancing are mutually exclusive in config."
            )
        real_targets = real_dataset.targets  # type: ignore[attr-defined]
        keep_indices = _class_filter_indices(real_targets, replace_class, keep=False)
        if len(keep_indices) == len(real_targets):
            # replace_class matched no real sample: a no-op removal would silently
            # degrade replace_minority into plain augmentation. Fail loudly instead.
            available = sorted({int(target) for target in real_targets})
            raise ValueError(
                f"synthetic_augmentation.replace_class={replace_class} does not "
                f"match any real training sample; available labels are {available}."
            )
        if not keep_indices:
            # Every real sample belongs to replace_class: there would be no real
            # data left to train on. Surface a clear error rather than a cryptic
            # downstream failure (e.g. real_train_size=0 with max_ratio).
            raise ValueError(
                f"synthetic_augmentation.replace_class={replace_class} would remove "
                "all real training samples; at least one other real class is required."
            )
        real_dataset = Subset(real_dataset, keep_indices)

    gen_dataset = create_synthetic_augmentation_dataset(
        split_file=synthetic_augmentation_config["split_file"],
        transform=transform,
        limit_mode=limit_config.get("mode"),
        max_ratio=limit_config.get("max_ratio"),
        max_samples=limit_config.get("max_samples"),
        # max_ratio is computed against the real data actually used for training
        # (after any replace_class removal).
        real_train_size=len(real_dataset),  # type: ignore[arg-type]
        seed=seed,
        # In replace_minority mode, only the replaced class's synthetic samples
        # substitute for it; synthetic samples of other classes are ignored.
        keep_class=replace_class,
    )
    combined_dataset = ConcatDataset([real_dataset, gen_dataset])

    # Reuse the same seeding logic as create_train_loader
    generator = None
    worker_init_fn = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

        worker_init_fn = _make_worker_init_fn(seed)

    new_loader = DataLoader(
        combined_dataset,
        batch_size=train_loader.batch_size,  # type: ignore[arg-type]
        shuffle=shuffle,
        num_workers=train_loader.num_workers,
        pin_memory=train_loader.pin_memory,
        drop_last=train_loader.drop_last,
        generator=generator,
        worker_init_fn=worker_init_fn,
    )

    real_size = len(combined_dataset) - len(gen_dataset)
    if replace_class is not None:
        # In replace_minority mode the real samples of replace_class were dropped,
        # so real_size counts only the kept (non-replaced) real classes. Log the
        # replacement explicitly, including the cap that max_ratio derived from the
        # post-removal real size, so a surprising synthetic count is diagnosable.
        removed = len(train_loader.dataset) - real_size  # type: ignore[arg-type]
        _logger.info(
            "Synthetic augmentation (replace_minority): replaced real class %d "
            "(%d real samples removed) with %d synthetic samples; %d real samples "
            "of other classes kept (max_ratio is relative to this size)",
            replace_class,
            removed,
            len(gen_dataset),
            real_size,
        )
    else:
        _logger.info(
            "Synthetic augmentation: added %d generated images to %d real images",
            len(gen_dataset),
            real_size,
        )

    return new_loader


def create_val_loader(
    split_file: str,
    batch_size: int,
    transform: transforms.Compose,
    num_workers: int = 4,
    pin_memory: bool = True,
    return_labels: bool = True,
    split: str = "val",
) -> Optional[DataLoader]:
    """Create an evaluation DataLoader from a split JSON file.

    Returns None if the requested split is empty.

    Args:
        split_file: Path to split JSON file
        batch_size: Number of samples per batch
        transform: Transform to apply to images
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        return_labels: Whether to return class labels
        split: Which split to load ("val" by default, "test" for held-out
            evaluation)

    Returns:
        DataLoader for the requested split, or None if the split is empty

    Raises:
        FileNotFoundError: If split file doesn't exist
    """
    if not Path(split_file).exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    try:
        val_dataset = SplitFileDataset(
            split_file=str(split_file),
            split=split,
            transform=transform,
            return_labels=return_labels,
        )
    except ValueError:
        return None

    return DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def get_num_classes(split_file: str) -> int:
    """Get the number of classes from a split JSON file.

    Args:
        split_file: Path to split JSON file

    Returns:
        Number of classes

    Raises:
        FileNotFoundError: If split file doesn't exist
        ValueError: If no class metadata found in split file
    """
    split_path = Path(split_file)
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    classes = data.get("metadata", {}).get("classes", {})
    if not classes:
        raise ValueError(f"No class metadata found in split file: {split_file}")
    return len(classes)


def get_class_names(split_file: str) -> List[str]:
    """Get class names from a split JSON file.

    Args:
        split_file: Path to split JSON file

    Returns:
        List of class names sorted by label index

    Raises:
        FileNotFoundError: If split file doesn't exist
        ValueError: If no class metadata found in split file
    """
    split_path = Path(split_file)
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    classes_dict = data.get("metadata", {}).get("classes", {})
    if not classes_dict:
        raise ValueError(f"No class metadata found in split file: {split_file}")
    sorted_classes = sorted(classes_dict.items(), key=lambda x: x[1])
    return [name for name, _ in sorted_classes]
