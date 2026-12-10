"""Main entry point for the experiments.

This module provides the CLI entry point for running different experiments
(classifier, diffusion, sample selection, data preparation) with a unified interface. It dispatches to the
appropriate experiment implementation based on the configuration.

Usage:
    # Train classifier
    python -m src.main configs/examples/classifier.yaml

    # Train diffusion model
    python -m src.main configs/diffusion.yaml

    # Generate synthetic data (for diffusion experiments)
    python -m src.main configs/diffusion-generate.yaml

    # Override config values with dot-notation
    python -m src.main configs/diffusion.yaml --model.architecture.image_size 60
    python -m src.main configs/diffusion.yaml --training.epochs 50 --data.loading.batch_size 16

Generation Mode (Diffusion):
    When mode='generate' in the config, the diffusion experiment uses
    lightweight sampler functions for inference instead of the full trainer.
    This eliminates unnecessary dependencies like optimizer and dataloader,
    providing faster initialization and lower memory usage for generation-only
    workflows.

    Required config sections for generation mode:
    - model: Defines the architecture
    - generation.checkpoint: Path to trained model checkpoint
    - generation.sampling: Sampling parameters (num_samples, use_ema, etc.)
    - generation.output: Output configuration (save_grid, save_individual, etc.)

Note:
    Parameters are specified in the YAML config file. Individual values
    can be overridden via CLI using dot-notation (e.g., --model.architecture.image_size 60).
"""

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, cast

import numpy as np
import torch
from dotenv import load_dotenv

from src.utils.cli import parse_args
from src.utils.cli import validate_config as validate_cli_config
from src.utils.experiment import (
    create_experiment_logger,
    resolve_best_metric,
    resolve_validate_frequency,
    run_training,
    setup_experiment_common,
)
from src.utils.notification import notify_error, notify_success
from src.utils.training import create_optimizer, create_scheduler

# Module-level logger
logger = logging.getLogger(__name__)


def _validate_split_file_has_split(split_file: str, split: str = "val") -> None:
    """Validate that a split file exists and contains a non-empty given split.

    Args:
        split_file: Path to the JSON split file.
        split: Which split key to require ("val" by default, "test" for
            held-out evaluation).

    Raises:
        FileNotFoundError: If the split file does not exist.
        ValueError: If the file is not valid JSON or has no entries for `split`.
    """
    split_path = Path(split_file)
    if not split_path.exists():
        raise FileNotFoundError(
            f"split_file '{split_file}' not found. "
            "A valid split file is required for evaluate mode."
        )
    try:
        with open(split_path, encoding="utf-8") as f:
            split_data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"split_file '{split_file}' is not valid JSON: {e}") from e
    if split not in split_data or not split_data[split]:
        raise ValueError(
            f"split_file '{split_file}' has no '{split}' entries. "
            f"A non-empty '{split}' split is required for evaluate mode."
        )


def _report_positive_class(
    data_config: Dict[str, Any], num_classes: int
) -> Optional[int]:
    """Decide the ``positive_class`` value to persist in ``evaluation.json``.

    An explicit ``data.positive_class`` always wins. A binary run falls back to
    1 for backward-compat. For an unconfigured multi-class run, returns ``None``
    so the value is *omitted* from the report — the downstream evaluation_report
    / threshold_analysis tools then auto-detect the abnormal class per run
    instead of trusting a guessed ``1`` that is almost certainly wrong.

    Args:
        data_config: The ``data`` config section.
        num_classes: Number of classes for this run.

    Returns:
        The index to stamp, or ``None`` to omit (multi-class, unconfigured).
    """
    if "positive_class" in data_config:
        return data_config["positive_class"]
    if num_classes <= 2:
        return 1
    return None


def _json_safe(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/inf) with None for JSON.

    ``json.dump`` emits bare ``NaN``/``Infinity`` tokens, which are valid for
    Python's tolerant reader but rejected by strict/external JSON parsers. The
    hard-core metrics are the first source of NaN in ``evaluation.json`` (a
    degenerate restricted set yields NaN PR-AUC), so sanitize the payload to
    ``null`` to keep the file spec-compliant.
    """
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _resolve_eval_contrast_class(
    data_config: Dict[str, Any], class_names: List[str]
) -> Optional[int]:
    """Resolve the hard-core contrast (suspicious) class index for a run.

    An explicit ``data.contrast_class`` wins; otherwise the class named
    ``data.contrast_class_name`` (default "suspicious") is looked up in the
    split's class metadata. Returns ``None`` when neither resolves (the
    hard-core metric is then skipped).
    """
    from src.experiments.classifier.hard_core import (
        DEFAULT_CONTRAST_NAME,
        resolve_contrast_class,
    )

    return resolve_contrast_class(
        class_names,
        override=data_config.get("contrast_class"),
        name=data_config.get("contrast_class_name", DEFAULT_CONTRAST_NAME),
    )


def _initialize_from_checkpoint(
    model: torch.nn.Module, checkpoint: str, skip_head: bool, log_dir: Path
) -> None:
    """Initialize a classifier from another run's checkpoint (train mode).

    ``skip_head`` keeps the new classification head (``fc.*``) and loads only
    the backbone; otherwise every key is loaded. Which layers are trained is
    still set by ``freeze_backbone`` / ``trainable_layers``. The checkpoint's
    path and SHA-256 are written to ``<log_dir>/initialization.json``.
    """
    from src.utils.checkpoint import file_sha256, load_model_weights

    path = Path(checkpoint)
    load_model_weights(model, path, skip_prefixes=("fc.",) if skip_head else ())
    sha256 = file_sha256(path)
    logger.info(
        f"Initialized from {path} (skip_head={skip_head}, sha256={sha256[:16]})"
    )
    record = {"checkpoint": str(path), "sha256": sha256, "skip_head": skip_head}
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(log_dir) / "initialization.json", "w") as f:
        json.dump(record, f, indent=2)


def setup_experiment_classifier(config: Dict[str, Any]) -> None:
    """Setup and run classifier experiment.

    Args:
        config: Merged configuration dictionary

    Raises:
        ValueError: If configuration is invalid
        RuntimeError: If experiment execution fails
    """
    from src.experiments.classifier.config import (
        COLOR_JITTER_KEYS,
    )
    from src.experiments.classifier.config import (
        validate_config as validate_classifier_config,
    )
    from src.experiments.classifier.models import (
        InceptionV3Classifier,
        ResNetClassifier,
        SwinClassifier,
    )
    from src.experiments.classifier.trainer import ClassifierTrainer
    from src.utils.config import resolve_output_path
    from src.utils.data.loaders import (
        create_augmented_train_loader,
        create_train_loader,
        create_val_loader,
    )
    from src.utils.data.loaders import (
        get_class_names as _get_class_names,
    )
    from src.utils.data.transforms import (
        get_train_transforms,
        get_val_transforms,
    )

    # Validate classifier config (strict mode - no defaults)
    validate_classifier_config(config)

    # Create checkpoint directory first (needed before common setup)
    checkpoint_dir = resolve_output_path(config, "checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Run shared experiment setup (logging, device, seed, config snapshot)
    device, log_dir = setup_experiment_common(config, "CLASSIFIER EXPERIMENT STARTED")

    logger.info(f"Checkpoint directory: {checkpoint_dir}")

    # Initialize data loaders
    data_config = config["data"]
    split_file = data_config["split_file"]
    batch_size = data_config["loading"]["batch_size"]
    num_workers = data_config["loading"]["num_workers"]
    pin_memory = data_config["loading"].get("pin_memory", True)
    drop_last = data_config["loading"].get("drop_last", False)
    shuffle_train = data_config["loading"].get("shuffle_train", True)
    image_size = data_config["preprocessing"].get("image_size", 256)
    crop_size = data_config["preprocessing"].get("crop_size", 224)
    normalize = data_config["preprocessing"].get("normalize", "imagenet")
    horizontal_flip = data_config["augmentation"].get("horizontal_flip", True)
    rotation_degrees = data_config["augmentation"].get("rotation_degrees", 0)
    vertical_flip = data_config["augmentation"].get("vertical_flip", False)
    rotate90 = data_config["augmentation"].get("rotate90", False)
    color_jitter_config = data_config["augmentation"].get("color_jitter", {})
    color_jitter = (
        color_jitter_config.get("enabled", False)
        if isinstance(color_jitter_config, dict)
        else color_jitter_config
    )
    # Strengths from the config when all four are given (validated); otherwise
    # the historical fixed values (get_train_transforms' default).
    color_jitter_params = None
    if isinstance(color_jitter_config, dict) and all(
        k in color_jitter_config for k in COLOR_JITTER_KEYS
    ):
        color_jitter_params = {k: color_jitter_config[k] for k in COLOR_JITTER_KEYS}

    # Build val transforms (needed for both train and evaluate modes)
    normalize_str = normalize if normalize not in ["none", None] else None
    val_transform = get_val_transforms(
        image_size=image_size,
        crop_size=crop_size,
        normalize=normalize_str,
    )

    # Determine which split to evaluate on. Training always validates on "val";
    # evaluate mode may target a held-out "test" split via evaluation.split.
    mode = config.get("mode", "train")
    eval_split = "val"
    if mode == "evaluate":
        eval_split = config.get("evaluation", {}).get("split", "val")
    # Validate the split has data before reading it (gives a clear error instead
    # of a confusing loader/JSON failure on a malformed or legacy split file).
    _validate_split_file_has_split(split_file, eval_split)

    # Create eval loader (needed for both train and evaluate modes)
    compute_config = config.get("compute", {})
    seed = compute_config.get("seed")
    val_loader = create_val_loader(
        split_file=split_file,
        batch_size=batch_size,
        transform=val_transform,
        num_workers=num_workers,
        pin_memory=pin_memory,
        split=eval_split,
    )

    # Get class names from split file
    class_names = _get_class_names(split_file)

    logger.info(f"Number of classes: {len(class_names)}")
    logger.debug(f"Classes: {class_names}")

    # Initialize model
    model_config = config["model"]
    model_name = model_config["architecture"]["name"].lower()
    num_classes = model_config["architecture"]["num_classes"]
    pretrained = model_config["initialization"].get("pretrained", True)
    freeze_backbone = model_config["initialization"].get("freeze_backbone", False)
    trainable_layers = model_config["initialization"].get("trainable_layers")

    # Loss configuration (optional; defaults to cross_entropy). Class-balanced loss
    # needs per-class training counts; source them from the train split (always
    # present), independent of mode, so train/eval build identical models.
    loss_config = model_config.get("loss")
    class_counts = None
    if loss_config is not None and loss_config.get("type") == "class_balanced":
        from src.utils.data.datasets import SplitFileDataset

        train_targets = SplitFileDataset(split_file=split_file, split="train").targets
        class_counts = [train_targets.count(c) for c in range(num_classes)]
        logger.info("Class counts for class_balanced loss: %s", class_counts)

    if model_name == "inceptionv3":
        dropout = model_config.get("regularization", {}).get("dropout", 0.5)
        model = InceptionV3Classifier(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            trainable_layers=trainable_layers,
            dropout=dropout,
            loss_config=loss_config,
            class_counts=class_counts,
        )
    elif model_name in ["resnet50", "resnet101", "resnet152"]:
        dropout = model_config.get("regularization", {}).get("dropout", 0.0)
        model = ResNetClassifier(
            variant=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            trainable_layers=trainable_layers,
            dropout=dropout,
            loss_config=loss_config,
            class_counts=class_counts,
        )
    elif model_name == "swin_t":
        dropout = model_config.get("regularization", {}).get("dropout", 0.0)
        model = SwinClassifier(
            variant=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            trainable_layers=trainable_layers,
            dropout=dropout,
            loss_config=loss_config,
            class_counts=class_counts,
        )
    else:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Supported models: inceptionv3, resnet50, resnet101, resnet152, swin_t"
        )

    init_checkpoint = model_config["initialization"].get("checkpoint")
    if mode == "train" and init_checkpoint is not None:
        _initialize_from_checkpoint(
            model,
            init_checkpoint,
            skip_head=model_config["initialization"]["skip_head"],
            log_dir=log_dir,
        )

    model = model.to(device)
    logger.info(f"Model: {model_name}")
    logger.info(f"Pretrained: {pretrained}")
    logger.info(f"Freeze backbone: {freeze_backbone}")

    if mode == "evaluate":
        # Evaluate mode: load checkpoint and evaluate with enriched metrics

        evaluation_config = config["evaluation"]
        checkpoint_path = Path(evaluation_config["checkpoint"])

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Initialize metrics logger
        metrics_logger = create_experiment_logger(config, log_dir)

        # Initialize trainer for evaluation only (no train_loader/optimizer needed)
        if val_loader is None:
            raise ValueError("val_loader is required for evaluate mode")
        trainer = ClassifierTrainer.for_evaluation(
            model=model,
            val_loader=val_loader,
            device=device,
            show_progress=True,
            config=config,
        )

        # Load checkpoint using trainer's own method (handles _orig_mod. prefix, etc.)
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        trainer.load_checkpoint(checkpoint_path, load_optimizer=False)

        # Run evaluation
        if eval_split == "val":
            logger.warning(
                "Evaluating on the validation split. For unbiased comparison, "
                "consider using a held-out test set (evaluation.split: test)."
            )
        else:
            logger.info(f"Evaluating on the '{eval_split}' split.")
        eval_metrics, inference = trainer.evaluate_with_predictions(val_loader)

        # Save predictions and compute bootstrap CIs
        reports_dir = resolve_output_path(config, "reports")
        reports_dir.mkdir(parents=True, exist_ok=True)

        bootstrap_config = evaluation_config["bootstrap"]
        bootstrap_enabled = bootstrap_config["enabled"]
        save_predictions = bootstrap_config["save_predictions"]

        if save_predictions and inference["total"] > 0:
            # Split-suffix the filename so a val pass and a test pass can coexist in
            # the same reports/ dir (post-hoc threshold analysis selects on val and
            # reports on test). threshold_analysis.py falls back to the unsuffixed
            # name for legacy single-split runs.
            predictions_path = reports_dir / f"predictions_{eval_split}.npz"
            np.savez_compressed(
                predictions_path,
                targets=np.array(inference["all_targets"]),
                predictions=np.array(inference["all_predictions"]),
                probs=inference["all_probs"],
            )
            logger.info(f"Predictions saved to: {predictions_path}")

        if bootstrap_enabled and inference["total"] > 0:
            from src.utils.bootstrap import bootstrap_classification_metrics

            n_bootstrap = bootstrap_config["n_bootstrap"]
            confidence_level = bootstrap_config["confidence_level"]
            bootstrap_seed = compute_config.get("seed")

            targets_arr = np.array(inference["all_targets"])
            predictions_arr = np.array(inference["all_predictions"])
            probs_arr = inference["all_probs"]
            num_classes_eval = probs_arr.shape[1]

            # Determine which metrics to bootstrap (exclude cm_* entries)
            metric_names = [
                k
                for k in eval_metrics
                if not k.startswith("cm_") and k not in ("loss", "accuracy")
            ]
            metric_names.extend(["loss", "accuracy"])

            logger.info(
                f"Computing bootstrap CIs (n={n_bootstrap}, "
                f"confidence={confidence_level})..."
            )
            ci_results = bootstrap_classification_metrics(
                targets=targets_arr,
                predictions=predictions_arr,
                probs=probs_arr,
                num_classes=num_classes_eval,
                metric_names=metric_names,
                n_bootstrap=n_bootstrap,
                confidence_level=confidence_level,
                seed=bootstrap_seed,
            )

            for metric, (lo, hi) in ci_results.items():
                if np.isfinite(lo) and np.isfinite(hi):
                    eval_metrics[f"{metric}_ci_lower"] = lo
                    eval_metrics[f"{metric}_ci_upper"] = hi
            eval_metrics["bootstrap_n"] = n_bootstrap
            eval_metrics["bootstrap_confidence_level"] = confidence_level

        # Hard-core direct evaluation (abnormal-vs-suspicious restricted PR-AUC).
        # Resolve the positive (abnormal) and contrast (suspicious) classes once;
        # the same indices drive both the metric here and the contrast_class
        # stamped into the report below, so the report can never advertise a
        # contrast the metric was not computed against. A run is hard-core capable
        # only when both resolve and differ -- equal indices make the restricted
        # ranking degenerate (NaN), so it is skipped rather than emitting NaNs.
        hc_positive = _report_positive_class(data_config, num_classes)
        hc_contrast = (
            _resolve_eval_contrast_class(data_config, class_names)
            if hc_positive is not None
            else None
        )
        hardcore_enabled = (
            hc_positive is not None
            and hc_contrast is not None
            and hc_contrast != hc_positive
        )

        # Computed after the bootstrap block so these keys never enter the
        # bootstrap metric_names (bootstrap_classification_metrics does not know
        # them); skipped (logged) for binary/unconfigured runs.
        if inference["total"] > 0 and hardcore_enabled:
            from src.experiments.classifier.hard_core import compute_hard_core_metrics

            # Guaranteed by hardcore_enabled; narrows int | None -> int.
            # cast (not assert) so the narrowing survives `python -O`.
            hc_positive = cast(int, hc_positive)
            hc_contrast = cast(int, hc_contrast)
            hardcore = compute_hard_core_metrics(
                np.array(inference["all_targets"]),
                inference["all_probs"],
                hc_positive,
                hc_contrast,
            )
            eval_metrics.update(hardcore)

            # AUC metrics are legitimately NaN on a degenerate restricted set;
            # %.4f would silently print "nan", indistinguishable from a real
            # failure. Render finite values normally and NaN as an explicit
            # "N/A" so the log is unambiguous.
            def _fmt_finite(value: float) -> str:
                return f"{value:.4f}" if math.isfinite(value) else "N/A"

            logger.info(
                "Hard-core (class %d vs %d): pr_auc_renorm=%s, "
                "pr_auc_raw=%s, leak_rate=%s, n=%d",
                hc_positive,
                hc_contrast,
                _fmt_finite(hardcore["hardcore_pr_auc_renorm"]),
                _fmt_finite(hardcore["hardcore_pr_auc_raw"]),
                _fmt_finite(hardcore["hardcore_leak_rate"]),
                int(hardcore["hardcore_n"]),
            )
        elif inference["total"] > 0:
            logger.info(
                "Skipping hard-core evaluation (positive_class=%s, "
                "contrast_class=%s could not be resolved or are equal).",
                hc_positive,
                hc_contrast,
            )

        # Separate scalar metrics for logging from full payload for JSON
        scalar_eval_metrics = {}
        for key, value in eval_metrics.items():
            try:
                scalar_eval_metrics[key] = float(value)
            except (TypeError, ValueError):
                continue

        logger.info("Evaluation results:")
        for key, value in sorted(scalar_eval_metrics.items()):
            try:
                if isinstance(eval_metrics.get(key), int):
                    logger.info(f"  {key}: {int(value)}")
                else:
                    logger.info(f"  {key}: {value:.4f}")
            except (ValueError, OverflowError):
                logger.info(f"  {key}: {value}")

        # Save full results (including non-scalars) to reports directory.
        # Record which split was evaluated ("val" vs held-out "test") so the
        # downstream evaluation report can distinguish them instead of mixing
        # val-based and test-based metrics in the same columns.
        #
        # The canonical "evaluation.json" name is reserved for the held-out TEST
        # report (what classifier evaluation_report aggregates). Non-test splits
        # are written split-tagged (e.g. "evaluation_val.json") so a val pass in a
        # two-pass val->test pipeline does not clobber the test report.
        # Record class metadata so the standalone evaluation_report /
        # threshold_analysis tools can resolve which class is the positive
        # (abnormal/minority) one without reading per-experiment configs.
        report_payload = {
            **eval_metrics,
            "split": eval_split,
            "num_classes": num_classes,
            "class_names": class_names,
        }
        # Stamp positive_class only when it is safe to be authoritative (see
        # _report_positive_class). For an unconfigured multi-class run it is
        # omitted so the downstream report / threshold tools auto-detect rather
        # than trust a guessed 1; warn loudly in that case. Reuse hc_positive /
        # hc_contrast resolved above so the stamped indices are exactly the ones
        # the hard-core metric used (or none, when hard-core was not enabled).
        if hc_positive is not None:
            report_payload["positive_class"] = hc_positive
            # Stamp the resolved hard-core contrast class so the standalone
            # hard_core_analysis tool uses the exact same index this run did.
            if hardcore_enabled:
                report_payload["contrast_class"] = hc_contrast
        else:
            logger.warning(
                "data.positive_class is not set for a %d-class run. Set "
                "data.positive_class to the abnormal class index so the evaluation "
                "report and threshold analysis focus on the right class.",
                num_classes,
            )
        report_name = (
            "evaluation.json"
            if eval_split == "test"
            else f"evaluation_{eval_split}.json"
        )
        report_path = reports_dir / report_name
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(_json_safe(report_payload), f, indent=2)
        logger.info(f"Evaluation report saved to: {report_path}")

        # Log scalar metrics to CSV
        metrics_logger.log_metrics(scalar_eval_metrics, step=0, epoch=0)
        metrics_logger.close()

        logger.info("Evaluation completed successfully!")
        return

    # Training mode
    # Create train loader and transforms (only needed for training)
    train_transform = get_train_transforms(
        image_size=image_size,
        crop_size=crop_size,
        horizontal_flip=horizontal_flip,
        color_jitter=color_jitter,
        rotation_degrees=rotation_degrees,
        normalize=normalize_str,
        vertical_flip=vertical_flip,
        rotate90=rotate90,
        color_jitter_params=color_jitter_params,
    )
    # The transforms as applied (color jitter strengths included): the strengths
    # in the config were ignored before (fixed 0.2/0.2/0.2/0.1), so the log shows
    # which values a run actually used.
    logger.info(
        "Train transforms: %s",
        ", ".join(repr(t) for t in train_transform.transforms),
    )
    balancing_config = data_config.get("balancing")
    train_loader = create_train_loader(
        split_file=split_file,
        batch_size=batch_size,
        transform=train_transform,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        shuffle=shuffle_train,
        balancing_config=balancing_config,
        seed=seed,
    )

    # Apply synthetic augmentation if configured
    syn_aug_config = data_config.get("synthetic_augmentation", {})
    if syn_aug_config.get("enabled"):
        # "replace_minority" mode (TSTR) drops the real samples of replace_class
        # so the synthetic data substitutes for that class; "augment" (default)
        # keeps all real data.
        aug_mode = syn_aug_config.get("mode", "augment")
        replace_class = (
            syn_aug_config.get("replace_class")
            if aug_mode == "replace_minority"
            else None
        )
        train_loader = create_augmented_train_loader(
            train_loader=train_loader,
            synthetic_augmentation_config=syn_aug_config,
            transform=train_transform,
            shuffle=shuffle_train,
            seed=seed,
            replace_class=replace_class,
        )

    # Initialize optimizer
    training_config = config["training"]
    optimizer_config = training_config["optimizer"]
    optimizer = create_optimizer(
        model.parameters(),
        optimizer_config,
        valid_types=["adam", "adamw", "sgd"],
    )

    logger.info(f"Optimizer: {optimizer_config['type'].lower()}")
    logger.info(f"Learning rate: {optimizer_config['learning_rate']}")

    # Initialize scheduler if specified
    scheduler_config = training_config.get("scheduler", {})
    scheduler = create_scheduler(
        optimizer,
        scheduler_config,
        num_epochs=training_config["epochs"],
    )
    if scheduler is not None:
        logger.info(f"Scheduler: {scheduler_config.get('type')}")

    # Initialize metrics logger (for training metrics)
    metrics_logger = create_experiment_logger(
        config,
        log_dir,
        subdirs={
            "images": "predictions",
            "confusion_matrices": "confusion_matrices",
        },
    )

    # Initialize trainer
    trainer = ClassifierTrainer(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        logger=metrics_logger,
        val_loader=val_loader,
        device=device,
        show_progress=True,
        config=config,
    )

    # Set scheduler if available
    if scheduler is not None:
        trainer.scheduler = scheduler

    # Resolve the config metric name to its prefixed validation key and
    # optimization direction (fixes best-checkpoint selection + mode wiring).
    best_metric_key, best_metric_mode = resolve_best_metric(
        training_config["validation"]["metric"]
    )

    # Run training with standard error handling
    run_training(
        trainer,
        metrics_logger,
        num_epochs=training_config["epochs"],
        checkpoint_dir=str(checkpoint_dir),
        save_best=training_config["checkpointing"].get("save_best_only", True),
        checkpoint_frequency=training_config["checkpointing"].get("save_frequency", 10),
        save_latest_checkpoint=training_config["checkpointing"].get(
            "save_latest", True
        ),
        save_optimizer=training_config["checkpointing"].get("save_optimizer", True),
        validate_frequency=resolve_validate_frequency(training_config["validation"]),
        best_metric=best_metric_key,
        best_metric_mode=best_metric_mode,
        early_stopping_patience=training_config["validation"].get(
            "early_stopping_patience"
        ),
    )


def setup_experiment_diffusion(config: Dict[str, Any]) -> None:
    """Setup and run diffusion experiment.

    This function handles both training and generation modes:

    Training Mode (mode='train'):
        - Initializes full training infrastructure with trainer, dataloader, optimizer
        - Trains the diffusion model and saves checkpoints

    Generation Mode (mode='generate'):
        - Uses lightweight sampler functions for inference
        - Loads checkpoint and generates samples without training dependencies
        - No optimizer or dataloader needed (class info from config)
        - Handles EMA weights if available in checkpoint

    Args:
        config: Merged configuration dictionary

    Raises:
        ValueError: If configuration is invalid or checkpoint missing
        FileNotFoundError: If checkpoint file not found in generation mode
        RuntimeError: If experiment execution fails
    """
    from src.experiments.diffusion.model import create_ddpm
    from src.experiments.diffusion.trainer import DiffusionTrainer
    from src.utils.config import (
        derive_image_size_from_model,
        derive_return_labels_from_model,
        resolve_output_path,
    )
    from src.utils.data.datasets import SplitFileDataset
    from src.utils.data.loaders import create_train_loader, create_val_loader
    from src.utils.data.transforms import (
        get_diffusion_transforms,
        get_diffusion_val_transforms,
    )

    # This engine serves both the from-scratch diffusion slice and the
    # pretrained-transfer (ADM) slice; validation and model construction
    # dispatch on the experiment type, the rest of the pipeline is shared.
    experiment_type = config["experiment"]
    is_pretrained_transfer = experiment_type == "diffusion_pretrained"

    # Validate config (strict mode - no defaults)
    if is_pretrained_transfer:
        from src.experiments.diffusion_pretrained.config import (
            validate_config as validate_diffusion_config,
        )
    else:
        from src.experiments.diffusion.config import (
            validate_config as validate_diffusion_config,
        )
    validate_diffusion_config(config)

    # Get mode (train or generate)
    mode = config["mode"]

    # Run shared experiment setup (logging, device, seed, config snapshot)
    device, log_dir = setup_experiment_common(
        config, f"DIFFUSION EXPERIMENT STARTED - Mode: {mode.upper()}"
    )

    compute_config = config.get("compute", {})

    # Initialize model
    model_config = config["model"]
    arch_config = model_config["architecture"]
    diff_config = model_config["diffusion"]
    cond_config = model_config["conditioning"]

    if is_pretrained_transfer:
        from src.experiments.diffusion_pretrained.model import build_adm_model

        # In generate mode the architecture is built without downloading the ADM
        # checkpoint; weights are restored from the fine-tuned checkpoint below.
        model = build_adm_model(config, device, load_pretrained=(mode == "train"))
        logger.info("Model: ADM (pretrained transfer)")
    else:
        model = create_ddpm(
            image_size=arch_config["image_size"],
            in_channels=arch_config["in_channels"],
            model_channels=arch_config["model_channels"],
            channel_multipliers=tuple(arch_config["channel_multipliers"]),
            num_classes=cond_config["num_classes"],
            num_timesteps=diff_config["num_timesteps"],
            beta_schedule=diff_config["beta_schedule"],
            beta_start=diff_config["beta_start"],
            beta_end=diff_config["beta_end"],
            class_dropout_prob=cond_config["class_dropout_prob"],
            use_attention=tuple(arch_config["use_attention"]),
            device=device,
        )
        logger.info("Model: DDPM")
    logger.info(f"Image size: {arch_config['image_size']}")
    logger.info(f"Num classes: {cond_config['num_classes']}")
    logger.info(f"Num timesteps: {diff_config['num_timesteps']}")

    # Check if in generation mode
    if mode == "generate":
        # Generation mode: load checkpoint and generate samples
        # Import sampler for inference-only workflow
        from tqdm.contrib.logging import logging_redirect_tqdm

        from src.experiments.diffusion.sampler import sample

        generation_config = config["generation"]
        checkpoint_path = generation_config.get("checkpoint")
        if not checkpoint_path:
            raise ValueError("generation.checkpoint is required for generation mode")

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        logger.info("")
        logger.info(f"Loading checkpoint: {checkpoint_path}")

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Validate checkpoint contains model weights
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            # Strip torch.compile prefix if present
            if any(k.startswith("_orig_mod.") for k in state_dict.keys()):
                state_dict = {
                    k.removeprefix("_orig_mod."): v for k, v in state_dict.items()
                }
            model.load_state_dict(state_dict)
        elif isinstance(checkpoint, dict) and any(
            k.startswith("module.") for k in checkpoint.keys()
        ):
            # Direct state dict (possibly from DataParallel)
            model.load_state_dict(checkpoint)
        else:
            raise ValueError(
                f"Checkpoint does not contain 'model_state_dict'. "
                f"Available keys: {list(checkpoint.keys()) if isinstance(checkpoint, dict) else 'not a dict'}"
            )

        # Get generation configuration
        sampling_config = generation_config["sampling"]
        output_config = generation_config["output"]
        num_samples = sampling_config["num_samples"]
        num_classes = cond_config["num_classes"]

        # Validate num_samples
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")

        # Validate compatibility with conditional generation
        if num_classes is not None and num_samples < num_classes:
            logger.warning(
                f"num_samples ({num_samples}) < num_classes ({num_classes}). "
                f"Some classes will have no samples."
            )

        # Load EMA if requested and available
        ema = None
        use_ema = sampling_config["use_ema"]
        if use_ema:
            if "ema_state_dict" in checkpoint:
                from src.experiments.diffusion.model import EMA

                ema_decay = sampling_config.get("ema_decay", 0.9999)
                ema = EMA(model, decay=ema_decay, device=device)
                ema.load_state_dict(checkpoint["ema_state_dict"])
                logger.info("Loaded EMA weights from checkpoint")
            else:
                logger.warning("use_ema=True but checkpoint has no EMA weights")
                logger.warning("Falling back to standard model weights")
                use_ema = False

        # Initialize metrics logger for metadata
        metrics_logger = create_experiment_logger(config, log_dir)

        logger.info("")
        logger.info(f"Generating {num_samples} samples...")

        # Prepare class labels if conditional generation
        class_labels = None
        if num_classes is not None:
            class_selection = sampling_config.get("class_selection")
            target_classes = (
                class_selection
                if class_selection is not None
                else list(range(num_classes))
            )
            n = len(target_classes)
            samples_per_class = num_samples // n
            remainder = num_samples % n
            class_labels = []
            for idx, cls in enumerate(target_classes):
                count = samples_per_class + (1 if idx < remainder else 0)
                class_labels.extend([cls] * count)
            class_labels = torch.tensor(class_labels, device=device)
            if class_selection is not None:
                logger.info(f"Class selection: {class_selection}")

        # Generate samples using sampler
        batch_size = sampling_config.get("batch_size", num_samples)
        num_batches = (num_samples + batch_size - 1) // batch_size
        all_samples = []
        # Capture actual console handler levels before logging_redirect_tqdm
        # replaces them. tqdm's replacement handlers default to NOTSET, which
        # leaks DEBUG messages. We restore the original levels inside the
        # context manager.
        # Note: console_level in config is guaranteed to exist (strict config
        # validation), so it always matches what setup_logging() applied.
        original_handler_levels = [
            h.level
            for h in logging.root.handlers
            if isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
        ]
        default_console_level = (
            original_handler_levels[0] if original_handler_levels else logging.INFO
        )

        with logging_redirect_tqdm():
            # Restore the original console handler level on the tqdm
            # _TqdmLoggingHandler replacement(s) that default to NOTSET.
            for h in logging.root.handlers:
                if (
                    type(h).__name__ == "_TqdmLoggingHandler"
                    and h.level == logging.NOTSET
                ):
                    h.setLevel(default_console_level)

            for batch_idx, start_idx in enumerate(range(0, num_samples, batch_size), 1):
                end_idx = min(start_idx + batch_size, num_samples)
                batch_labels = (
                    class_labels[start_idx:end_idx]
                    if class_labels is not None
                    else None
                )

                batch_samples = sample(
                    model,
                    device,
                    num_samples=end_idx - start_idx,
                    class_labels=batch_labels,
                    guidance_scale=sampling_config["guidance_scale"],
                    use_ema=use_ema,
                    ema=ema,
                    show_progress=True,
                    progress_desc=f"Denoising batch {batch_idx}/{num_batches}",
                )
                all_samples.append(batch_samples)

        samples = torch.cat(all_samples, dim=0)

        # Save generated samples to configured generated directory
        output_dir = resolve_output_path(config, "generated")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save outputs
        from torchvision.utils import save_image

        if output_config["save_grid"]:
            grid_nrow = output_config["grid_nrow"]
            save_image(
                samples,
                output_dir / "generated_samples.png",
                nrow=grid_nrow,
                normalize=True,
            )
            logger.info(
                f"Saved generated grid to: {output_dir / 'generated_samples.png'}"
            )

        # Save individual samples if configured
        if output_config["save_individual"]:
            for i, img in enumerate(samples):
                save_image(img, output_dir / f"sample_{i:04d}.png", normalize=True)
            logger.info(f"Saved {len(samples)} individual samples to: {output_dir}")

        metrics_logger.close()
        logger.info("")
        logger.info("Generation completed successfully!")

    else:
        # Training mode
        training_config = config["training"]

        # Create checkpoint directory from output.subdirs
        checkpoint_dir = resolve_output_path(config, "checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Checkpoint directory: {checkpoint_dir}")

        # Initialize data loaders
        data_config = config["data"]
        balancing_config = data_config.get("balancing")
        seed = compute_config.get("seed")
        image_size = derive_image_size_from_model(config)
        return_labels = derive_return_labels_from_model(config)

        # Build diffusion transforms
        augmentation_config = data_config["augmentation"]
        color_jitter_config = augmentation_config["color_jitter"]
        train_transform = get_diffusion_transforms(
            image_size=image_size,
            horizontal_flip=augmentation_config["horizontal_flip"],
            rotation_degrees=augmentation_config["rotation_degrees"],
            color_jitter=color_jitter_config["enabled"],
            color_jitter_strength=color_jitter_config.get("strength", 0.1),
            # Exception to the no-defaults rule (as the classifier): false when absent,
            # so older configs give the same transforms.
            vertical_flip=augmentation_config.get("vertical_flip", False),
            rotate90=augmentation_config.get("rotate90", False),
        )
        val_transform = get_diffusion_val_transforms(image_size=image_size)

        train_loader = create_train_loader(
            split_file=data_config["split_file"],
            batch_size=data_config["loading"]["batch_size"],
            transform=train_transform,
            num_workers=data_config["loading"]["num_workers"],
            pin_memory=data_config["loading"]["pin_memory"],
            drop_last=data_config["loading"]["drop_last"],
            shuffle=data_config["loading"]["shuffle_train"],
            return_labels=return_labels,
            balancing_config=balancing_config,
            seed=seed,
        )
        val_loader = create_val_loader(
            split_file=data_config["split_file"],
            batch_size=data_config["loading"]["batch_size"],
            transform=val_transform,
            num_workers=data_config["loading"]["num_workers"],
            pin_memory=data_config["loading"]["pin_memory"],
            return_labels=return_labels,
        )

        # Log balancing configuration summary
        if balancing_config:
            active = []
            if balancing_config.get("weighted_sampler", {}).get("enabled"):
                active.append("weighted_sampler")
            if balancing_config.get("downsampling", {}).get("enabled"):
                active.append("downsampling")
            if balancing_config.get("upsampling", {}).get("enabled"):
                active.append("upsampling")
            if balancing_config.get("class_weights", {}).get("enabled"):
                active.append("class_weights")
            logger.info(f"Active balancing strategies: {active if active else 'none'}")

        # Compute class weight tensor for weighted loss if enabled
        class_weight_tensor = None
        if balancing_config and balancing_config.get("class_weights", {}).get(
            "enabled"
        ):
            from src.utils.data.samplers import compute_weights_from_config

            cw_config = balancing_config["class_weights"]
            # Need to get targets from dataset to compute weights
            temp_dataset = SplitFileDataset(
                split_file=data_config["split_file"], split="train"
            )
            weights_dict = compute_weights_from_config(
                targets=temp_dataset.targets,
                method=cw_config["method"],
                beta=cw_config.get("beta", 0.999),
                manual_weights=cw_config.get("manual_weights"),
                normalize=cw_config.get("normalize", True),
                num_classes=config["model"]["conditioning"].get("num_classes"),
            )
            num_classes = config["model"]["conditioning"].get("num_classes", 2)
            class_weight_tensor = torch.zeros(num_classes)
            for cls_idx, weight in weights_dict.items():
                class_weight_tensor[cls_idx] = weight
            logger.info(f"Class weight tensor for loss: {class_weight_tensor.tolist()}")

        # Apply performance optimizations
        performance_config = training_config["performance"]

        # Enable TF32 on Ampere+ GPUs (PyTorch 1.7+)
        if performance_config.get("use_tf32", True) and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            logger.info("Enabled TF32 for faster training on Ampere+ GPUs")

        # Enable cuDNN benchmark mode
        if (
            performance_config.get("cudnn_benchmark", True)
            and torch.cuda.is_available()
        ):
            torch.backends.cudnn.benchmark = True
            logger.info("Enabled cuDNN benchmark mode")

        # Compile model (PyTorch 2.0+)
        if performance_config.get("compile_model", False):
            try:
                model = torch.compile(model)
                logger.info("Compiled model with torch.compile()")
            except Exception as e:
                logger.warning(f"Failed to compile model: {e}")

        # Initialize metrics logger
        metrics_logger = create_experiment_logger(
            config,
            log_dir,
            subdirs={
                "images": "samples",
                "denoising": "denoising",
            },
        )

        # Initialize optimizer. Transfer models expose get_trainable_parameters()
        # so that frozen backbone weights are excluded from optimization; the
        # from-scratch DDPM has no such method and optimizes all parameters.
        optimizer_config = training_config["optimizer"]
        get_trainable = getattr(model, "get_trainable_parameters", None)
        optimizer_params = (
            get_trainable() if callable(get_trainable) else model.parameters()
        )
        optimizer = create_optimizer(
            optimizer_params,
            optimizer_config,
            valid_types=["adam", "adamw"],
        )

        logger.info(f"Optimizer: {optimizer_config['type'].lower()}")
        logger.info(f"Learning rate: {optimizer_config['learning_rate']}")

        # Initialize scheduler if specified
        scheduler_config = training_config["scheduler"]
        scheduler = create_scheduler(
            optimizer,
            scheduler_config,
            num_epochs=training_config["epochs"],
        )
        if scheduler is not None:
            logger.info(f"Scheduler: {scheduler_config.get('type')}")

        # Get configuration sections
        ema_config = training_config["ema"]
        performance_config = training_config["performance"]
        visualization_config = training_config["visualization"]
        optimizer_config = training_config["optimizer"]
        validation_config = training_config["validation"]
        checkpointing_config = training_config["checkpointing"]

        # Initialize trainer (use training.visualization for sampling)
        trainer = DiffusionTrainer(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            logger=metrics_logger,
            val_loader=val_loader,
            device=device,
            show_progress=True,
            use_ema=ema_config["enabled"],
            ema_decay=ema_config["decay"],
            use_amp=performance_config["use_amp"],
            gradient_clip_norm=optimizer_config.get("gradient_clip_norm"),
            scheduler=scheduler,
            log_images_interval=(
                visualization_config.get("log_images_interval")
                if visualization_config["enabled"]
                else None
            ),
            log_denoising_interval=(
                visualization_config.get("log_denoising_interval")
                if visualization_config["enabled"]
                else None
            ),
            num_samples=visualization_config["num_samples"],
            guidance_scale=visualization_config["guidance_scale"],
            config=config,
            class_weights=class_weight_tensor,
        )

        # Resolve the config metric name to its prefixed validation key and
        # optimization direction so best-checkpoint selection uses the validation
        # metric (e.g. "loss" -> "val_loss"/"min") instead of falling back to
        # the like-named training metric.
        best_metric_key, best_metric_mode = resolve_best_metric(
            validation_config["metric"]
        )

        # Run training with standard error handling
        run_training(
            trainer,
            metrics_logger,
            num_epochs=training_config["epochs"],
            checkpoint_dir=str(checkpoint_dir),
            save_best=checkpointing_config.get("save_best_only", True),
            checkpoint_frequency=checkpointing_config["save_frequency"],
            save_latest_checkpoint=checkpointing_config.get("save_latest", True),
            save_optimizer=checkpointing_config.get("save_optimizer", True),
            validate_frequency=resolve_validate_frequency(validation_config),
            best_metric=best_metric_key,
            best_metric_mode=best_metric_mode,
        )


def setup_experiment_diffusion_pretrained(config: Dict[str, Any]) -> None:
    """Setup and run the pretrained-transfer (ADM) diffusion experiment.

    Thin wrapper around :func:`setup_experiment_diffusion`, which is a shared
    engine that dispatches model construction and validation on the experiment
    type (``diffusion`` vs ``diffusion_pretrained``). Both train and generate
    modes are handled there.

    Args:
        config: Merged configuration dictionary.
    """
    setup_experiment_diffusion(config)


def setup_experiment_sample_selection(config: Dict[str, Any]) -> None:
    """Setup and run sample selection experiment.

    This experiment compares generated images against real training images in
    feature space, scores each generated sample by its distance to the real
    data manifold, and selects the highest-quality samples.

    Args:
        config: Configuration dictionary with feature_extraction, data, scoring,
                selection, and output sections.

    Raises:
        ValueError: If configuration is invalid
        FileNotFoundError: If data directories or files don't exist
    """
    from src.experiments.sample_selection.config import (
        validate_config as validate_sample_selection_config,
    )

    validate_sample_selection_config(config)

    device, log_dir = setup_experiment_common(
        config, "SAMPLE SELECTION EXPERIMENT STARTED"
    )

    mode = config["mode"]
    if mode == "select":
        from src.experiments.sample_selection.selector import run_sample_selection

        run_sample_selection(config, device, log_dir)
    elif mode == "evaluate":
        from src.experiments.sample_selection.evaluator import (
            run_sample_selection_evaluate,
        )

        run_sample_selection_evaluate(config, device, log_dir)
    else:
        raise ValueError(
            f"Unknown sample_selection mode: {mode!r}. Expected 'select' or 'evaluate'."
        )

    logger.info("")
    logger.info("Sample selection completed successfully!")


def setup_experiment_data_preparation(config: Dict[str, Any]) -> None:
    """Setup and run data preparation experiment.

    This experiment scans class directories, performs a stratified train/val split,
    and saves the result as a JSON file for use by training experiments.

    Args:
        config: Configuration dictionary with 'classes' and 'split' sections

    Raises:
        ValueError: If configuration is invalid
        FileNotFoundError: If class directories don't exist
    """
    from src.experiments.data_preparation.config import (
        validate_config as validate_data_preparation_config,
    )
    from src.experiments.data_preparation.prepare import (
        prepare_kfold_splits,
        prepare_split,
    )

    validate_data_preparation_config(config)
    # Repeated stratified k-fold emits N split JSONs; the ratio mode emits one.
    if config["split"].get("mode", "ratio") == "kfold":
        prepare_kfold_splits(config)
    else:
        prepare_split(config)


def main(args: Optional[list] = None) -> None:
    """Main entry point for the application.

    Parses command-line arguments, validates configuration, and dispatches
    to the appropriate experiment implementation.

    Args:
        args: Optional list of argument strings (default: sys.argv)

    Raises:
        ValueError: If configuration is invalid
        NotImplementedError: If experiment type is not implemented
    """
    # Load environment variables from .env file
    load_dotenv()

    # Parse arguments and load configuration
    try:
        config = parse_args(args)
        # Validate basic config structure
        validate_cli_config(config)
    except (ValueError, FileNotFoundError) as e:
        logger.error(str(e))
        sys.exit(1)

    # Get experiment type
    experiment = config["experiment"]

    # Record start time for duration tracking
    start_time = time.time()

    # Dispatch to experiment
    try:
        if experiment == "classifier":
            setup_experiment_classifier(config)
        elif experiment == "diffusion":
            setup_experiment_diffusion(config)
        elif experiment == "diffusion_pretrained":
            setup_experiment_diffusion_pretrained(config)
        elif experiment == "sample_selection":
            setup_experiment_sample_selection(config)
        elif experiment == "data_preparation":
            setup_experiment_data_preparation(config)
        else:
            raise ValueError(
                f"Unknown experiment type: {experiment}. "
                f"Supported experiments: classifier, diffusion, "
                f"diffusion_pretrained, sample_selection, data_preparation"
            )

        # Notify on success
        duration = time.time() - start_time
        hours, remainder = divmod(duration, 3600)
        minutes, seconds = divmod(remainder, 60)
        logger.info(f"Total duration: {int(hours)}h {int(minutes)}m {seconds:.1f}s")
        notify_success(config, duration)

    except NotImplementedError as e:
        logger.error(f"Experiment '{experiment}' is not yet implemented: {e}")
        notify_error(config, e)
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Experiment '{experiment}' failed with error: {e}")
        notify_error(config, e)
        sys.exit(1)


if __name__ == "__main__":
    main()
