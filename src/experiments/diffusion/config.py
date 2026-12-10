"""Diffusion Configuration

This module provides configuration validation for diffusion model experiments.

Key features:
- Logical grouping of related parameters
- Single source of truth (no duplicate parameters)
- Mode-specific sections properly scoped
- Derived parameters (image_size, return_labels)
- Strict validation: all parameters must be explicitly specified in the config file
"""

import logging
from typing import Any, Dict

from src.utils.config import (
    validate_checkpointing_section,
    validate_compute_section,
    validate_data_loading_section,
    validate_experiment_section,
    validate_optimizer_section,
    validate_output_section,
    validate_scheduler_section,
    validate_split_file,
    validate_training_epochs,
    validate_validation_section,
)

_logger = logging.getLogger(__name__)


def validate_config(config: Dict[str, Any]) -> None:
    """Validate diffusion model configuration.

    Performs mode-aware validation with clear error messages.
    Validates configuration structure with nested sections.

    Args:
        config: Configuration dictionary to validate

    Raises:
        ValueError: If configuration is invalid
        KeyError: If required fields are missing

    Example:
        >>> config = load_config("configs/examples/diffusion.yaml")
        >>> validate_config(config)  # Should not raise
        >>> config["model"]["architecture"]["image_size"] = -1
        >>> validate_config(config)  # Raises ValueError
    """
    # Validate experiment type and mode
    validate_experiment_section(config, "diffusion", ["train", "generate"])
    mode = config.get("mode", "train")

    # Validate compute section
    _validate_compute_config(config)

    # Validate model configuration
    _validate_model_config(config)

    # Validate data configuration
    _validate_data_config(config)

    # Validate output configuration
    _validate_output_config(config)

    # Mode-specific validation
    if mode == "train":
        _validate_training_config(config)
    elif mode == "generate":
        _validate_generation_config(config)

    # Cross-parameter validation
    _validate_config_consistency(config)


def _validate_compute_config(config: Dict[str, Any]) -> None:
    """Validate compute configuration section."""
    validate_compute_section(config)


def _validate_model_config(config: Dict[str, Any]) -> None:
    """Validate model configuration section."""
    if "model" not in config:
        raise KeyError("Missing required config key: model")

    model = config["model"]

    # Validate architecture subsection
    if "architecture" not in model:
        raise KeyError("Missing required config key: model.architecture")

    arch = model["architecture"]
    required_arch_fields = [
        "image_size",
        "in_channels",
        "model_channels",
        "channel_multipliers",
        "use_attention",
    ]
    for field in required_arch_fields:
        if field not in arch:
            raise KeyError(f"Missing required field: model.architecture.{field}")
        if arch[field] is None:
            raise ValueError(f"model.architecture.{field} cannot be None")

    if not isinstance(arch["image_size"], int) or arch["image_size"] < 1:
        raise ValueError("model.architecture.image_size must be a positive integer")

    if not isinstance(arch["in_channels"], int) or arch["in_channels"] < 1:
        raise ValueError("model.architecture.in_channels must be a positive integer")

    if not isinstance(arch["model_channels"], int) or arch["model_channels"] < 1:
        raise ValueError("model.architecture.model_channels must be a positive integer")

    if not isinstance(arch["channel_multipliers"], list):
        raise ValueError("model.architecture.channel_multipliers must be a list")

    if not all(isinstance(m, int) and m > 0 for m in arch["channel_multipliers"]):
        raise ValueError("All channel_multipliers must be positive integers")

    if arch["channel_multipliers"][0] != 1:
        raise ValueError(
            "model.architecture.channel_multipliers[0] must be 1 "
            "(required by UNet output layer)"
        )

    if not isinstance(arch["use_attention"], list):
        raise ValueError("model.architecture.use_attention must be a list")

    if not all(isinstance(a, bool) for a in arch["use_attention"]):
        raise ValueError("All use_attention values must be booleans")

    if len(arch["use_attention"]) != len(arch["channel_multipliers"]):
        raise ValueError("use_attention length must match channel_multipliers length")

    # Validate diffusion subsection
    if "diffusion" not in model:
        raise KeyError("Missing required config key: model.diffusion")

    diff = model["diffusion"]
    required_diff_fields = [
        "num_timesteps",
        "beta_schedule",
        "beta_start",
        "beta_end",
    ]
    for field in required_diff_fields:
        if field not in diff:
            raise KeyError(f"Missing required field: model.diffusion.{field}")
        if diff[field] is None:
            raise ValueError(f"model.diffusion.{field} cannot be None")

    if not isinstance(diff["num_timesteps"], int) or diff["num_timesteps"] < 1:
        raise ValueError("model.diffusion.num_timesteps must be a positive integer")

    valid_schedules = ["linear", "cosine", "quadratic", "sigmoid"]
    if diff["beta_schedule"] not in valid_schedules:
        raise ValueError(
            f"Invalid beta_schedule: {diff['beta_schedule']}. "
            f"Must be one of {valid_schedules}"
        )

    if (
        not isinstance(diff["beta_start"], (int, float))
        or diff["beta_start"] <= 0
        or diff["beta_start"] >= 1
    ):
        raise ValueError("model.diffusion.beta_start must be a number between 0 and 1")

    if (
        not isinstance(diff["beta_end"], (int, float))
        or diff["beta_end"] <= 0
        or diff["beta_end"] >= 1
    ):
        raise ValueError("model.diffusion.beta_end must be a number between 0 and 1")

    if diff["beta_start"] >= diff["beta_end"]:
        raise ValueError("beta_start must be less than beta_end")

    # Validate conditioning subsection
    if "conditioning" not in model:
        raise KeyError("Missing required config key: model.conditioning")

    cond = model["conditioning"]
    required_cond_fields = ["type", "class_dropout_prob"]
    for field in required_cond_fields:
        if field not in cond:
            raise KeyError(f"Missing required field: model.conditioning.{field}")

    cond_type = cond["type"]
    if cond_type is not None and cond_type not in ["class"]:
        raise ValueError(
            f"Invalid conditioning.type: {cond_type}. Must be None or 'class'"
        )

    if "num_classes" not in cond:
        raise KeyError("Missing required field: model.conditioning.num_classes")

    if cond["num_classes"] is not None:
        if not isinstance(cond["num_classes"], int) or cond["num_classes"] < 1:
            raise ValueError(
                "model.conditioning.num_classes must be a positive integer or None"
            )

    if (
        not isinstance(cond["class_dropout_prob"], (int, float))
        or cond["class_dropout_prob"] < 0
        or cond["class_dropout_prob"] > 1
    ):
        raise ValueError(
            "model.conditioning.class_dropout_prob must be a number between 0 and 1"
        )


def _validate_data_config(config: Dict[str, Any]) -> None:
    """Validate data configuration section."""
    if "data" not in config:
        raise KeyError("Missing required config key: data")

    data = config["data"]

    # Validate split_file
    validate_split_file(data)

    # Validate loading subsection
    validate_data_loading_section(data)

    # Validate augmentation subsection
    if "augmentation" not in data:
        raise KeyError("Missing required config key: data.augmentation")

    # Validate balancing subsection (optional - backwards compatible)
    if "balancing" in data:
        _validate_balancing_config(data["balancing"])

    _validate_augmentation_config(data["augmentation"])


# Keys of data.augmentation. vertical_flip and rotate90 are optional (false when
# absent, so older configs stay valid); the others are read unconditionally by
# the training setup and are required.
DIFFUSION_AUGMENTATION_KEYS = {
    "horizontal_flip",
    "vertical_flip",
    "rotate90",
    "rotation_degrees",
    "color_jitter",
}
REQUIRED_AUGMENTATION_KEYS = ("horizontal_flip", "rotation_degrees", "color_jitter")


def _validate_augmentation_config(aug: Any) -> None:
    """Validate data.augmentation (a misspelled key is an error, not ignored)."""
    if not isinstance(aug, dict):
        raise ValueError("data.augmentation must be a mapping")
    unexpected = set(aug) - DIFFUSION_AUGMENTATION_KEYS
    if unexpected:
        raise ValueError(
            f"Unexpected data.augmentation keys: {sorted(unexpected)}. "
            f"Allowed: {sorted(DIFFUSION_AUGMENTATION_KEYS)}"
        )
    for key in REQUIRED_AUGMENTATION_KEYS:
        if key not in aug:
            raise KeyError(f"Missing required config key: data.augmentation.{key}")
    for key in ("horizontal_flip", "vertical_flip", "rotate90"):
        if key in aug and not isinstance(aug[key], bool):
            raise ValueError(f"data.augmentation.{key} must be a boolean")
    rotation = aug["rotation_degrees"]
    if (
        isinstance(rotation, bool)
        or not isinstance(rotation, (int, float))
        or rotation < 0
    ):
        raise ValueError(
            "data.augmentation.rotation_degrees must be a non-negative number"
        )
    jitter = aug["color_jitter"]
    if not isinstance(jitter, dict):
        raise ValueError("data.augmentation.color_jitter must be a mapping")
    unexpected = set(jitter) - {"enabled", "strength"}
    if unexpected:
        raise ValueError(
            f"Unexpected data.augmentation.color_jitter keys: {sorted(unexpected)}. "
            "Allowed: ['enabled', 'strength']"
        )
    if "enabled" not in jitter:
        raise KeyError(
            "Missing required config key: data.augmentation.color_jitter.enabled"
        )
    if not isinstance(jitter["enabled"], bool):
        raise ValueError("data.augmentation.color_jitter.enabled must be a boolean")
    if "strength" in jitter:
        strength = jitter["strength"]
        if (
            isinstance(strength, bool)
            or not isinstance(strength, (int, float))
            or strength < 0
        ):
            raise ValueError(
                "data.augmentation.color_jitter.strength must be a non-negative number"
            )


def _validate_balancing_config(balancing: Dict[str, Any]) -> None:
    """Validate data.balancing configuration section.

    Args:
        balancing: The balancing configuration dictionary

    Raises:
        ValueError: If configuration values are invalid
    """
    valid_methods = ["inverse_frequency", "effective_num", "manual"]

    # Track how many data strategies are enabled
    enabled_strategies = []

    # --- Validate weighted_sampler ---
    if "weighted_sampler" in balancing:
        ws = balancing["weighted_sampler"]
        if ws.get("enabled"):
            enabled_strategies.append("weighted_sampler")

        if "method" in ws and ws["method"] is not None:
            if ws["method"] not in valid_methods:
                raise ValueError(
                    f"data.balancing.weighted_sampler.method must be one of "
                    f"{valid_methods}, got '{ws['method']}'"
                )

        if ws.get("method") == "manual":
            mw = ws.get("manual_weights")
            if mw is None or not isinstance(mw, list) or len(mw) == 0:
                raise ValueError(
                    "data.balancing.weighted_sampler.manual_weights must be a "
                    "non-empty list when method='manual'"
                )
            if not all(isinstance(w, (int, float)) and w > 0 for w in mw):
                raise ValueError(
                    "data.balancing.weighted_sampler.manual_weights must contain "
                    "only positive numbers"
                )

        if "beta" in ws and ws["beta"] is not None:
            if (
                not isinstance(ws["beta"], (int, float))
                or ws["beta"] <= 0
                or ws["beta"] >= 1
            ):
                raise ValueError(
                    "data.balancing.weighted_sampler.beta must be between 0 and 1 "
                    "(exclusive)"
                )

        if "replacement" in ws and not isinstance(ws["replacement"], bool):
            raise ValueError(
                "data.balancing.weighted_sampler.replacement must be a boolean"
            )

        if "num_samples" in ws and ws["num_samples"] is not None:
            if not isinstance(ws["num_samples"], int) or ws["num_samples"] < 1:
                raise ValueError(
                    "data.balancing.weighted_sampler.num_samples must be a "
                    "positive integer or null"
                )

    # --- Validate downsampling ---
    if "downsampling" in balancing:
        ds = balancing["downsampling"]
        if ds.get("enabled"):
            enabled_strategies.append("downsampling")

        if "target_ratio" in ds and ds["target_ratio"] is not None:
            if (
                not isinstance(ds["target_ratio"], (int, float))
                or ds["target_ratio"] <= 0
                or ds["target_ratio"] > 1.0
            ):
                raise ValueError(
                    "data.balancing.downsampling.target_ratio must be a positive "
                    "float between 0 (exclusive) and 1.0 (inclusive)"
                )

    # --- Validate upsampling ---
    if "upsampling" in balancing:
        us = balancing["upsampling"]
        if us.get("enabled"):
            enabled_strategies.append("upsampling")

        if "target_ratio" in us and us["target_ratio"] is not None:
            if (
                not isinstance(us["target_ratio"], (int, float))
                or us["target_ratio"] <= 0
                or us["target_ratio"] > 1.0
            ):
                raise ValueError(
                    "data.balancing.upsampling.target_ratio must be a positive "
                    "float between 0 (exclusive) and 1.0 (inclusive)"
                )

    # --- Validate class_weights ---
    if "class_weights" in balancing:
        cw = balancing["class_weights"]

        if "method" in cw and cw["method"] is not None:
            if cw["method"] not in valid_methods:
                raise ValueError(
                    f"data.balancing.class_weights.method must be one of "
                    f"{valid_methods}, got '{cw['method']}'"
                )

        if cw.get("method") == "manual":
            mw = cw.get("manual_weights")
            if mw is None or not isinstance(mw, list) or len(mw) == 0:
                raise ValueError(
                    "data.balancing.class_weights.manual_weights must be a "
                    "non-empty list when method='manual'"
                )
            if not all(isinstance(w, (int, float)) and w > 0 for w in mw):
                raise ValueError(
                    "data.balancing.class_weights.manual_weights must contain "
                    "only positive numbers"
                )

        if "beta" in cw and cw["beta"] is not None:
            if (
                not isinstance(cw["beta"], (int, float))
                or cw["beta"] <= 0
                or cw["beta"] >= 1
            ):
                raise ValueError(
                    "data.balancing.class_weights.beta must be between 0 and 1 "
                    "(exclusive)"
                )

        if "normalize" in cw and not isinstance(cw["normalize"], bool):
            raise ValueError("data.balancing.class_weights.normalize must be a boolean")

    # Warn if multiple data strategies are enabled
    if len(enabled_strategies) > 1:
        _logger.warning(
            f"Multiple data balancing strategies enabled: {enabled_strategies}. "
            f"Only one will be used. Priority: weighted_sampler > downsampling > upsampling"
        )


def _validate_output_config(config: Dict[str, Any]) -> None:
    """Validate output configuration section."""
    required_subdirs = ["logs", "checkpoints", "samples", "generated"]
    validate_output_section(config, required_subdirs)


def _validate_config_consistency(config: Dict[str, Any]) -> None:
    """Validate cross-parameter consistency in configuration.

    Checks:
    - If conditioning.type == "class", num_classes must be set
    - scheduler.T_max == "auto" handling

    Args:
        config: Full configuration dictionary

    Raises:
        ValueError: If configuration has consistency issues
    """
    # Check conditioning consistency
    model = config.get("model", {})
    cond = model.get("conditioning", {})
    cond_type = cond.get("type")

    if cond_type == "class":
        num_classes = cond.get("num_classes")
        if num_classes is None or num_classes <= 0:
            raise ValueError(
                "model.conditioning.num_classes must be set and positive when "
                "conditioning.type='class'"
            )

    # Check scheduler T_max (will be handled in code, not validation)
    # Just validate the value is valid
    if "training" in config:
        scheduler_config = config["training"].get("scheduler", {})
        t_max = scheduler_config.get("T_max")
        if t_max is not None and t_max != "auto":
            if not isinstance(t_max, int) or t_max < 1:
                raise ValueError(
                    "training.scheduler.T_max must be 'auto' or a positive integer"
                )


def _validate_training_config(config: Dict[str, Any]) -> None:
    """Validate training-specific configuration."""
    if "training" not in config:
        raise KeyError("Missing required config key: training")

    training = config["training"]

    # Validate core training parameters
    validate_training_epochs(training)

    # Validate optimizer subsection
    if "optimizer" not in training:
        raise KeyError("Missing required config key: training.optimizer")

    opt = training["optimizer"]
    if opt.get("type") is None:
        raise ValueError("training.optimizer.type is required and cannot be None")
    if opt.get("learning_rate") is None:
        raise ValueError(
            "training.optimizer.learning_rate is required and cannot be None"
        )

    validate_optimizer_section(opt, valid_types=["adam", "adamw"])

    # Validate scheduler subsection
    if "scheduler" in training:
        validate_scheduler_section(
            training["scheduler"], valid_types=["cosine", "step", "plateau", None]
        )

    # Validate EMA subsection
    if "ema" not in training:
        raise KeyError("Missing required config key: training.ema")

    ema = training["ema"]
    if "enabled" not in ema or not isinstance(ema["enabled"], bool):
        raise ValueError("training.ema.enabled must be a boolean")

    if ema["enabled"]:
        if "decay" not in ema or ema["decay"] is None:
            raise ValueError("training.ema.decay is required when EMA is enabled")

        if (
            not isinstance(ema["decay"], (int, float))
            or ema["decay"] <= 0
            or ema["decay"] >= 1
        ):
            raise ValueError("training.ema.decay must be a number between 0 and 1")

    # Validate checkpointing subsection
    if "checkpointing" not in training:
        raise KeyError("Missing required config key: training.checkpointing")

    validate_checkpointing_section(training["checkpointing"])

    # Validate validation subsection
    if "validation" in training:
        validate_validation_section(training["validation"])

    # Validate visualization subsection
    if "visualization" in training:
        vis = training["visualization"]
        if "enabled" in vis and not isinstance(vis["enabled"], bool):
            raise ValueError("training.visualization.enabled must be a boolean")
        # Validate each interval key: must be positive int or null (None)
        for interval_key in [
            "log_images_interval",
            "log_denoising_interval",
        ]:
            if interval_key in vis and vis[interval_key] is not None:
                if not isinstance(vis[interval_key], int) or vis[interval_key] < 1:
                    raise ValueError(
                        f"training.visualization.{interval_key} "
                        "interval must be a positive integer or null"
                    )
        if "num_samples" in vis:
            if not isinstance(vis["num_samples"], int) or vis["num_samples"] < 1:
                raise ValueError(
                    "training.visualization.num_samples must be a positive integer"
                )
        if "guidance_scale" in vis:
            if (
                not isinstance(vis["guidance_scale"], (int, float))
                or vis["guidance_scale"] < 0.0
            ):
                raise ValueError("training.visualization.guidance_scale must be >= 0.0")

    # Validate performance subsection
    if "performance" in training:
        perf = training["performance"]
        bool_fields = ["use_amp", "use_tf32", "cudnn_benchmark", "compile_model"]
        for field in bool_fields:
            if field in perf and not isinstance(perf[field], bool):
                raise ValueError(f"training.performance.{field} must be a boolean")

    # Validate resume subsection
    if "resume" in training:
        resume = training["resume"]
        if "enabled" in resume and not isinstance(resume["enabled"], bool):
            raise ValueError("training.resume.enabled must be a boolean")
        if resume.get("enabled") and not resume.get("checkpoint"):
            raise ValueError(
                "training.resume.checkpoint is required when resume is enabled"
            )


def _validate_generation_config(config: Dict[str, Any]) -> None:
    """Validate generation-specific configuration."""
    if "generation" not in config:
        raise KeyError("Missing required config key: generation")

    generation = config["generation"]

    # Validate checkpoint (required for generation)
    if "checkpoint" not in generation or generation["checkpoint"] is None:
        raise ValueError("generation.checkpoint is required for generate mode")

    # Validate sampling subsection
    if "sampling" in generation:
        sampling = generation["sampling"]
        if "num_samples" in sampling:
            if (
                not isinstance(sampling["num_samples"], int)
                or sampling["num_samples"] < 1
            ):
                raise ValueError(
                    "generation.sampling.num_samples must be a positive integer"
                )

        if "guidance_scale" in sampling:
            if (
                not isinstance(sampling["guidance_scale"], (int, float))
                or sampling["guidance_scale"] < 0.0
            ):
                raise ValueError("generation.sampling.guidance_scale must be >= 0.0")

        if "use_ema" in sampling and not isinstance(sampling["use_ema"], bool):
            raise ValueError("generation.sampling.use_ema must be a boolean")

        if "ema_decay" in sampling:
            if sampling["use_ema"] if "use_ema" in sampling else True:
                if (
                    not isinstance(sampling["ema_decay"], (int, float))
                    or sampling["ema_decay"] <= 0
                    or sampling["ema_decay"] >= 1
                ):
                    raise ValueError(
                        "generation.sampling.ema_decay must be a number between 0 and 1"
                    )

        if "batch_size" in sampling:
            if (
                not isinstance(sampling["batch_size"], int)
                or sampling["batch_size"] < 1
            ):
                raise ValueError(
                    "generation.sampling.batch_size must be a positive integer"
                )

        class_selection = sampling.get("class_selection")
        if class_selection is not None:
            if not isinstance(class_selection, list) or len(class_selection) == 0:
                raise ValueError(
                    "generation.sampling.class_selection must be a non-empty list or null"
                )
            if not all(isinstance(c, int) and c >= 0 for c in class_selection):
                raise ValueError(
                    "generation.sampling.class_selection must contain non-negative integers"
                )
            if len(class_selection) != len(set(class_selection)):
                raise ValueError(
                    "generation.sampling.class_selection must not contain duplicate class indices"
                )
            num_classes = (
                config.get("model", {}).get("conditioning", {}).get("num_classes")
            )
            if num_classes is not None:
                invalid = [c for c in class_selection if c >= num_classes]
                if invalid:
                    raise ValueError(
                        f"generation.sampling.class_selection contains indices {invalid} "
                        f">= num_classes ({num_classes})"
                    )

    # Validate output subsection
    if "output" in generation:
        out = generation["output"]
        if "save_individual" in out and not isinstance(out["save_individual"], bool):
            raise ValueError("generation.output.save_individual must be a boolean")
        if "save_grid" in out and not isinstance(out["save_grid"], bool):
            raise ValueError("generation.output.save_grid must be a boolean")
        if "grid_nrow" in out:
            if not isinstance(out["grid_nrow"], int) or out["grid_nrow"] < 1:
                raise ValueError(
                    "generation.output.grid_nrow must be a positive integer"
                )


def get_resolution_config(image_size: int) -> Dict[str, Any]:
    """Get resolution-specific configuration overrides.

    Different image sizes may require different model architectures and
    training settings for optimal results.

    Args:
        image_size: Target image resolution (e.g., 40, 64, 128, 256)

    Returns:
        Dictionary containing resolution-specific configuration overrides

    Raises:
        ValueError: If image_size is not supported

    Example:
        >>> config = get_resolution_config(64)
        >>> print(config["model"]["architecture"]["model_channels"])
        128
    """
    resolution_configs = {
        40: {
            "model": {
                "architecture": {
                    "image_size": 40,
                    "model_channels": 64,
                    "channel_multipliers": [1, 2, 4],
                    "use_attention": [False, False, True],
                },
            },
            "data": {
                "loading": {
                    "batch_size": 32,
                },
            },
        },
        64: {
            "model": {
                "architecture": {
                    "image_size": 64,
                    "model_channels": 128,
                    "channel_multipliers": [1, 2, 2, 2],
                    "use_attention": [False, False, False, True],
                },
            },
            "data": {
                "loading": {
                    "batch_size": 64,
                },
            },
        },
        128: {
            "model": {
                "architecture": {
                    "image_size": 128,
                    "model_channels": 128,
                    "channel_multipliers": [1, 1, 2, 2, 4],
                    "use_attention": [False, False, False, False, True],
                },
            },
            "data": {
                "loading": {
                    "batch_size": 32,
                },
            },
        },
        256: {
            "model": {
                "architecture": {
                    "image_size": 256,
                    "model_channels": 128,
                    "channel_multipliers": [1, 1, 2, 2, 4, 4],
                    "use_attention": [False, False, False, False, False, True],
                },
            },
            "data": {
                "loading": {
                    "batch_size": 16,
                },
            },
        },
    }

    if image_size not in resolution_configs:
        raise ValueError(
            f"Unsupported image_size: {image_size}. "
            f"Must be one of {list(resolution_configs.keys())}"
        )

    return resolution_configs[image_size]
