"""Tests for Classifier Configuration

This module tests the classifier configuration management, including:
- Configuration validation
- Model-specific configuration overrides
"""

from pathlib import Path

import pytest
import yaml

from src.experiments.classifier.config import (
    get_model_specific_config,
    validate_augmentation_section,
    validate_balancing_section,
    validate_config,
    validate_contrast_class,
    validate_loss_section,
    validate_positive_class,
)

# Resolve project root so config file tests work regardless of working directory
_PROJECT_ROOT = Path(__file__).resolve().parents[3]

# ============================================================================
# Unit Tests - Fast, Pure Logic
# ============================================================================


@pytest.mark.unit
class TestGetModelSpecificConfig:
    """Test model-specific configuration overrides."""

    def test_resnet50_config(self):
        """Test ResNet50 specific configuration."""
        config = get_model_specific_config("resnet50")

        assert isinstance(config, dict)
        assert "data" in config
        assert config["data"]["image_size"] == 256
        assert config["data"]["crop_size"] == 224
        assert config["data"]["normalize"] == "imagenet"

    def test_resnet101_config(self):
        """Test ResNet101 specific configuration."""
        config = get_model_specific_config("resnet101")

        assert isinstance(config, dict)
        assert "data" in config
        assert config["data"]["image_size"] == 256
        assert config["data"]["crop_size"] == 224

    def test_resnet152_config(self):
        """Test ResNet152 specific configuration."""
        config = get_model_specific_config("resnet152")

        assert isinstance(config, dict)
        assert "data" in config
        assert config["data"]["image_size"] == 256
        assert config["data"]["crop_size"] == 224

    def test_inceptionv3_config(self):
        """Test InceptionV3 specific configuration."""
        config = get_model_specific_config("inceptionv3")

        assert isinstance(config, dict)
        assert "data" in config
        assert "model" in config

        # InceptionV3 requires 299x299 input
        assert config["data"]["image_size"] == 320
        assert config["data"]["crop_size"] == 299
        assert config["data"]["normalize"] == "imagenet"

        # InceptionV3 has dropout parameter
        assert "dropout" in config["model"]
        assert config["model"]["dropout"] == 0.5

    def test_invalid_model_name(self):
        """Test error with invalid model name."""
        with pytest.raises(ValueError, match="Unsupported model"):
            get_model_specific_config("invalid_model")

    def test_all_supported_models(self):
        """Test that all supported models have configurations."""
        supported_models = [
            "resnet50",
            "resnet101",
            "resnet152",
            "inceptionv3",
            "swin_t",
        ]

        for model in supported_models:
            config = get_model_specific_config(model)
            assert isinstance(config, dict)

    def test_swin_t_config(self):
        config = get_model_specific_config("swin_t")
        assert config["data"]["crop_size"] == 224
        assert config["data"]["normalize"] == "imagenet"


@pytest.mark.unit
class TestValidateAugmentationSection:
    """data.augmentation: types of present keys, color jitter strengths."""

    def test_existing_style_section_passes(self):
        validate_augmentation_section(
            {
                "horizontal_flip": True,
                "rotation_degrees": 0,
                "color_jitter": {
                    "enabled": False,
                    "brightness": 0.2,
                    "contrast": 0.2,
                    "saturation": 0.2,
                    "hue": 0.1,
                },
            }
        )

    def test_strong_augmentation_passes(self):
        validate_augmentation_section(
            {
                "horizontal_flip": True,
                "vertical_flip": True,
                "rotate90": True,
                "rotation_degrees": 0,
                "color_jitter": {
                    "enabled": True,
                    "brightness": 0.2,
                    "contrast": 0.2,
                    "saturation": 0.0,
                    "hue": 0.0,
                },
            }
        )

    def test_enabled_without_strengths_passes(self):
        validate_augmentation_section({"color_jitter": {"enabled": True}})
        validate_augmentation_section({"color_jitter": True})
        validate_augmentation_section({})

    @pytest.mark.parametrize(
        "augmentation, error, match",
        [
            ("flip", ValueError, "must be a mapping"),
            (
                {"horzontal_flip": True},
                ValueError,
                r"Unexpected data.augmentation keys: \['horzontal_flip'\]",
            ),
            (
                {"color_jitter": {"enabled": False, "strength": 0.1}},
                ValueError,
                r"Unexpected data.augmentation.color_jitter keys: \['strength'\]",
            ),
            ({"vertical_flip": 1}, ValueError, "vertical_flip must be a boolean"),
            ({"rotate90": "yes"}, ValueError, "rotate90 must be a boolean"),
            ({"horizontal_flip": None}, ValueError, "horizontal_flip"),
            ({"rotation_degrees": -5}, ValueError, "rotation_degrees"),
            ({"color_jitter": 0.2}, ValueError, "mapping or boolean"),
            ({"color_jitter": {"enabled": "on"}}, ValueError, "enabled"),
            (
                {"color_jitter": {"enabled": True, "brightness": 0.2}},
                ValueError,
                "give all of",
            ),
            (
                {
                    "color_jitter": {
                        "enabled": True,
                        "brightness": -0.1,
                        "contrast": 0.2,
                        "saturation": 0.0,
                        "hue": 0.0,
                    }
                },
                ValueError,
                "brightness must be a non-negative number",
            ),
            (
                {
                    "color_jitter": {
                        "enabled": True,
                        "brightness": 0.2,
                        "contrast": 0.2,
                        "saturation": 0.0,
                        "hue": 0.6,
                    }
                },
                ValueError,
                "hue must be at most 0.5",
            ),
        ],
    )
    def test_invalid(self, augmentation, error, match):
        with pytest.raises(error, match=match):
            validate_augmentation_section(augmentation)

    def test_disabled_jitter_strengths_not_checked(self):
        validate_augmentation_section(
            {"color_jitter": {"enabled": False, "brightness": 0.2}}
        )

    def test_validate_config_rejects_bad_augmentation(self):
        config = get_v2_default_config()
        config["data"]["augmentation"]["vertical_flip"] = "yes"
        with pytest.raises(ValueError, match="vertical_flip must be a boolean"):
            validate_config(config)

    def test_validate_config_accepts_swin_t(self):
        config = get_v2_default_config()
        config["model"]["architecture"]["name"] = "swin_t"
        validate_config(config)


@pytest.mark.unit
class TestValidateTrainableLayers:
    """model.initialization.trainable_layers: null or a list of strings."""

    @pytest.mark.parametrize("value", [None, [], ["layer4*"], ["merge4", "stage4"]])
    def test_valid(self, value):
        config = get_v2_default_config()
        config["model"]["initialization"]["trainable_layers"] = value
        validate_config(config)

    @pytest.mark.parametrize("value", ["stage4", ["stage4", 4], [""], {"a": 1}])
    def test_invalid(self, value):
        config = get_v2_default_config()
        config["model"]["initialization"]["trainable_layers"] = value
        with pytest.raises(ValueError, match="trainable_layers must be null or a list"):
            validate_config(config)


# ============================================================================
# Component Tests - With File I/O
# ============================================================================


def get_v2_default_config():
    """Helper function to get a valid V2 config for testing.

    Loads from configs/examples/classifier.yaml to stay in sync with the
    canonical example config (single source of truth).
    """
    import copy

    config_path = _PROJECT_ROOT / "configs/examples/classifier.yaml"
    with open(config_path) as f:
        return copy.deepcopy(yaml.safe_load(f))


def _make_evaluate_config() -> dict:
    """Create a valid evaluate-mode config (no filesystem dependency)."""
    config = get_v2_default_config()
    config["mode"] = "evaluate"
    config["evaluation"] = {
        "checkpoint": "path/to/checkpoint.pth",
        "bootstrap": {
            "enabled": False,
            "n_bootstrap": 1000,
            "confidence_level": 0.95,
            "save_predictions": False,
        },
    }
    config["output"]["subdirs"]["reports"] = "reports"
    return config


@pytest.mark.unit
class TestValidateConfig:
    """Test configuration validation."""

    def test_valid_config(self):
        """Test that valid config passes validation."""
        config = get_v2_default_config()
        # Should not raise
        validate_config(config)

    def test_missing_mode_key(self):
        """Test validation fails with missing mode key."""
        config = get_v2_default_config()
        del config["mode"]

        with pytest.raises(KeyError, match="Missing required config key: mode"):
            validate_config(config)

    def test_missing_compute_key(self):
        """Test validation fails with missing compute key."""
        config = get_v2_default_config()
        del config["compute"]

        with pytest.raises(KeyError, match="Missing required config key: compute"):
            validate_config(config)

    def test_invalid_mode(self):
        """Test validation fails with invalid mode."""
        config = get_v2_default_config()
        config["mode"] = "invalid"

        with pytest.raises(ValueError, match="Invalid mode"):
            validate_config(config)

    def test_valid_modes(self):
        """Test validation succeeds with all valid modes."""
        # Train mode
        config = get_v2_default_config()
        config["mode"] = "train"
        validate_config(config)

        # Evaluate mode
        eval_config = _make_evaluate_config()
        validate_config(eval_config)

    def test_invalid_device(self):
        """Test validation fails with invalid device."""
        config = get_v2_default_config()
        config["compute"]["device"] = "tpu"

        with pytest.raises(ValueError, match="Invalid device"):
            validate_config(config)

    def test_valid_devices(self):
        """Test validation succeeds with all valid devices."""
        config = get_v2_default_config()

        for device in ["cuda", "cpu", "auto"]:
            config["compute"]["device"] = device
            validate_config(config)

    def test_missing_architecture_section(self):
        """Test validation fails with missing architecture section."""
        config = get_v2_default_config()
        del config["model"]["architecture"]

        with pytest.raises(
            KeyError, match="Missing required field: model.architecture"
        ):
            validate_config(config)

    def test_invalid_model_name(self):
        """Test validation fails with invalid model name."""
        config = get_v2_default_config()
        config["model"]["architecture"]["name"] = "invalid_model"

        with pytest.raises(ValueError, match="Invalid model name"):
            validate_config(config)

    def test_missing_data_sections(self):
        """Test validation fails with missing data sections."""
        for section in ["split_file", "loading", "preprocessing", "augmentation"]:
            config_copy = get_v2_default_config()
            del config_copy["data"][section]

            with pytest.raises(
                KeyError, match=f"Missing required field: data.{section}"
            ):
                validate_config(config_copy)

    def test_missing_output_subdirs(self):
        """Test validation fails with missing output subdirs."""
        config = get_v2_default_config()
        del config["output"]["subdirs"]

        with pytest.raises(
            KeyError, match="Missing required config key: output.subdirs"
        ):
            validate_config(config)

    def test_missing_required_subdirs(self):
        """Test validation fails with missing required subdirs."""
        for subdir in ["logs", "checkpoints"]:
            config_copy = get_v2_default_config()
            del config_copy["output"]["subdirs"][subdir]

            with pytest.raises(
                ValueError, match=f"output.subdirs.{subdir} is required"
            ):
                validate_config(config_copy)

    def test_invalid_optimizer_type(self):
        """Test validation fails with invalid optimizer type."""
        config = get_v2_default_config()
        config["training"]["optimizer"]["type"] = "invalid"

        with pytest.raises(ValueError, match="Invalid optimizer"):
            validate_config(config)

    def test_invalid_scheduler_type(self):
        """Test validation fails with invalid scheduler type."""
        config = get_v2_default_config()
        config["training"]["scheduler"]["type"] = "invalid"

        with pytest.raises(ValueError, match="Invalid scheduler"):
            validate_config(config)

    def test_evaluate_mode_requires_checkpoint(self):
        """Test validation fails in evaluate mode without checkpoint."""
        config = _make_evaluate_config()
        config["evaluation"]["checkpoint"] = None  # Invalid: should be a path

        with pytest.raises(
            ValueError, match="evaluation.checkpoint is required for evaluate mode"
        ):
            validate_config(config)

    def test_evaluate_mode_requires_reports_subdir(self):
        """Test validation fails in evaluate mode without reports subdir."""
        config = _make_evaluate_config()
        config["output"]["subdirs"].pop("reports", None)

        with pytest.raises(
            ValueError, match="output.subdirs.reports is required for evaluate mode"
        ):
            validate_config(config)

    def test_evaluate_mode_accepts_valid_split(self):
        """Test that a valid evaluation.split passes validation."""
        config = _make_evaluate_config()
        config["evaluation"]["split"] = "test"
        validate_config(config)  # Should not raise

    def test_evaluate_mode_rejects_invalid_split(self):
        """Test that an unsupported evaluation.split raises ValueError."""
        config = _make_evaluate_config()
        config["evaluation"]["split"] = "holdout"

        with pytest.raises(ValueError, match="evaluation.split must be one of"):
            validate_config(config)

    def test_save_latest_valid_true(self):
        """save_latest: true is accepted."""
        config = get_v2_default_config()
        config["training"]["checkpointing"]["save_latest"] = True
        validate_config(config)  # should not raise

    def test_save_latest_valid_false(self):
        """save_latest: false is accepted."""
        config = get_v2_default_config()
        config["training"]["checkpointing"]["save_latest"] = False
        validate_config(config)  # should not raise

    def test_save_latest_missing_is_optional(self):
        """save_latest absent from config is accepted (optional field)."""
        config = get_v2_default_config()
        config["training"]["checkpointing"].pop("save_latest", None)
        validate_config(config)  # should not raise

    def test_save_latest_invalid_type(self):
        """save_latest with non-bool raises ValueError."""
        config = get_v2_default_config()
        config["training"]["checkpointing"]["save_latest"] = "yes"
        with pytest.raises(ValueError, match="save_latest must be a boolean"):
            validate_config(config)


@pytest.mark.unit
class TestValidateValidationSection:
    """Test validation of the training.validation section."""

    @pytest.mark.parametrize(
        "metric",
        ["accuracy", "loss", "balanced_accuracy", "f1_macro", "f1_1"],
    )
    def test_allowed_metrics_pass(self, metric):
        config = get_v2_default_config()
        config["training"]["validation"]["metric"] = metric
        validate_config(config)  # should not raise

    def test_invalid_metric_raises(self):
        config = get_v2_default_config()
        config["training"]["validation"]["metric"] = "recall_1"
        with pytest.raises(ValueError, match="Invalid training.validation.metric"):
            validate_config(config)

    def test_f1_of_configured_positive_class_passes(self):
        """A multi-class run may select f1_{positive_class} for early stopping."""
        config = get_v2_default_config()
        config["model"]["architecture"]["num_classes"] = 3
        config["data"]["positive_class"] = 2
        config["training"]["validation"]["metric"] = "f1_2"
        validate_config(config)  # should not raise

    def test_f1_of_non_positive_class_raises(self):
        """f1_N is rejected when N is neither class 1 nor the positive class."""
        config = get_v2_default_config()
        config["model"]["architecture"]["num_classes"] = 3
        config["data"]["positive_class"] = 2
        config["training"]["validation"]["metric"] = "f1_0"
        with pytest.raises(ValueError, match="Invalid training.validation.metric"):
            validate_config(config)

    def test_early_stopping_patience_null_passes(self):
        config = get_v2_default_config()
        config["training"]["validation"]["early_stopping_patience"] = None
        validate_config(config)  # should not raise

    def test_early_stopping_patience_positive_passes(self):
        config = get_v2_default_config()
        config["training"]["validation"]["early_stopping_patience"] = 8
        validate_config(config)  # should not raise

    @pytest.mark.parametrize("bad", [0, -3, 2.5, True, "8"])
    def test_early_stopping_patience_invalid_raises(self, bad):
        config = get_v2_default_config()
        config["training"]["validation"]["early_stopping_patience"] = bad
        with pytest.raises(ValueError, match="early_stopping_patience"):
            validate_config(config)

    @pytest.mark.parametrize("bad", [0, -1, 1.5, True])
    def test_frequency_invalid_raises(self, bad):
        config = get_v2_default_config()
        config["training"]["validation"]["frequency"] = bad
        with pytest.raises(ValueError, match="frequency must be a positive integer"):
            validate_config(config)

    def test_missing_validation_section_raises(self):
        config = get_v2_default_config()
        del config["training"]["validation"]
        with pytest.raises(KeyError, match="training.validation"):
            validate_config(config)

    @pytest.mark.parametrize(
        "field", ["enabled", "metric", "frequency", "early_stopping_patience"]
    )
    def test_missing_required_field_raises(self, field):
        config = get_v2_default_config()
        del config["training"]["validation"][field]
        with pytest.raises(KeyError, match=f"training.validation.{field}"):
            validate_config(config)

    @pytest.mark.parametrize("bad", ["false", "true", 1, 0, None])
    def test_enabled_non_bool_raises(self, bad):
        config = get_v2_default_config()
        config["training"]["validation"]["enabled"] = bad
        with pytest.raises(ValueError, match="enabled must be a boolean"):
            validate_config(config)

    def test_frequency_null_raises(self):
        config = get_v2_default_config()
        config["training"]["validation"]["frequency"] = None
        with pytest.raises(ValueError, match="frequency must be a positive integer"):
            validate_config(config)


@pytest.mark.unit
class TestValidateConfigErrorPaths:
    """Test untested validation error paths in validate_config."""

    def test_invalid_experiment_type(self):
        """experiment != 'classifier' raises ValueError."""
        config = get_v2_default_config()
        config["experiment"] = "diffusion"
        with pytest.raises(ValueError, match="Invalid experiment type"):
            validate_config(config)

    def test_architecture_field_is_none(self):
        """architecture field set to None raises ValueError."""
        config = get_v2_default_config()
        config["model"]["architecture"]["name"] = None
        with pytest.raises(ValueError, match="model.architecture.name cannot be None"):
            validate_config(config)

    def test_num_classes_not_positive(self):
        """num_classes = 0 or -1 raises ValueError."""
        config = get_v2_default_config()
        config["model"]["architecture"]["num_classes"] = 0
        with pytest.raises(ValueError, match="num_classes must be a positive integer"):
            validate_config(config)

        config = get_v2_default_config()
        config["model"]["architecture"]["num_classes"] = -1
        with pytest.raises(ValueError, match="num_classes must be a positive integer"):
            validate_config(config)

    def test_pretrained_not_bool(self):
        """pretrained = 'yes' raises ValueError."""
        config = get_v2_default_config()
        config["model"]["initialization"]["pretrained"] = "yes"
        with pytest.raises(
            ValueError, match="initialization.pretrained must be a boolean"
        ):
            validate_config(config)

    def test_init_checkpoint_valid(self):
        """A checkpoint path with skip_head passes."""
        config = get_v2_default_config()
        config["model"]["initialization"]["checkpoint"] = "runs/a/final_model.pth"
        config["model"]["initialization"]["skip_head"] = True
        validate_config(config)

    def test_init_checkpoint_requires_skip_head(self):
        config = get_v2_default_config()
        config["model"]["initialization"]["checkpoint"] = "a.pth"
        del config["model"]["initialization"]["skip_head"]
        with pytest.raises(KeyError, match="skip_head is required"):
            validate_config(config)

    @pytest.mark.parametrize("value", ["", "  ", 3])
    def test_init_checkpoint_bad_value(self, value):
        config = get_v2_default_config()
        config["model"]["initialization"]["checkpoint"] = value
        with pytest.raises(ValueError, match="checkpoint must be null"):
            validate_config(config)

    def test_skip_head_not_bool(self):
        config = get_v2_default_config()
        config["model"]["initialization"]["skip_head"] = "yes"
        with pytest.raises(ValueError, match="skip_head must be a boolean"):
            validate_config(config)

    def test_init_checkpoint_with_resume_rejected(self):
        config = get_v2_default_config()
        config["model"]["initialization"]["checkpoint"] = "a.pth"
        config["training"]["resume"]["enabled"] = True
        config["training"]["resume"]["checkpoint"] = "b.pth"
        with pytest.raises(ValueError, match="mutually exclusive"):
            validate_config(config)

    def test_freeze_backbone_not_bool(self):
        """freeze_backbone = 'yes' raises ValueError."""
        config = get_v2_default_config()
        config["model"]["initialization"]["freeze_backbone"] = "yes"
        with pytest.raises(
            ValueError, match="initialization.freeze_backbone must be a boolean"
        ):
            validate_config(config)

    def test_split_file_empty_string(self):
        """split_file = '' raises ValueError."""
        config = get_v2_default_config()
        config["data"]["split_file"] = ""
        with pytest.raises(
            ValueError, match="data.split_file must be a non-empty string"
        ):
            validate_config(config)

    def test_image_size_not_positive(self):
        """image_size = 0 raises ValueError."""
        config = get_v2_default_config()
        config["data"]["preprocessing"]["image_size"] = 0
        with pytest.raises(ValueError, match="image_size must be a positive integer"):
            validate_config(config)

    def test_crop_size_not_positive(self):
        """crop_size = 0 raises ValueError."""
        config = get_v2_default_config()
        config["data"]["preprocessing"]["crop_size"] = 0
        with pytest.raises(ValueError, match="crop_size must be a positive integer"):
            validate_config(config)

    def test_invalid_normalize_option(self):
        """normalize = 'invalid' raises ValueError."""
        config = get_v2_default_config()
        config["data"]["preprocessing"]["normalize"] = "invalid"
        with pytest.raises(ValueError, match="Invalid normalize option"):
            validate_config(config)

    def test_train_mode_missing_training(self):
        """train mode without training section raises KeyError."""
        config = get_v2_default_config()
        config["mode"] = "train"
        del config["training"]
        with pytest.raises(
            KeyError,
            match="Missing required section: training",
        ):
            validate_config(config)

    def test_train_mode_invalid_epochs(self):
        """epochs = 0 raises ValueError."""
        config = get_v2_default_config()
        config["training"]["epochs"] = 0
        with pytest.raises(ValueError, match="epochs must be a positive integer"):
            validate_config(config)

    def test_train_mode_missing_optimizer_type(self):
        """missing optimizer.type raises KeyError."""
        config = get_v2_default_config()
        del config["training"]["optimizer"]["type"]
        with pytest.raises(
            KeyError, match="Missing required field: training.optimizer.type"
        ):
            validate_config(config)

    def test_train_mode_missing_learning_rate(self):
        """missing optimizer.learning_rate raises KeyError."""
        config = get_v2_default_config()
        del config["training"]["optimizer"]["learning_rate"]
        with pytest.raises(
            KeyError, match="Missing required field: training.optimizer.learning_rate"
        ):
            validate_config(config)

    def test_evaluate_mode_missing_evaluation(self):
        """evaluate mode without evaluation key raises KeyError."""
        config = get_v2_default_config()
        config["mode"] = "evaluate"
        config.pop("evaluation", None)  # Remove evaluation section
        with pytest.raises(
            KeyError,
            match="Missing required section: evaluation",
        ):
            validate_config(config)


@pytest.mark.unit
class TestValidateSyntheticAugmentation:
    """Test synthetic_augmentation config validation."""

    def test_missing_section_passes(self):
        """synthetic_augmentation absent from config is accepted (optional)."""
        config = get_v2_default_config()
        config["data"].pop("synthetic_augmentation", None)
        validate_config(config)  # should not raise

    def test_disabled_passes(self):
        """synthetic_augmentation with enabled: false passes validation."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": False,
            "split_file": None,
            "limit": {"mode": None, "max_ratio": None, "max_samples": None},
        }
        validate_config(config)  # should not raise

    def test_enabled_with_valid_split_file(self):
        """enabled: true with valid split_file passes."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": None, "max_ratio": None, "max_samples": None},
        }
        validate_config(config)  # should not raise

    def test_enabled_missing_split_file(self):
        """enabled: true with missing split_file raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": None,
            "limit": {"mode": None},
        }
        with pytest.raises(ValueError, match="split_file must be a non-empty string"):
            validate_config(config)

    def test_enabled_empty_split_file(self):
        """enabled: true with empty string split_file raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "",
            "limit": {"mode": None},
        }
        with pytest.raises(ValueError, match="split_file must be a non-empty string"):
            validate_config(config)

    def test_invalid_limit_mode(self):
        """Invalid limit.mode raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "invalid"},
        }
        with pytest.raises(
            ValueError, match="Invalid synthetic_augmentation limit.mode"
        ):
            validate_config(config)

    def test_max_ratio_valid(self):
        """limit.mode = max_ratio with positive float passes."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "max_ratio", "max_ratio": 0.5, "max_samples": None},
        }
        validate_config(config)  # should not raise

    def test_max_ratio_missing_key(self):
        """limit.mode = max_ratio without max_ratio key raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "max_ratio"},
        }
        with pytest.raises(ValueError, match="max_ratio is required"):
            validate_config(config)

    def test_max_ratio_not_positive(self):
        """limit.mode = max_ratio with non-positive value raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "max_ratio", "max_ratio": 0},
        }
        with pytest.raises(ValueError, match="max_ratio must be a positive number"):
            validate_config(config)

    def test_max_ratio_none(self):
        """limit.mode = max_ratio with None raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "max_ratio", "max_ratio": None},
        }
        with pytest.raises(ValueError, match="max_ratio must be a positive number"):
            validate_config(config)

    def test_max_samples_valid(self):
        """limit.mode = max_samples with positive int passes."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "max_samples", "max_ratio": None, "max_samples": 100},
        }
        validate_config(config)  # should not raise

    def test_max_samples_missing_key(self):
        """limit.mode = max_samples without max_samples key raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "max_samples"},
        }
        with pytest.raises(ValueError, match="max_samples is required"):
            validate_config(config)

    def test_max_samples_not_positive(self):
        """limit.mode = max_samples with non-positive value raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "max_samples", "max_samples": 0},
        }
        with pytest.raises(ValueError, match="max_samples must be a positive integer"):
            validate_config(config)

    def test_max_samples_not_int(self):
        """limit.mode = max_samples with float raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "max_samples", "max_samples": 10.5},
        }
        with pytest.raises(ValueError, match="max_samples must be a positive integer"):
            validate_config(config)

    def test_max_ratio_bool_rejected(self):
        """limit.mode = max_ratio with bool value raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "max_ratio", "max_ratio": True},
        }
        with pytest.raises(ValueError, match="max_ratio must be a positive number"):
            validate_config(config)

    def test_max_samples_bool_rejected(self):
        """limit.mode = max_samples with bool value raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": "max_samples", "max_samples": True},
        }
        with pytest.raises(ValueError, match="max_samples must be a positive integer"):
            validate_config(config)

    def test_mode_replace_minority_valid(self):
        """mode = replace_minority with a valid replace_class passes."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "mode": "replace_minority",
            "replace_class": 1,
            "limit": {"mode": None, "max_ratio": None, "max_samples": None},
        }
        validate_config(config)  # should not raise

    def test_invalid_mode(self):
        """Invalid synthetic_augmentation.mode raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "mode": "bogus",
            "limit": {"mode": None},
        }
        with pytest.raises(ValueError, match="Invalid synthetic_augmentation.mode"):
            validate_config(config)

    def test_replace_minority_missing_replace_class(self):
        """mode = replace_minority without replace_class raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "mode": "replace_minority",
            "replace_class": None,
            "limit": {"mode": None},
        }
        with pytest.raises(
            ValueError, match="replace_class must be a non-negative integer"
        ):
            validate_config(config)

    def test_replace_minority_negative_replace_class(self):
        """mode = replace_minority with a negative replace_class raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "mode": "replace_minority",
            "replace_class": -1,
            "limit": {"mode": None},
        }
        with pytest.raises(
            ValueError, match="replace_class must be a non-negative integer"
        ):
            validate_config(config)

    def test_balancing_and_augmentation_mutual_exclusion(self):
        """enabled augmentation + enabled balancing raises ValueError."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": None, "max_ratio": None, "max_samples": None},
        }
        config["data"]["balancing"] = {
            "weighted_sampler": {"enabled": True, "method": "inverse_frequency"},
            "downsampling": {"enabled": False},
            "upsampling": {"enabled": False},
        }
        with pytest.raises(ValueError, match="Cannot use both data.balancing and"):
            validate_config(config)

    def test_balancing_disabled_with_augmentation_passes(self):
        """enabled augmentation + all balancing disabled passes."""
        config = get_v2_default_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": "outputs/selected.json",
            "limit": {"mode": None, "max_ratio": None, "max_samples": None},
        }
        config["data"]["balancing"] = {
            "weighted_sampler": {"enabled": False},
            "downsampling": {"enabled": False},
            "upsampling": {"enabled": False},
        }
        validate_config(config)  # should not raise

    def test_not_validated_in_evaluate_mode(self):
        """synthetic_augmentation is not validated in evaluate mode."""
        config = _make_evaluate_config()
        config["data"]["synthetic_augmentation"] = {
            "enabled": True,
            "split_file": None,  # would fail in train mode
            "limit": {"mode": None},
        }
        validate_config(config)  # should not raise

    def test_evaluate_mode_not_broken_by_augmentation_section(self):
        """evaluate mode validation still works with synthetic_augmentation present."""
        config = get_v2_default_config()
        config["mode"] = "evaluate"
        config.pop("evaluation", None)  # Remove evaluation section
        # Don't add evaluation section — should raise KeyError
        with pytest.raises(KeyError, match="Missing required section: evaluation"):
            validate_config(config)


@pytest.mark.unit
class TestValidateBootstrapConfig:
    """Test evaluation.bootstrap config validation."""

    def test_evaluate_mode_with_valid_bootstrap(self):
        """Valid bootstrap config passes validation."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": True,
            "n_bootstrap": 10000,
            "confidence_level": 0.95,
            "save_predictions": True,
        }
        validate_config(config)  # should not raise

    def test_evaluate_mode_with_disabled_bootstrap(self):
        """Disabled bootstrap config with all fields passes validation."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": False,
            "n_bootstrap": 1000,
            "confidence_level": 0.95,
            "save_predictions": False,
        }
        validate_config(config)  # should not raise

    def test_evaluate_mode_without_bootstrap_section(self):
        """Missing bootstrap section raises KeyError in evaluate mode."""
        config = _make_evaluate_config()
        config["evaluation"].pop("bootstrap", None)
        with pytest.raises(
            KeyError, match="Missing required field: evaluation.bootstrap"
        ):
            validate_config(config)

    def test_bootstrap_missing_enabled(self):
        """bootstrap without enabled key raises KeyError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "n_bootstrap": 10000,
            "confidence_level": 0.95,
            "save_predictions": True,
        }
        with pytest.raises(
            KeyError, match="Missing required field: evaluation.bootstrap.enabled"
        ):
            validate_config(config)

    def test_bootstrap_null_raises(self):
        """bootstrap: null raises ValueError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = None
        with pytest.raises(ValueError, match="evaluation.bootstrap must be a mapping"):
            validate_config(config)

    def test_bootstrap_list_raises(self):
        """bootstrap as a list raises ValueError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = ["enabled", True]
        with pytest.raises(ValueError, match="evaluation.bootstrap must be a mapping"):
            validate_config(config)

    def test_bootstrap_empty_dict_raises(self):
        """Empty bootstrap dict raises KeyError for missing fields."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {}
        with pytest.raises(
            KeyError, match="Missing required field: evaluation.bootstrap.enabled"
        ):
            validate_config(config)

    def test_bootstrap_enabled_not_bool(self):
        """bootstrap.enabled = 'yes' raises ValueError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": "yes",
            "n_bootstrap": 1000,
            "confidence_level": 0.95,
            "save_predictions": False,
        }
        with pytest.raises(
            ValueError, match="evaluation.bootstrap.enabled must be a boolean"
        ):
            validate_config(config)

    def test_bootstrap_missing_n_bootstrap(self):
        """bootstrap without n_bootstrap raises KeyError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": True,
            "confidence_level": 0.95,
            "save_predictions": True,
        }
        with pytest.raises(
            KeyError, match="Missing required field: evaluation.bootstrap.n_bootstrap"
        ):
            validate_config(config)

    def test_bootstrap_disabled_missing_field_raises(self):
        """Disabled bootstrap still requires all fields."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": False,
            "n_bootstrap": 1000,
            "confidence_level": 0.95,
            # save_predictions missing
        }
        with pytest.raises(
            KeyError,
            match="Missing required field: evaluation.bootstrap.save_predictions",
        ):
            validate_config(config)

    def test_bootstrap_n_bootstrap_not_positive(self):
        """n_bootstrap = 0 raises ValueError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": True,
            "n_bootstrap": 0,
            "confidence_level": 0.95,
            "save_predictions": True,
        }
        with pytest.raises(ValueError, match="n_bootstrap must be a positive integer"):
            validate_config(config)

    def test_bootstrap_n_bootstrap_bool_rejected(self):
        """n_bootstrap = True (bool) raises ValueError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": True,
            "n_bootstrap": True,
            "confidence_level": 0.95,
            "save_predictions": True,
        }
        with pytest.raises(ValueError, match="n_bootstrap must be a positive integer"):
            validate_config(config)

    def test_bootstrap_missing_confidence_level(self):
        """enabled bootstrap without confidence_level raises KeyError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": True,
            "n_bootstrap": 1000,
            "save_predictions": True,
        }
        with pytest.raises(
            KeyError,
            match="Missing required field: evaluation.bootstrap.confidence_level",
        ):
            validate_config(config)

    def test_bootstrap_confidence_level_out_of_range(self):
        """confidence_level = 0 or 1 raises ValueError."""
        for invalid in [0, 1, -0.1, 1.5]:
            config = _make_evaluate_config()
            config["evaluation"]["bootstrap"] = {
                "enabled": True,
                "n_bootstrap": 1000,
                "confidence_level": invalid,
                "save_predictions": True,
            }
            with pytest.raises(
                ValueError, match="confidence_level must be a number in"
            ):
                validate_config(config)

    def test_bootstrap_confidence_level_bool_rejected(self):
        """confidence_level = True (bool) raises ValueError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": True,
            "n_bootstrap": 1000,
            "confidence_level": True,
            "save_predictions": True,
        }
        with pytest.raises(ValueError, match="confidence_level must be a number in"):
            validate_config(config)

    def test_bootstrap_missing_save_predictions(self):
        """enabled bootstrap without save_predictions raises KeyError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": True,
            "n_bootstrap": 1000,
            "confidence_level": 0.95,
        }
        with pytest.raises(
            KeyError,
            match="Missing required field: evaluation.bootstrap.save_predictions",
        ):
            validate_config(config)

    def test_bootstrap_save_predictions_not_bool(self):
        """save_predictions = 'yes' raises ValueError."""
        config = _make_evaluate_config()
        config["evaluation"]["bootstrap"] = {
            "enabled": True,
            "n_bootstrap": 1000,
            "confidence_level": 0.95,
            "save_predictions": "yes",
        }
        with pytest.raises(
            ValueError,
            match="evaluation.bootstrap.save_predictions must be a boolean",
        ):
            validate_config(config)


@pytest.mark.unit
class TestValidateLossSection:
    """Tests for the optional model.loss config section."""

    def test_missing_loss_section_is_allowed(self):
        # Backward compatibility: omitting model.loss defaults to cross_entropy.
        config = get_v2_default_config()
        del config["model"]["loss"]
        validate_config(config)

    def test_cross_entropy_valid(self):
        validate_loss_section({"type": "cross_entropy"}, num_classes=2)

    def test_focal_valid(self):
        validate_loss_section({"type": "focal", "gamma": 2.0, "alpha": None}, 2)

    def test_focal_alpha_list_valid(self):
        validate_loss_section({"type": "focal", "gamma": 1.0, "alpha": [0.25, 0.75]}, 2)

    def test_class_balanced_valid(self):
        validate_loss_section(
            {"type": "class_balanced", "beta": 0.999, "base": "cross_entropy"}, 2
        )

    def test_class_balanced_focal_base_valid(self):
        validate_loss_section(
            {"type": "class_balanced", "beta": 0.99, "base": "focal", "gamma": 2.0}, 2
        )

    def test_unknown_type_rejected(self):
        with pytest.raises(ValueError):
            validate_loss_section({"type": "hinge"}, 2)

    def test_focal_missing_gamma_rejected(self):
        with pytest.raises(KeyError):
            validate_loss_section({"type": "focal", "alpha": None}, 2)

    def test_focal_negative_gamma_rejected(self):
        with pytest.raises(ValueError):
            validate_loss_section({"type": "focal", "gamma": -1.0}, 2)

    def test_focal_alpha_wrong_length_rejected(self):
        with pytest.raises(ValueError):
            validate_loss_section({"type": "focal", "gamma": 2.0, "alpha": [0.5]}, 2)

    def test_class_balanced_missing_beta_rejected(self):
        with pytest.raises(KeyError):
            validate_loss_section(
                {"type": "class_balanced", "base": "cross_entropy"}, 2
            )

    def test_class_balanced_beta_out_of_range_rejected(self):
        with pytest.raises(ValueError):
            validate_loss_section(
                {"type": "class_balanced", "beta": 1.0, "base": "cross_entropy"}, 2
            )

    def test_class_balanced_beta_zero_rejected(self):
        # beta=0 is rejected by compute_effective_num_weights at build time, so
        # validation must reject it too rather than accept a config that crashes.
        with pytest.raises(ValueError):
            validate_loss_section(
                {"type": "class_balanced", "beta": 0, "base": "cross_entropy"}, 2
            )

    def test_class_balanced_missing_base_rejected(self):
        with pytest.raises(KeyError):
            validate_loss_section({"type": "class_balanced", "beta": 0.99}, 2)

    def test_class_balanced_focal_base_missing_gamma_rejected(self):
        with pytest.raises(KeyError):
            validate_loss_section(
                {"type": "class_balanced", "beta": 0.99, "base": "focal"}, 2
            )

    def test_invalid_focal_in_full_config_rejected(self):
        config = get_v2_default_config()
        config["model"]["loss"] = {"type": "focal", "gamma": -2.0}
        with pytest.raises(ValueError):
            validate_config(config)

    def test_cross_entropy_extra_keys_rejected(self):
        # Strict: cross_entropy only allows "type"; stray keys are a typo signal.
        with pytest.raises(ValueError, match="Unexpected model.loss fields"):
            validate_loss_section({"type": "cross_entropy", "gamma": 2.0}, 2)

    def test_focal_unknown_key_rejected(self):
        # A typo like "alphaa" must fail rather than be silently ignored.
        with pytest.raises(ValueError, match="Unexpected model.loss fields"):
            validate_loss_section(
                {"type": "focal", "gamma": 2.0, "alphaa": [0.25, 0.75]}, 2
            )

    def test_focal_bool_gamma_rejected(self):
        # bool is a subclass of int; gamma=True must not pass as a number.
        with pytest.raises(ValueError):
            validate_loss_section({"type": "focal", "gamma": True}, 2)

    def test_focal_bool_alpha_entry_rejected(self):
        with pytest.raises(ValueError):
            validate_loss_section(
                {"type": "focal", "gamma": 2.0, "alpha": [True, False]}, 2
            )


@pytest.mark.component
class TestConfigFiles:
    """Test actual config files (configs/examples/classifier.yaml)."""

    def test_example_config_file(self):
        """Test that configs/examples/classifier.yaml is valid."""
        config_path = _PROJECT_ROOT / "configs/examples/classifier.yaml"

        if not config_path.exists():
            pytest.fail("Required file missing: configs/examples/classifier.yaml")

        with open(config_path) as f:
            config = yaml.safe_load(f)

        # Should validate
        validate_config(config)


@pytest.mark.unit
class TestValidateBalancingSection:
    """Test strict validation of the data.balancing section."""

    def test_valid_full_section_passes(self):
        validate_balancing_section(
            {
                "weighted_sampler": {
                    "enabled": False,
                    "method": "effective_num",
                    "beta": 0.999,
                    "manual_weights": None,
                    "replacement": True,
                    "num_samples": None,
                },
                "downsampling": {"enabled": False, "target_ratio": 1.0},
                "upsampling": {"enabled": True, "target_ratio": 0.5},
            }
        )

    def test_unexpected_top_level_strategy_rejected(self):
        with pytest.raises(ValueError, match="Unexpected data.balancing keys"):
            validate_balancing_section({"class_weights": {"enabled": True}})

    def test_unexpected_nested_key_rejected(self):
        with pytest.raises(
            ValueError, match="Unexpected data.balancing.upsampling keys"
        ):
            validate_balancing_section({"upsampling": {"enabled": True, "ratio": 0.5}})

    def test_invalid_method_rejected(self):
        with pytest.raises(ValueError, match="method must be one of"):
            validate_balancing_section(
                {"weighted_sampler": {"enabled": True, "method": "bogus"}}
            )

    def test_manual_method_requires_weights(self):
        with pytest.raises(ValueError, match="manual_weights must be a"):
            validate_balancing_section(
                {"weighted_sampler": {"enabled": True, "method": "manual"}}
            )

    def test_enabled_sampler_requires_method(self):
        # The dataloader hard-reads ws["method"] when enabled, so validation must
        # reject an enabled sampler with no method rather than let it KeyError.
        with pytest.raises(KeyError, match="weighted_sampler.method"):
            validate_balancing_section({"weighted_sampler": {"enabled": True}})

    def test_disabled_sampler_without_method_ok(self):
        # A disabled sampler never reaches the loader's method access, so no method
        # is required.
        validate_balancing_section({"weighted_sampler": {"enabled": False}})

    def test_upsampling_add_samples_passes(self):
        validate_balancing_section(
            {"upsampling": {"enabled": True, "target_ratio": None, "add_samples": 42}}
        )

    def test_upsampling_add_samples_null_keeps_target_ratio(self):
        validate_balancing_section(
            {"upsampling": {"enabled": True, "target_ratio": 1.0, "add_samples": None}}
        )

    @pytest.mark.parametrize("bad", [0, -3, 2.5, True, "42"])
    def test_upsampling_add_samples_invalid_rejected(self, bad):
        with pytest.raises(ValueError, match="add_samples must be a positive integer"):
            validate_balancing_section(
                {
                    "upsampling": {
                        "enabled": True,
                        "target_ratio": None,
                        "add_samples": bad,
                    }
                }
            )

    def test_upsampling_add_samples_excludes_target_ratio(self):
        with pytest.raises(ValueError, match="either target_ratio or add_samples"):
            validate_balancing_section(
                {
                    "upsampling": {
                        "enabled": True,
                        "target_ratio": 1.0,
                        "add_samples": 42,
                    }
                }
            )

    def test_enabled_upsampling_with_both_null_rejected(self):
        # The loader would call upsample_dataset(target_ratio=None) and fail at train time.
        with pytest.raises(ValueError, match="target_ratio null and no add_samples"):
            validate_balancing_section(
                {
                    "upsampling": {
                        "enabled": True,
                        "target_ratio": None,
                        "add_samples": None,
                    }
                }
            )

    def test_enabled_downsampling_with_null_target_ratio_rejected(self):
        with pytest.raises(
            ValueError, match="downsampling is enabled with target_ratio null"
        ):
            validate_balancing_section(
                {"downsampling": {"enabled": True, "target_ratio": None}}
            )

    def test_disabled_section_with_null_target_ratio_ok(self):
        validate_balancing_section(
            {
                "upsampling": {
                    "enabled": False,
                    "target_ratio": None,
                    "add_samples": None,
                }
            }
        )

    def test_enabled_section_without_target_ratio_key_ok(self):
        # An absent key keeps the loader default of 1.0, as before.
        validate_balancing_section({"upsampling": {"enabled": True}})

    def test_add_samples_not_allowed_for_downsampling(self):
        with pytest.raises(
            ValueError, match="Unexpected data.balancing.downsampling keys"
        ):
            validate_balancing_section(
                {"downsampling": {"enabled": True, "add_samples": 4}}
            )

    def test_target_ratio_bool_rejected(self):
        with pytest.raises(ValueError, match="target_ratio must be a positive"):
            validate_balancing_section(
                {"upsampling": {"enabled": True, "target_ratio": True}}
            )

    def test_target_ratio_out_of_range_rejected(self):
        with pytest.raises(ValueError, match="target_ratio must be a positive"):
            validate_balancing_section(
                {"downsampling": {"enabled": True, "target_ratio": 1.5}}
            )

    def test_enabled_must_be_bool(self):
        with pytest.raises(ValueError, match="enabled must be a boolean"):
            validate_balancing_section(
                {"downsampling": {"enabled": "yes", "target_ratio": 1.0}}
            )

    def test_manual_weights_length_must_match_num_classes(self):
        # The dataloader maps manual_weights by position, so a list shorter than
        # num_classes would KeyError at train time on an unweighted class.
        with pytest.raises(ValueError, match="one weight per class"):
            validate_balancing_section(
                {
                    "weighted_sampler": {
                        "enabled": True,
                        "method": "manual",
                        "manual_weights": [1.0, 3.0],
                    }
                },
                num_classes=7,
            )

    def test_manual_weights_length_ok_when_matching(self):
        validate_balancing_section(
            {
                "weighted_sampler": {
                    "enabled": True,
                    "method": "manual",
                    "manual_weights": [1.0, 3.0, 2.0],
                }
            },
            num_classes=3,
        )

    def test_manual_weights_length_unchecked_without_num_classes(self):
        # Without num_classes the length check is skipped (preserves the
        # standalone-validation behavior used elsewhere).
        validate_balancing_section(
            {
                "weighted_sampler": {
                    "enabled": True,
                    "method": "manual",
                    "manual_weights": [1.0, 3.0],
                }
            }
        )

    def test_manual_weights_length_rejected_via_full_config(self):
        config = get_v2_default_config()
        config["model"]["architecture"]["num_classes"] = 3
        config["data"]["balancing"] = {
            "weighted_sampler": {
                "enabled": True,
                "method": "manual",
                "manual_weights": [1.0, 2.0],  # only 2 weights for 3 classes
            },
            "downsampling": {"enabled": False},
            "upsampling": {"enabled": False},
        }
        with pytest.raises(ValueError, match="one weight per class"):
            validate_config(config)


@pytest.mark.unit
class TestValidatePositiveClass:
    """Test validation of the data.positive_class index."""

    def test_valid_index_passes(self):
        validate_positive_class(0, num_classes=7)
        validate_positive_class(6, num_classes=7)

    def test_out_of_range_rejected(self):
        with pytest.raises(ValueError, match="positive_class must be an integer"):
            validate_positive_class(7, num_classes=7)
        with pytest.raises(ValueError, match="positive_class must be an integer"):
            validate_positive_class(-1, num_classes=7)

    def test_bool_rejected(self):
        with pytest.raises(ValueError, match="positive_class must be an integer"):
            validate_positive_class(True, num_classes=7)

    def test_non_int_rejected(self):
        with pytest.raises(ValueError, match="positive_class must be an integer"):
            validate_positive_class(1.0, num_classes=7)

    def test_validated_via_full_config(self):
        config = get_v2_default_config()
        config["model"]["architecture"]["num_classes"] = 3
        config["data"]["positive_class"] = 5  # out of range
        with pytest.raises(ValueError, match="positive_class must be an integer"):
            validate_config(config)


@pytest.mark.unit
class TestValidateContrastClass:
    """Test validation of the data.contrast_class index."""

    def test_valid_index_passes(self):
        validate_contrast_class(0, num_classes=7)
        validate_contrast_class(5, num_classes=7)

    def test_out_of_range_rejected(self):
        with pytest.raises(ValueError, match="contrast_class must be an integer"):
            validate_contrast_class(7, num_classes=7)
        with pytest.raises(ValueError, match="contrast_class must be an integer"):
            validate_contrast_class(-1, num_classes=7)

    def test_bool_rejected(self):
        with pytest.raises(ValueError, match="contrast_class must be an integer"):
            validate_contrast_class(True, num_classes=7)

    def test_validated_via_full_config(self):
        config = get_v2_default_config()
        config["model"]["architecture"]["num_classes"] = 3
        config["data"]["contrast_class"] = 5  # out of range
        with pytest.raises(ValueError, match="contrast_class must be an integer"):
            validate_config(config)

    def test_contrast_class_name_must_be_string(self):
        config = get_v2_default_config()
        config["model"]["architecture"]["num_classes"] = 3
        config["data"]["contrast_class_name"] = 123
        with pytest.raises(
            ValueError, match="contrast_class_name must be a non-empty string"
        ):
            validate_config(config)

    @pytest.mark.parametrize("bad", ["", "   ", "\t"])
    def test_contrast_class_name_rejects_empty(self, bad):
        config = get_v2_default_config()
        config["model"]["architecture"]["num_classes"] = 3
        config["data"]["contrast_class_name"] = bad
        with pytest.raises(
            ValueError, match="contrast_class_name must be a non-empty string"
        ):
            validate_config(config)
