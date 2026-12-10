"""Tests for the Swin-T classifier (CPU only, random init: no weight download).

Building swin_t takes about 0.3 s, over the unit-test budget, so every test that
builds a model is a component test; models are shared per module where the test
does not change them.
"""

import pytest
import torch

from src.experiments.classifier.models.swin import STAGE_NAMES, SwinClassifier

LAST_STAGE = ["merge4", "stage4", "norm"]


def _trainable(model: SwinClassifier) -> set:
    """Top-level layer names with at least one trainable parameter."""
    names = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            names.add(name.split(".")[0])
    return names


def _depth_rates(model: SwinClassifier) -> dict:
    """Stochastic depth rate per block, keyed by '<stage>.<block index>'."""
    rates = {}
    for stage in ("stage1", "stage2", "stage3", "stage4"):
        for index, block in enumerate(getattr(model, stage)):
            rates[f"{stage}.{index}"] = block.stochastic_depth.p
    return rates


@pytest.fixture(scope="module")
def frozen_model():
    return SwinClassifier(num_classes=2, pretrained=False, freeze_backbone=True)


@pytest.fixture(scope="module")
def last_stage_model():
    return SwinClassifier(
        num_classes=2,
        pretrained=False,
        freeze_backbone=True,
        trainable_layers=LAST_STAGE,
    )


@pytest.fixture(scope="module")
def full_model():
    return SwinClassifier(num_classes=2, pretrained=False, freeze_backbone=False)


@pytest.mark.component
class TestSwinInstantiation:
    def test_named_stages_cover_torchvision_features(self, frozen_model):
        for name in STAGE_NAMES:
            assert isinstance(getattr(frozen_model, name), torch.nn.Module)
        assert frozen_model.fc.in_features == 768
        assert frozen_model.fc.out_features == 2

    def test_invalid_variant(self):
        with pytest.raises(ValueError, match="Unsupported Swin variant"):
            SwinClassifier(num_classes=2, variant="swin_b", pretrained=False)

    def test_dropout_layer(self):
        model = SwinClassifier(num_classes=3, pretrained=False, dropout=0.3)
        assert isinstance(model.dropout_layer, torch.nn.Dropout)
        assert model.dropout_layer.p == 0.3

    def test_no_dropout_is_identity(self, frozen_model):
        assert isinstance(frozen_model.dropout_layer, torch.nn.Identity)


@pytest.mark.component
class TestSwinFreezing:
    def test_freeze_backbone_head_only(self, frozen_model):
        assert _trainable(frozen_model) == {"fc"}

    def test_unfrozen_all_trainable(self, full_model):
        assert all(p.requires_grad for p in full_model.parameters())

    def test_last_stage(self, last_stage_model):
        assert _trainable(last_stage_model) == {"merge4", "stage4", "norm", "fc"}

    def test_last_two_stages_with_wildcard(self):
        model = SwinClassifier(
            num_classes=2,
            pretrained=False,
            freeze_backbone=True,
            trainable_layers=["*3", "*4", "norm"],
        )
        assert _trainable(model) == {
            "merge3",
            "stage3",
            "merge4",
            "stage4",
            "norm",
            "fc",
        }

    def test_unknown_pattern_is_an_error(self):
        with pytest.raises(ValueError, match="matches no Swin layer"):
            SwinClassifier(
                num_classes=2,
                pretrained=False,
                freeze_backbone=True,
                trainable_layers=["layer4*"],
            )

    def test_get_trainable_parameters(self, frozen_model):
        params = list(frozen_model.get_trainable_parameters())
        assert len(params) == 2  # fc weight and bias


@pytest.mark.component
class TestSwinStochasticDepth:
    def test_full_model_keeps_torchvision_rates(self, full_model):
        rates = _depth_rates(full_model)
        assert len(rates) == 12
        assert rates["stage1.0"] == 0.0
        assert rates["stage4.1"] == pytest.approx(0.2)
        assert all(r > 0 for k, r in rates.items() if k != "stage1.0")

    def test_frozen_backbone_has_no_stochastic_depth(self, frozen_model):
        assert set(_depth_rates(frozen_model).values()) == {0.0}

    def test_only_trained_blocks_keep_stochastic_depth(self, last_stage_model):
        rates = _depth_rates(last_stage_model)
        for key, rate in rates.items():
            if key.startswith("stage4"):
                assert rate > 0
            else:
                assert rate == 0.0

    def test_frozen_backbone_is_deterministic_in_train_mode(self, frozen_model):
        frozen_model.train()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            torch.testing.assert_close(
                frozen_model.extract_features(x), frozen_model.extract_features(x)
            )
        frozen_model.eval()


@pytest.mark.component
class TestSwinForward:
    def test_forward_shape_and_gradient(self):
        model = SwinClassifier(
            num_classes=2,
            pretrained=False,
            freeze_backbone=True,
            trainable_layers=LAST_STAGE,
        )
        x = torch.randn(2, 3, 224, 224)
        logits = model(x)
        assert logits.shape == (2, 2)
        loss = model.compute_loss(logits, torch.tensor([0, 1]))
        loss.backward()
        params = dict(model.named_parameters())
        assert params["stage4.0.attn.qkv.weight"].grad is not None
        assert params["stage3.0.attn.qkv.weight"].grad is None

    def test_extract_features_shape(self, full_model):
        full_model.eval()
        with torch.no_grad():
            features = full_model.extract_features(torch.randn(1, 3, 224, 224))
        assert features.shape == (1, 768)

    def test_forward_matches_torchvision(self):
        """Same weights give the same logits as torchvision's swin_t."""
        from torchvision.models import swin_t

        torch.manual_seed(0)
        reference = swin_t(num_classes=2).eval()
        model = SwinClassifier(num_classes=2, pretrained=False).eval()
        state = {}
        for key, value in reference.state_dict().items():
            head, rest = key.split(".", 1)
            if head == "features":
                index, rest = rest.split(".", 1)
                state[f"{STAGE_NAMES[int(index)]}.{rest}"] = value
            elif head == "head":
                state[f"fc.{rest}"] = value
            else:
                state[key] = value
        model.load_state_dict(state)
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            torch.testing.assert_close(model(x), reference(x))
