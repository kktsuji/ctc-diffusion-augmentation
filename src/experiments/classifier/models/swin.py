"""Swin Transformer Classifier Model

This module provides a Swin-T classifier for transfer learning, built on
torchvision's ``swin_t`` (hierarchical Vision Transformer, ImageNet-1k weights).
The torchvision ``features`` sequence is exposed as named stages so that the
same depth ladder as ResNet (head only, last stage, last two stages, all layers)
can be expressed with ``trainable_layers`` patterns:

    patch_embed   features[0]  patch partition + linear embedding
    stage1        features[1]
    merge2        features[2]  patch merging before stage 2
    stage2        features[3]
    merge3        features[4]
    stage3        features[5]
    merge4        features[6]
    stage4        features[7]
    norm          final LayerNorm
    fc            classification head (replaces torchvision's ``head``)

The head is named ``fc`` as in the other classifiers, so checkpoint loading that
skips the head (``fc.*``) works the same way.
"""

import fnmatch
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torchvision.models import Swin_T_Weights, swin_t

from src.experiments.classifier.losses import build_loss

# Named stages in forward order (torchvision swin_t ``features`` indices 0..7).
STAGE_NAMES = [
    "patch_embed",
    "stage1",
    "merge2",
    "stage2",
    "merge3",
    "stage3",
    "merge4",
    "stage4",
]


class SwinClassifier(nn.Module):
    """Swin-T classifier with transfer learning support.

    Args:
        num_classes: Number of output classes
        variant: Swin variant (only 'swin_t')
        pretrained: Load ImageNet-1k weights (torchvision ``IMAGENET1K_V1``)
        freeze_backbone: Freeze every layer except the classification head
        trainable_layers: Layer name patterns to unfreeze (Unix wildcards),
            matched against STAGE_NAMES, ``norm`` and ``fc``; e.g.
            ``["merge4", "stage4", "norm"]`` for the last stage
        dropout: Dropout probability before the classification head
        loss_config: ``model.loss`` section (cross_entropy when None)
        class_counts: Per-class training counts (class_balanced loss)

    Stochastic depth (torchvision default for swin_t: linear from 0 to 0.2 over
    the 12 blocks, train mode only) is kept in the blocks that are trained and
    switched off (p = 0) in the frozen ones, so a frozen backbone is a
    deterministic feature extractor and the head sees the same features in
    training as in evaluation.
    """

    VALID_VARIANTS = ["swin_t"]

    def __init__(
        self,
        num_classes: int,
        variant: str = "swin_t",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        trainable_layers: Optional[List[str]] = None,
        dropout: float = 0.0,
        loss_config: Optional[Dict[str, Any]] = None,
        class_counts: Optional[List[int]] = None,
    ):
        super().__init__()

        if variant not in self.VALID_VARIANTS:
            raise ValueError(
                f"Unsupported Swin variant: {variant}. "
                f"Supported variants: {self.VALID_VARIANTS}"
            )

        self.num_classes = num_classes
        self.variant = variant
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        self.trainable_layers = trainable_layers
        self.dropout = dropout

        weights = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        swin = swin_t(weights=weights)
        features = swin.features
        if len(features) != len(STAGE_NAMES):
            raise RuntimeError(
                f"Unexpected swin_t layout: {len(features)} feature blocks"
            )
        for name, block in zip(STAGE_NAMES, features):
            setattr(self, name, block)
        self.norm = swin.norm
        self.permute = swin.permute
        self.avgpool = swin.avgpool
        self._feature_dim = swin.head.in_features

        self.dropout_layer = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(self._feature_dim, num_classes)

        if self.freeze_backbone:
            self._freeze_backbone_layers()
        if self.trainable_layers is not None:
            self.set_trainable_layers(self.trainable_layers)
        self._disable_stochastic_depth_in_frozen_blocks()

        self._loss_fn = build_loss(
            loss_config or {"type": "cross_entropy"}, class_counts, num_classes
        )

    def _freeze_backbone_layers(self):
        """Freeze every parameter except the classification head."""
        for param in self.parameters():
            param.requires_grad = False
        for param in self.fc.parameters():
            param.requires_grad = True

    def set_trainable_layers(self, layer_patterns: List[str]):
        """Unfreeze the named layers matching any of the patterns.

        Names: patch_embed, stage1, merge2, stage2, merge3, stage3, merge4,
        stage4, norm, fc. A pattern that matches no name is an error, so a typo
        cannot silently leave the backbone frozen.
        """
        layer_names = STAGE_NAMES + ["norm", "fc"]
        matched: List[str] = []
        for pattern in layer_patterns:
            hits = [n for n in layer_names if fnmatch.fnmatch(n, pattern)]
            if not hits:
                raise ValueError(
                    f"trainable_layers pattern {pattern!r} matches no Swin layer. "
                    f"Layers: {layer_names}"
                )
            matched.extend(hits)
        for name in dict.fromkeys(matched):
            for param in getattr(self, name).parameters():
                param.requires_grad = True
        self._disable_stochastic_depth_in_frozen_blocks()

    def _disable_stochastic_depth_in_frozen_blocks(self):
        """Set stochastic depth to 0 in every block without a trainable parameter.

        Blocks that are trained keep torchvision's rate. A block's rate is only
        ever lowered here, so unfreezing a block later does not restore it.
        """
        for module in self.modules():
            depth = getattr(module, "stochastic_depth", None)
            if depth is None:
                continue
            if not any(p.requires_grad for p in module.parameters()):
                depth.p = 0.0

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled 768-dimensional features (before the classification head)."""
        for name in STAGE_NAMES:
            x = getattr(self, name)(x)
        x = self.norm(x)
        x = self.permute(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits of shape [batch_size, num_classes]."""
        x = self.extract_features(x)
        x = self.dropout_layer(x)
        return self.fc(x)

    def compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Compute the configured classification loss (see losses.build_loss)."""
        return self._loss_fn(predictions, targets, reduction=reduction)

    def get_trainable_parameters(self):
        """Iterator over the parameters with requires_grad=True."""
        return filter(lambda p: p.requires_grad, self.parameters())
