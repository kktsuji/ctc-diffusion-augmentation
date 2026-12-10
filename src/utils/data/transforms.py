"""
Data transformation utilities for image preprocessing and augmentation.

This module provides common transforms and normalization utilities
for training generative models and classifiers.
"""

from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torchvision import transforms

# Common normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]


def get_normalization_transform(
    dataset: str = "imagenet",
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> transforms.Normalize:
    """
    Get normalization transform for a specific dataset.

    Args:
        dataset: Dataset name ('imagenet', 'cifar10', or 'custom')
        mean: Custom mean values (required if dataset='custom')
        std: Custom std values (required if dataset='custom')

    Returns:
        torchvision.transforms.Normalize transform

    Raises:
        ValueError: If dataset is 'custom' but mean/std not provided
    """
    if dataset.lower() == "imagenet":
        return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    elif dataset.lower() == "cifar10":
        return transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD)
    elif dataset.lower() == "custom":
        if mean is None or std is None:
            raise ValueError("Custom normalization requires mean and std parameters")
        return transforms.Normalize(mean=mean, std=std)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def get_denormalization_transform(
    dataset: str = "imagenet",
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> transforms.Normalize:
    """
    Get denormalization transform to reverse normalization.

    Args:
        dataset: Dataset name ('imagenet', 'cifar10', or 'custom')
        mean: Custom mean values (required if dataset='custom')
        std: Custom std values (required if dataset='custom')

    Returns:
        torchvision.transforms.Normalize transform that reverses normalization
    """
    if dataset.lower() == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif dataset.lower() == "cifar10":
        mean, std = CIFAR10_MEAN, CIFAR10_STD
    elif dataset.lower() == "custom":
        if mean is None or std is None:
            raise ValueError("Custom denormalization requires mean and std parameters")
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Denormalization: x_original = x_normalized * std + mean
    # Using Normalize(mean, std): output = (input - mean) / std
    # To reverse: use Normalize(-mean/std, 1/std)
    inv_mean = [-m / s for m, s in zip(mean, std)]
    inv_std = [1.0 / s for s in std]
    return transforms.Normalize(mean=inv_mean, std=inv_std)


def get_base_transforms(
    image_size: int = 256,
    crop_size: int = 224,
    resize_mode: str = "resize_crop",
) -> transforms.Compose:
    """
    Get basic transforms for inference/validation.

    Args:
        image_size: Size to resize the image to
        crop_size: Size to center crop (if using resize_crop mode)
        resize_mode: 'resize' (just resize) or 'resize_crop' (resize then center crop)

    Returns:
        Composed transforms
    """
    transform_list = []

    if resize_mode == "resize":
        transform_list.append(transforms.Resize((crop_size, crop_size)))
    elif resize_mode == "resize_crop":
        transform_list.extend(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(crop_size),
            ]
        )
    else:
        raise ValueError(f"Unknown resize_mode: {resize_mode}")

    transform_list.append(transforms.ToTensor())

    return transforms.Compose(transform_list)


class RandomRotation90:
    """Rotate by a random multiple of 90 degrees (0, 90, 180 or 270).

    Exact for any image (no interpolation, no filled corners), unlike
    ``RandomRotation``. The multiple is drawn with ``torch.randint`` so it
    follows the torch seed. Accepts PIL images and ``[..., H, W]`` tensors.
    """

    _PIL_OPS = {
        1: Image.Transpose.ROTATE_90,
        2: Image.Transpose.ROTATE_180,
        3: Image.Transpose.ROTATE_270,
    }

    def __call__(self, img):
        k = int(torch.randint(0, 4, (1,)).item())
        if k == 0:
            return img
        if isinstance(img, torch.Tensor):
            return torch.rot90(img, k, dims=(-2, -1))
        return img.transpose(self._PIL_OPS[k])

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


# Strengths used by get_train_transforms when color_jitter is enabled without
# explicit values (the historical fixed setting).
DEFAULT_COLOR_JITTER = {
    "brightness": 0.2,
    "contrast": 0.2,
    "saturation": 0.2,
    "hue": 0.1,
}


def get_train_transforms(
    image_size: int = 256,
    crop_size: int = 224,
    horizontal_flip: bool = True,
    color_jitter: bool = False,
    rotation_degrees: int = 0,
    normalize: Optional[str] = None,
    vertical_flip: bool = False,
    rotate90: bool = False,
    color_jitter_params: Optional[Dict[str, float]] = None,
) -> transforms.Compose:
    """
    Get augmentation transforms for training.

    Order: resize, random crop, horizontal flip, vertical flip, 90-degree
    rotation, free rotation, color jitter, to tensor, normalize. Disabled
    options add no transform (and draw no random number), so leaving a new
    option off keeps the transforms of existing configs unchanged.

    Args:
        image_size: Size to resize the image to
        crop_size: Size for random crop
        horizontal_flip: Whether to apply random horizontal flip
        color_jitter: Whether to apply color jittering
        rotation_degrees: Max rotation degrees (0 = no rotation)
        normalize: Dataset name for normalization ('imagenet', 'cifar10', or None)
        vertical_flip: Whether to apply random vertical flip
        rotate90: Whether to rotate by a random multiple of 90 degrees
        color_jitter_params: brightness / contrast / saturation / hue for the
            color jitter (DEFAULT_COLOR_JITTER when None)

    Returns:
        Composed transforms
    """
    transform_list = [
        transforms.Resize(image_size),
        transforms.RandomCrop(crop_size),
    ]

    if horizontal_flip:
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))

    if vertical_flip:
        transform_list.append(transforms.RandomVerticalFlip(p=0.5))

    if rotate90:
        transform_list.append(RandomRotation90())

    if rotation_degrees > 0:
        transform_list.append(transforms.RandomRotation(degrees=rotation_degrees))

    if color_jitter:
        params = (
            DEFAULT_COLOR_JITTER if color_jitter_params is None else color_jitter_params
        )
        transform_list.append(
            transforms.ColorJitter(
                brightness=params["brightness"],
                contrast=params["contrast"],
                saturation=params["saturation"],
                hue=params["hue"],
            )
        )

    transform_list.append(transforms.ToTensor())

    if normalize:
        transform_list.append(get_normalization_transform(normalize))

    return transforms.Compose(transform_list)


def get_val_transforms(
    image_size: int = 256,
    crop_size: int = 224,
    normalize: Optional[str] = None,
) -> transforms.Compose:
    """
    Get transforms for validation/testing.

    Args:
        image_size: Size to resize the image to
        crop_size: Size to center crop
        normalize: Dataset name for normalization ('imagenet', 'cifar10', or None)

    Returns:
        Composed transforms
    """
    transform_list = [
        transforms.Resize(image_size),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
    ]

    if normalize:
        transform_list.append(get_normalization_transform(normalize))

    return transforms.Compose(transform_list)


def get_diffusion_transforms(
    image_size: int = 64,
    horizontal_flip: bool = True,
    rotation_degrees: int = 0,
    color_jitter: bool = False,
    color_jitter_strength: float = 0.1,
    vertical_flip: bool = False,
    rotate90: bool = False,
) -> transforms.Compose:
    """
    Get transforms for diffusion model training.

    Normalizes to [-1, 1] range to match the diffusion process.

    Order: resize, center crop, horizontal flip, vertical flip, rotation by a random
    multiple of 90 degrees, free rotation, color jitter, to tensor, normalize. Disabled
    options add no transform, so the defaults give the same transforms (and random
    draws) as before ``vertical_flip`` and ``rotate90`` existed. Vertical flip and
    90-degree rotation are exact (no interpolation, no fill), unlike ``rotation_degrees``,
    whose rotated corners are filled with black.

    Args:
        image_size: Size to resize images to (typically 64, 128, or 256)
        horizontal_flip: Whether to apply random horizontal flip
        rotation_degrees: Max rotation degrees (0 = no rotation)
        color_jitter: Whether to apply color jittering
        color_jitter_strength: Brightness/contrast jitter strength
        vertical_flip: Whether to apply random vertical flip
        rotate90: Whether to rotate by a random multiple of 90 degrees

    Returns:
        Composed transforms
    """
    transform_list = [
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
    ]

    if horizontal_flip:
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))

    if vertical_flip:
        transform_list.append(transforms.RandomVerticalFlip(p=0.5))

    if rotate90:
        transform_list.append(RandomRotation90())

    if rotation_degrees > 0:
        transform_list.append(transforms.RandomRotation(rotation_degrees))

    if color_jitter:
        transform_list.append(
            transforms.ColorJitter(
                brightness=color_jitter_strength,
                contrast=color_jitter_strength,
            )
        )

    transform_list.append(transforms.ToTensor())
    transform_list.append(
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    )

    return transforms.Compose(transform_list)


def get_diffusion_val_transforms(
    image_size: int = 64,
) -> transforms.Compose:
    """
    Get transforms for diffusion model validation.

    Deterministic transforms (no augmentation) with [-1, 1] normalization.

    Args:
        image_size: Size to resize images to

    Returns:
        Composed transforms
    """
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def get_gan_transforms(
    image_size: int = 64,
    horizontal_flip: bool = True,
    normalize_range: Tuple[float, float] = (-1.0, 1.0),
) -> transforms.Compose:
    """
    Get transforms for GAN training.

    GANs typically normalize to [-1, 1] range to match tanh activation.

    Args:
        image_size: Size to resize images to
        horizontal_flip: Whether to apply random horizontal flip
        normalize_range: Target range for normalization (default: (-1, 1))

    Returns:
        Composed transforms
    """
    transform_list = [
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
    ]

    if horizontal_flip:
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))

    transform_list.append(transforms.ToTensor())

    # Normalize to target range
    if normalize_range == (-1.0, 1.0):
        # Transform from [0, 1] to [-1, 1]
        transform_list.append(
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        )

    return transforms.Compose(transform_list)


def denormalize_image(
    image: torch.Tensor,
    mean: List[float],
    std: List[float],
) -> torch.Tensor:
    """
    Denormalize a normalized image tensor.

    Args:
        image: Normalized image tensor (C, H, W) or (B, C, H, W)
        mean: Mean values used for normalization
        std: Std values used for normalization

    Returns:
        Denormalized image tensor
    """
    # Handle both (C, H, W) and (B, C, H, W) shapes
    if image.dim() == 3:
        c, h, w = image.shape
        mean_t = torch.tensor(mean, device=image.device, dtype=image.dtype).view(
            c, 1, 1
        )
        std_t = torch.tensor(std, device=image.device, dtype=image.dtype).view(c, 1, 1)
    elif image.dim() == 4:
        b, c, h, w = image.shape
        mean_t = torch.tensor(mean, device=image.device, dtype=image.dtype).view(
            1, c, 1, 1
        )
        std_t = torch.tensor(std, device=image.device, dtype=image.dtype).view(
            1, c, 1, 1
        )
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {image.dim()}D")

    return image * std_t + mean_t


def clamp_image(image: torch.Tensor) -> torch.Tensor:
    """
    Clamp image values to [0, 1] range.

    Args:
        image: Image tensor

    Returns:
        Clamped image tensor
    """
    return torch.clamp(image, 0.0, 1.0)
