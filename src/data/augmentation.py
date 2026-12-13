"""Lightweight, deterministic 3D data augmentations for microscopy patch pairs."""

from __future__ import annotations

import numpy as np


def augment_volume_pair(
    image: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator | None = None,
    flip_prob: float = 0.5,
    rot90_prob: float = 0.5,
    intensity_prob: float = 0.5,
    noise_std: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply spatial (flip, XY 90-deg rot) and intensity augmentations to a 3D pair."""
    if rng is None:
        rng = np.random.default_rng()

    img = image.astype(np.float32, copy=True)
    lbl = labels.copy()

    # Spatial flips along Z, Y, X
    for axis in (0, 1, 2):
        if rng.random() < flip_prob:
            img = np.flip(img, axis=axis)
            lbl = np.flip(lbl, axis=axis)

    # 90-degree rotations in the XY plane (preserves Z-anisotropy)
    if rng.random() < rot90_prob:
        k = int(rng.integers(1, 4))
        img = np.rot90(img, k=k, axes=(1, 2))
        lbl = np.rot90(lbl, k=k, axes=(1, 2))

    # Brightness/contrast jitter + mild Gaussian noise (image only)
    if rng.random() < intensity_prob:
        scale = float(rng.uniform(0.85, 1.15))
        shift = float(rng.uniform(-0.05, 0.05))
        img = img * scale + shift
        if noise_std > 0.0:
            img = img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
        img = np.clip(img, 0.0, 1.0)

    return np.ascontiguousarray(img), np.ascontiguousarray(lbl)
