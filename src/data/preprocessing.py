"""Intensity normalization, anisotropic resampling, target derivation, and slice previews."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries


def normalize_intensity(
    volume: np.ndarray,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.8,
) -> np.ndarray:
    """Clip microscopy intensities by percentiles and rescale to [0.0, 1.0] float32."""
    vol = volume.astype(np.float32, copy=False)
    low = float(np.percentile(vol, lower_percentile))
    high = float(np.percentile(vol, upper_percentile))
    if high <= low:
        return np.zeros_like(vol, dtype=np.float32)
    clipped = np.clip(vol, low, high)
    return ((clipped - low) / (high - low)).astype(np.float32)


def resample_anisotropic_volume(
    volume: np.ndarray,
    current_spacing_zyx: tuple[float, float, float],
    target_spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    is_label: bool = False,
) -> np.ndarray:
    """Resample a 3D volume to target voxel spacing, preserving integer IDs for labels."""
    zoom_factors = tuple(
        cur / tgt for cur, tgt in zip(current_spacing_zyx, target_spacing_zyx)
    )
    if all(np.isclose(z, 1.0, atol=1e-3) for z in zoom_factors):
        return volume.copy()

    order = 0 if is_label else 1
    resampled = ndi.zoom(volume, zoom=zoom_factors, order=order, mode="nearest")
    if is_label:
        return resampled.astype(volume.dtype, copy=False)
    return resampled.astype(np.float32, copy=False)


def extract_instance_boundaries(
    labels: np.ndarray,
    mode: str = "inner",
    connectivity: int = 1,
) -> np.ndarray:
    """Compute binary 3D nuclear boundary map from an integer instance label volume."""
    if labels.ndim != 3:
        raise ValueError(f"Expected 3D label volume, got shape {labels.shape}")
    boundaries = find_boundaries(labels, connectivity=connectivity, mode=mode)
    return boundaries.astype(np.float32)


def generate_orthogonal_previews(
    image: np.ndarray,
    labels: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extract mid-plane XY, XZ, and YZ 2D slices for lightweight visualization previews."""
    z_mid, y_mid, x_mid = (s // 2 for s in image.shape)
    previews: dict[str, np.ndarray] = {
        "xy_image": image[z_mid, :, :],
        "xz_image": image[:, y_mid, :],
        "yz_image": image[:, :, x_mid],
    }
    if labels is not None:
        previews["xy_labels"] = labels[z_mid, :, :]
        previews["xz_labels"] = labels[:, y_mid, :]
        previews["yz_labels"] = labels[:, :, x_mid]
    return previews
