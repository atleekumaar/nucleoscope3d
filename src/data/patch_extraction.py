"""Overlapping 3D patch extraction with boundary padding and foreground filtering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PatchRecord:
    """A 3D patch extracted from a volume along with its origin coordinates."""

    volume_id: str
    origin_zyx: tuple[int, int, int]
    image: np.ndarray
    labels: np.ndarray | None = None


def _compute_axis_starts(length: int, patch_len: int, stride: int) -> list[int]:
    """Compute start indices along one axis ensuring full coverage up to length."""
    if length <= patch_len:
        return [0]
    starts = list(range(0, length - patch_len + 1, stride))
    last = length - patch_len
    if starts[-1] != last:
        starts.append(last)
    return starts


def _pad_to_min_shape(
    volume: np.ndarray,
    min_shape: tuple[int, int, int],
    mode: str = "constant",
) -> np.ndarray:
    """Pad a 3D volume if any dimension is smaller than min_shape."""
    pad_width = []
    for cur, target in zip(volume.shape, min_shape):
        deficit = max(0, target - cur)
        pad_width.append((0, deficit))
    if all(p == (0, 0) for p in pad_width):
        return volume
    return np.pad(volume, pad_width, mode=mode)


def extract_overlapping_patches(
    image: np.ndarray,
    labels: np.ndarray | None = None,
    patch_size: tuple[int, int, int] = (16, 96, 96),
    stride: tuple[int, int, int] = (12, 64, 64),
    volume_id: str = "volume",
    min_foreground_fraction: float = 0.0,
) -> list[PatchRecord]:
    """Extract overlapping 3D patches from image (and optional labels) volumes."""
    if image.ndim != 3:
        raise ValueError(f"Expected 3D image volume, got shape {image.shape}")
    if labels is not None and labels.shape != image.shape:
        raise ValueError(f"Label shape {labels.shape} != image shape {image.shape}")

    img_padded = _pad_to_min_shape(image, patch_size, mode="reflect")
    lbl_padded = (
        _pad_to_min_shape(labels, patch_size, mode="constant")
        if labels is not None
        else None
    )

    pz, py, px = patch_size
    sz, sy, sx = stride
    z_starts = _compute_axis_starts(img_padded.shape[0], pz, sz)
    y_starts = _compute_axis_starts(img_padded.shape[1], py, sy)
    x_starts = _compute_axis_starts(img_padded.shape[2], px, sx)

    patches: list[PatchRecord] = []
    for z in z_starts:
        for y in y_starts:
            for x in x_starts:
                img_patch = img_padded[z : z + pz, y : y + py, x : x + px]
                lbl_patch = (
                    lbl_padded[z : z + pz, y : y + py, x : x + px]
                    if lbl_padded is not None
                    else None
                )
                if lbl_patch is not None and min_foreground_fraction > 0.0:
                    fg_frac = float(np.mean(lbl_patch > 0))
                    if fg_frac < min_foreground_fraction:
                        continue
                patches.append(
                    PatchRecord(
                        volume_id=volume_id,
                        origin_zyx=(z, y, x),
                        image=img_patch.copy(),
                        labels=lbl_patch.copy() if lbl_patch is not None else None,
                    )
                )
    return patches
