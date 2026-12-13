"""3D nuclear instance reconstruction from foreground, boundary, and gradient predictions."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import label as cc_label
from skimage.morphology import remove_small_objects
from skimage.segmentation import watershed


def _filter_small_instances(labels: np.ndarray, min_voxels: int) -> np.ndarray:
    """Remove tiny spurious instances and relabel sequentially 1..N."""
    if min_voxels <= 1:
        relabeled, _ = ndi.label(labels > 0) if labels.max() == 0 else (labels, 0)
        return relabeled.astype(np.int32)
    try:
        cleaned = remove_small_objects(labels.astype(np.int32), max_size=min_voxels - 1)
    except TypeError:
        cleaned = remove_small_objects(labels.astype(np.int32), min_size=min_voxels)
    unique_ids = np.unique(cleaned)
    out = np.zeros_like(cleaned, dtype=np.int32)
    new_id = 1
    for uid in unique_ids:
        if uid == 0:
            continue
        out[cleaned == uid] = new_id
        new_id += 1
    return out


def distance_watershed_3d(
    foreground_prob: np.ndarray,
    fg_threshold: float = 0.5,
    min_distance: int = 5,
    min_instance_voxels: int = 20,
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Method A: Distance transform + peak-marker-controlled 3D watershed."""
    mask = foreground_prob >= fg_threshold
    if not np.any(mask):
        return np.zeros(foreground_prob.shape, dtype=np.int32)

    distance = ndi.distance_transform_edt(mask, sampling=spacing_zyx)
    coords = peak_local_max(
        distance,
        min_distance=min_distance,
        labels=mask.astype(np.int32),
        exclude_border=False,
    )
    markers = np.zeros(foreground_prob.shape, dtype=np.int32)
    if len(coords) > 0:
        for idx, (z, y, x) in enumerate(coords, start=1):
            markers[z, y, x] = idx
    else:
        markers = cc_label(mask, connectivity=1)

    labels = watershed(-distance, markers=markers, mask=mask)
    return _filter_small_instances(labels, min_instance_voxels)


def boundary_aware_watershed_3d(
    foreground_prob: np.ndarray,
    boundary_prob: np.ndarray,
    fg_threshold: float = 0.5,
    boundary_threshold: float = 0.55,
    boundary_weight: float = 2.0,
    min_distance: int = 5,
    min_instance_voxels: int = 20,
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Method B: Boundary-aware 3D watershed using foreground and boundary predictions."""
    mask = foreground_prob >= fg_threshold
    if not np.any(mask):
        return np.zeros(foreground_prob.shape, dtype=np.int32)

    # Interior cores (foreground minus high-confidence boundaries)
    cores = mask & (boundary_prob < boundary_threshold)
    distance = ndi.distance_transform_edt(mask, sampling=spacing_zyx)
    dist_norm = distance / (float(distance.max()) + 1e-6)

    # Combine boundary-separated cores with distance peaks inside cores
    core_dist = ndi.distance_transform_edt(cores, sampling=spacing_zyx)
    coords = peak_local_max(
        core_dist if np.any(cores) else distance,
        min_distance=min_distance,
        labels=(cores if np.any(cores) else mask).astype(np.int32),
        exclude_border=False,
    )
    markers = np.zeros(foreground_prob.shape, dtype=np.int32)
    if len(coords) > 0:
        for idx, (z, y, x) in enumerate(coords, start=1):
            markers[z, y, x] = idx
    else:
        markers = cc_label(cores if np.any(cores) else mask, connectivity=1)

    energy = boundary_weight * boundary_prob - dist_norm
    labels = watershed(energy, markers=markers, mask=mask)
    return _filter_small_instances(labels, min_instance_voxels)


def gradient_flow_grouping_3d(
    foreground_prob: np.ndarray,
    gradient_field: np.ndarray,
    fg_threshold: float = 0.5,
    n_iter: int = 40,
    step_size: float = 0.5,
    min_instance_voxels: int = 20,
) -> np.ndarray:
    """Method C: Lightweight 3D gradient-descent voxel grouping (inspired by NucVerse3D)."""
    if gradient_field.shape[0] != 3 or gradient_field.shape[1:] != foreground_prob.shape:
        raise ValueError(
            f"Expected gradient_field shape (3, {foreground_prob.shape}), got {gradient_field.shape}"
        )

    mask = foreground_prob >= fg_threshold
    fg_coords = np.argwhere(mask)
    if fg_coords.shape[0] == 0:
        return np.zeros(foreground_prob.shape, dtype=np.int32)

    pos = fg_coords.astype(np.float32)
    shape_arr = np.array(foreground_prob.shape, dtype=np.float32) - 1.0

    for _ in range(n_iter):
        idx = np.clip(np.round(pos).astype(np.int32), [0, 0, 0], shape_arr.astype(np.int32))
        dz = gradient_field[0, idx[:, 0], idx[:, 1], idx[:, 2]]
        dy = gradient_field[1, idx[:, 0], idx[:, 1], idx[:, 2]]
        dx = gradient_field[2, idx[:, 0], idx[:, 1], idx[:, 2]]
        pos[:, 0] = np.clip(pos[:, 0] + step_size * dz, 0.0, shape_arr[0])
        pos[:, 1] = np.clip(pos[:, 1] + step_size * dy, 0.0, shape_arr[1])
        pos[:, 2] = np.clip(pos[:, 2] + step_size * dx, 0.0, shape_arr[2])

    # Cluster converged endpoints on a discrete occupancy grid
    endpoints = np.clip(np.round(pos).astype(np.int32), [0, 0, 0], shape_arr.astype(np.int32))
    sink_grid = np.zeros(foreground_prob.shape, dtype=bool)
    sink_grid[endpoints[:, 0], endpoints[:, 1], endpoints[:, 2]] = True
    sink_labels = cc_label(sink_grid, connectivity=3)

    out = np.zeros(foreground_prob.shape, dtype=np.int32)
    out[fg_coords[:, 0], fg_coords[:, 1], fg_coords[:, 2]] = sink_labels[
        endpoints[:, 0], endpoints[:, 1], endpoints[:, 2]
    ]
    return _filter_small_instances(out, min_instance_voxels)
