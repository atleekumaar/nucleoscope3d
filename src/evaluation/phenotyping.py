"""Biological phenotyping: interphase vs condensed/mitotic state and N/C volume ratio."""

from __future__ import annotations

from typing import Any

import numpy as np
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.segmentation import watershed


def classify_nuclear_phenotypes(
    labels: np.ndarray,
    nuclei_image: np.ndarray,
    membrane_image: np.ndarray | None = None,
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> list[dict[str, Any]]:
    """Classify interphase vs. mitotic/condensed nuclei and compute N/C ratio if membrane channel exists."""
    voxel_vol = float(spacing_zyx[0] * spacing_zyx[1] * spacing_zyx[2])

    # Estimate per-cell territory using membrane channel if provided (e.g., cells3d)
    cell_labels: np.ndarray | None = None
    if membrane_image is not None and np.any(labels > 0):
        mem_th = threshold_otsu(membrane_image)
        cell_mask = (membrane_image >= mem_th * 0.5) | (labels > 0)
        cell_labels = watershed(membrane_image, markers=labels.astype(np.int32), mask=cell_mask)

    props = regionprops(labels.astype(np.int32), intensity_image=nuclei_image.astype(np.float32))
    if not props:
        return []

    volumes = np.array([p.area * voxel_vol for p in props], dtype=np.float32)
    median_vol = float(np.median(volumes)) if len(volumes) > 0 else 1.0

    results: list[dict[str, Any]] = []
    for p in props:
        lid = int(p.label)
        vol_um3 = float(p.area * voxel_vol)
        vox_vals = nuclei_image[labels == lid]
        int_mean = float(np.mean(vox_vals))
        int_std = float(np.std(vox_vals))
        condensation = int_std / (int_mean + 1e-6)

        # Mitotic/condensed nuclei are typically smaller/more compact with higher chromatin variance
        is_condensed = (vol_um3 < 0.78 * median_vol and float(p.solidity) > 0.86) or (
            condensation > 0.32 and float(p.solidity) > 0.85
        )
        state = "mitotic_condensed" if is_condensed else "interphase"

        nc_ratio: float | None = None
        if cell_labels is not None:
            cell_vox = int((cell_labels == lid).sum())
            if cell_vox > 0:
                nc_ratio = round(float(p.area) / float(cell_vox), 3)

        results.append(
            {
                "label_id": lid,
                "volume_um3": round(vol_um3, 2),
                "solidity": round(float(p.solidity), 4),
                "intensity_mean": round(int_mean, 4),
                "intensity_std": round(int_std, 4),
                "condensation_index": round(condensation, 4),
                "cell_cycle_state": state,
                "nc_ratio": nc_ratio,
            }
        )
    return results
