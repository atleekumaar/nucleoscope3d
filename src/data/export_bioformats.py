"""OME-TIFF and Fiji/ImageJ ROI export utilities preserving physical voxel spacing."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import tifffile


def export_ome_tiff(
    labels: np.ndarray,
    out_path: str | Path,
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Path:
    """Export a 3D uint16 instance label stack as OME-TIFF with PhysicalSizeZ/Y/X in µm."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = labels.astype(np.uint16, copy=False)
    tifffile.imwrite(
        dest,
        arr,
        ome=True,
        metadata={
            "axes": "ZYX",
            "PhysicalSizeZ": float(spacing_zyx[0]),
            "PhysicalSizeZUnit": "µm",
            "PhysicalSizeY": float(spacing_zyx[1]),
            "PhysicalSizeYUnit": "µm",
            "PhysicalSizeX": float(spacing_zyx[2]),
            "PhysicalSizeXUnit": "µm",
        },
    )
    return dest


def export_fiji_roi_csv(
    morphology: Sequence[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Export Fiji/ImageJ-compatible centroid & bounding-box ROI coordinates CSV."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Label_ID", "Z", "Y", "X", "Volume_um3", "Z0", "Y0", "X0", "Z1", "Y1", "X1"])
        for item in morphology:
            cz, cy, cx = item["centroid_zyx"]
            z0, y0, x0, z1, y1, x1 = item["bbox_zyx"]
            writer.writerow(
                [item["label_id"], cz, cy, cx, item["volume_um3"], z0, y0, x0, z1, y1, x1]
            )
    return dest
