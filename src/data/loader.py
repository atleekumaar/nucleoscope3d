"""3D TIFF volume loading, voxel spacing extraction, and leakage-free dataset splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np
import tifffile


@dataclass(frozen=True)
class VolumeData:
    """Container for a 3D microscopy volume and its physical voxel spacing."""

    array: np.ndarray
    spacing_zyx: tuple[float, float, float]
    path: Path | None = None


@dataclass(frozen=True)
class VolumePair:
    """Paired 3D image and instance-label volumes."""

    volume_id: str
    image: np.ndarray
    labels: np.ndarray
    spacing_zyx: tuple[float, float, float]


def _resolution_to_microns(res_tag: object, unit_value: int | None) -> float | None:
    """Convert a TIFF resolution rational tag to micrometers per pixel when possible."""
    if res_tag is None:
        return None
    try:
        num, den = res_tag
        if num == 0 or den == 0:
            return None
        pixels_per_unit = float(num) / float(den)
        if pixels_per_unit <= 0:
            return None
        # TIFF ResolutionUnit: 2 = inch, 3 = centimeter, 1/None = unspecified
        if unit_value == 3:
            return 10_000.0 / pixels_per_unit
        if unit_value == 2:
            return 25_400.0 / pixels_per_unit
        return 1.0 / pixels_per_unit
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _extract_ome_spacing(ome_xml: str | None) -> tuple[float, float, float] | None:
    """Parse PhysicalSizeZ/Y/X from OME-XML metadata if present."""
    if not ome_xml:
        return None
    try:
        root = ET.fromstring(ome_xml)
        for elem in root.iter():
            if elem.tag.endswith("Pixels"):
                sz = elem.attrib.get("PhysicalSizeZ")
                sy = elem.attrib.get("PhysicalSizeY")
                sx = elem.attrib.get("PhysicalSizeX")
                if sz and sy and sx:
                    return (float(sz), float(sy), float(sx))
    except ET.ParseError:
        return None
    return None


def extract_voxel_spacing(tif: tifffile.TiffFile) -> tuple[float, float, float]:
    """Extract (dz, dy, dx) voxel spacing from OME-XML, ImageJ, or TIFF tags."""
    ome_spacing = _extract_ome_spacing(tif.ome_metadata)
    if ome_spacing is not None:
        return ome_spacing

    dz = 1.0
    if tif.imagej_metadata and "spacing" in tif.imagej_metadata:
        try:
            dz = float(tif.imagej_metadata["spacing"])
        except (TypeError, ValueError):
            dz = 1.0

    page = tif.pages[0]
    tags = page.tags
    unit = tags["ResolutionUnit"].value if "ResolutionUnit" in tags else None
    dx = _resolution_to_microns(
        tags["XResolution"].value if "XResolution" in tags else None, unit
    )
    dy = _resolution_to_microns(
        tags["YResolution"].value if "YResolution" in tags else None, unit
    )

    return (
        dz if dz > 0 else 1.0,
        dy if dy is not None and dy > 0 else 1.0,
        dx if dx is not None and dx > 0 else 1.0,
    )


def _ensure_3d(array: np.ndarray) -> np.ndarray:
    """Normalize loaded TIFF array to (Z, Y, X) shape."""
    arr = np.squeeze(array)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D volume after squeeze, got shape {array.shape}")
    return arr


def load_volume(path: str | Path, is_label: bool = False) -> VolumeData:
    """Load a 3D TIFF volume and preserve its (dz, dy, dx) voxel spacing."""
    vol_path = Path(path)
    with tifffile.TiffFile(vol_path) as tif:
        spacing = extract_voxel_spacing(tif)
        raw = tif.asarray()

    arr = _ensure_3d(raw)
    if is_label:
        if not np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.int32)
    else:
        arr = arr.astype(np.float32, copy=False)

    return VolumeData(array=arr, spacing_zyx=spacing, path=vol_path)


def load_volume_pair(
    image_path: str | Path,
    label_path: str | Path,
    volume_id: str | None = None,
) -> VolumePair:
    """Load a paired 3D microscopy image and instance-label volume."""
    img = load_volume(image_path, is_label=False)
    lbl = load_volume(label_path, is_label=True)
    if img.array.shape != lbl.array.shape:
        raise ValueError(
            f"Shape mismatch between image {img.array.shape} and labels {lbl.array.shape}"
        )
    vid = volume_id or Path(image_path).stem
    return VolumePair(
        volume_id=vid,
        image=img.array,
        labels=lbl.array,
        spacing_zyx=img.spacing_zyx,
    )


def split_volume_paths(
    pairs: Sequence[tuple[Path, Path]],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """Deterministically split volume pairs at the volume level to prevent patch leakage."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if len(pairs) < 2:
        raise ValueError("Need at least 2 volumes to create a train/validation split")

    sorted_pairs = sorted(pairs, key=lambda p: p[0].name)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(sorted_pairs))

    n_val = max(1, int(round(len(sorted_pairs) * val_fraction)))
    n_val = min(n_val, len(sorted_pairs) - 1)

    val_idx = set(indices[:n_val].tolist())
    train_split = [pair for i, pair in enumerate(sorted_pairs) if i not in val_idx]
    val_split = [pair for i, pair in enumerate(sorted_pairs) if i in val_idx]
    return train_split, val_split
