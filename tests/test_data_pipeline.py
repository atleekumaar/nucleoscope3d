"""Unit tests for Phase 1 data pipeline (loading, preprocessing, patching, augmentation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from src.data import (
    augment_volume_pair,
    extract_instance_boundaries,
    extract_overlapping_patches,
    generate_orthogonal_previews,
    load_volume_pair,
    normalize_intensity,
    resample_anisotropic_volume,
    split_volume_paths,
)


def _make_synthetic_nuclei_volume(shape: tuple[int, int, int] = (24, 128, 128)) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic 3D fluorescence-like volume with two touching ellipsoidal nuclei."""
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    n1 = ((zz - 10) / 5.0) ** 2 + ((yy - 56) / 14.0) ** 2 + ((xx - 56) / 14.0) ** 2 <= 1.0
    n2 = ((zz - 12) / 5.0) ** 2 + ((yy - 72) / 14.0) ** 2 + ((xx - 72) / 14.0) ** 2 <= 1.0

    labels = np.zeros(shape, dtype=np.uint16)
    labels[n1] = 1
    labels[n2 & ~n1] = 2

    image = np.full(shape, 50.0, dtype=np.float32)
    image[labels > 0] = 800.0
    rng = np.random.default_rng(0)
    image += rng.normal(0.0, 15.0, size=shape).astype(np.float32)
    return image, labels


def test_load_volume_pair_preserves_spacing(tmp_path: Path) -> None:
    image, labels = _make_synthetic_nuclei_volume()
    img_path = tmp_path / "sample_img.tif"
    lbl_path = tmp_path / "sample_lbl.tif"

    tifffile.imwrite(
        img_path,
        image,
        imagej=True,
        resolution=(2.0, 2.0),  # 0.5 um/px if unit=cm/unspecified -> 1/2 = 0.5
        metadata={"spacing": 2.0, "unit": "um"},
    )
    tifffile.imwrite(lbl_path, labels)

    pair = load_volume_pair(img_path, lbl_path)
    assert pair.image.shape == (24, 128, 128)
    assert pair.labels.shape == (24, 128, 128)
    assert pair.image.dtype == np.float32
    assert pair.spacing_zyx == (2.0, 0.5, 0.5)


def test_split_volume_paths_no_leakage(tmp_path: Path) -> None:
    pairs = [(tmp_path / f"img_{i}.tif", tmp_path / f"lbl_{i}.tif") for i in range(6)]
    train_1, val_1 = split_volume_paths(pairs, val_fraction=0.33, seed=42)
    train_2, val_2 = split_volume_paths(pairs, val_fraction=0.33, seed=42)

    assert train_1 == train_2
    assert val_1 == val_2
    assert len(train_1) + len(val_1) == 6
    assert set(train_1).isdisjoint(set(val_1))


def test_preprocessing_and_anisotropic_resampling() -> None:
    image, labels = _make_synthetic_nuclei_volume((20, 96, 96))
    norm = normalize_intensity(image)
    assert norm.dtype == np.float32
    assert 0.0 <= float(norm.min()) <= float(norm.max()) <= 1.0

    # Resample Z from 2.0 um to 1.0 um (doubles Z slices)
    res_img = resample_anisotropic_volume(norm, (2.0, 1.0, 1.0), (1.0, 1.0, 1.0), is_label=False)
    res_lbl = resample_anisotropic_volume(labels, (2.0, 1.0, 1.0), (1.0, 1.0, 1.0), is_label=True)
    assert res_img.shape == (40, 96, 96)
    assert res_lbl.shape == (40, 96, 96)
    assert set(np.unique(res_lbl)).issubset({0, 1, 2})

    boundaries = extract_instance_boundaries(labels)
    assert boundaries.shape == labels.shape
    assert float(boundaries.max()) == 1.0

    previews = generate_orthogonal_previews(norm, labels)
    assert set(previews.keys()) == {
        "xy_image",
        "xz_image",
        "yz_image",
        "xy_labels",
        "xz_labels",
        "yz_labels",
    }


def test_patch_extraction_and_augmentation() -> None:
    image, labels = _make_synthetic_nuclei_volume((20, 128, 128))
    norm = normalize_intensity(image)
    patches = extract_overlapping_patches(
        norm,
        labels=labels,
        patch_size=(16, 96, 96),
        stride=(12, 64, 64),
        volume_id="synth_01",
        min_foreground_fraction=0.01,
    )
    assert len(patches) >= 1
    for p in patches:
        assert p.image.shape == (16, 96, 96)
        assert p.labels is not None and p.labels.shape == (16, 96, 96)

    aug_img, aug_lbl = augment_volume_pair(
        patches[0].image, patches[0].labels, rng=np.random.default_rng(7)
    )
    assert aug_img.shape == (16, 96, 96)
    assert aug_lbl.shape == (16, 96, 96)
    assert set(np.unique(aug_lbl)).issubset(set(np.unique(patches[0].labels)))
