"""Unit tests for VBC extensions: 3D+T tracking, mitosis, phenotyping, OME-TIFF, and CTC metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data import export_fiji_roi_csv, export_ome_tiff, load_volume
from src.evaluation import (
    classify_nuclear_phenotypes,
    compute_ctc_det,
    compute_ctc_seg,
    extract_instance_morphology,
)
from src.tracking import track_nuclei_3dt


def _sphere(shape: tuple[int, int, int], center: tuple[float, float, float], r: float) -> np.ndarray:
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return ((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2) <= r**2


def test_3dt_tracking_and_mitosis_detection() -> None:
    shape = (20, 64, 64)
    # Frame 0: 1 mother nucleus
    f0 = np.zeros(shape, dtype=np.int32)
    f0[_sphere(shape, (10, 32, 32), 6.0)] = 1

    # Frame 1: mother slightly moved
    f1 = np.zeros(shape, dtype=np.int32)
    f1[_sphere(shape, (10, 33, 32), 6.0)] = 1

    # Frame 2: mitosis! 1 mother splits into 2 daughters nearby
    f2 = np.zeros(shape, dtype=np.int32)
    f2[_sphere(shape, (10, 27, 32), 4.5)] = 1
    f2[_sphere(shape, (10, 39, 32), 4.5)] = 2

    res = track_nuclei_3dt([f0, f1, f2], spacing_zyx=(1.0, 0.5, 0.5), max_disp_um=10.0)
    assert res.frame_count == 3
    assert len(res.links) == 2
    assert len(res.mitosis_events) == 1
    assert res.mitosis_events[0].frame_t == 1
    assert res.mitosis_events[0].daughter_labels == (1, 2)


def test_phenotyping_and_nc_ratio() -> None:
    shape = (20, 64, 64)
    labels = np.zeros(shape, dtype=np.int32)
    labels[_sphere(shape, (10, 22, 32), 6.0)] = 1  # Larger interphase
    labels[_sphere(shape, (10, 46, 32), 3.5)] = 2  # Smaller condensed

    nuclei_img = np.full(shape, 0.05, dtype=np.float32)
    nuclei_img[labels == 1] = 0.6
    nuclei_img[labels == 2] = 0.9

    membrane_img = np.zeros(shape, dtype=np.float32)
    membrane_img[_sphere(shape, (10, 22, 32), 9.0)] = 0.8
    membrane_img[_sphere(shape, (10, 46, 32), 6.0)] = 0.8

    phenos = classify_nuclear_phenotypes(
        labels, nuclei_img, membrane_image=membrane_img, spacing_zyx=(1.0, 0.5, 0.5)
    )
    assert len(phenos) == 2
    assert phenos[1]["cell_cycle_state"] == "mitotic_condensed"
    assert phenos[0]["nc_ratio"] is not None and 0.0 < phenos[0]["nc_ratio"] < 1.0


def test_ome_tiff_and_ctc_metrics(tmp_path: Path) -> None:
    shape = (16, 48, 48)
    gt = np.zeros(shape, dtype=np.int32)
    gt[_sphere(shape, (8, 24, 24), 5.0)] = 1

    ome_path = export_ome_tiff(gt, tmp_path / "nuclei.ome.tif", spacing_zyx=(2.0, 0.5, 0.5))
    loaded = load_volume(ome_path, is_label=True)
    assert loaded.spacing_zyx == (2.0, 0.5, 0.5)
    assert np.array_equal(loaded.array, gt)

    morph = extract_instance_morphology(gt, spacing_zyx=(2.0, 0.5, 0.5))
    roi_csv = export_fiji_roi_csv(morph, tmp_path / "fiji_rois.csv")
    assert roi_csv.exists()

    seg = compute_ctc_seg(gt, gt)
    det = compute_ctc_det(gt, gt)
    assert seg == 1.0
    assert det["det_f1"] == 1.0
