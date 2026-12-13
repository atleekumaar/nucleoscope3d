"""Unit tests for Phase 4 instance reconstruction and Phase 5 evaluation metrics."""

from __future__ import annotations

import numpy as np

from src.data import extract_instance_boundaries
from src.evaluation import (
    compute_instance_metrics,
    compute_semantic_metrics,
    extract_instance_morphology,
)
from src.postprocessing import (
    boundary_aware_watershed_3d,
    distance_watershed_3d,
    gradient_flow_grouping_3d,
)
from src.training import compute_centroid_gradient_field


def _make_touching_nuclei(shape: tuple[int, int, int] = (24, 64, 64)) -> np.ndarray:
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    n1 = ((zz - 12) / 6.0) ** 2 + ((yy - 26) / 10.0) ** 2 + ((xx - 32) / 10.0) ** 2 <= 1.0
    n2 = ((zz - 12) / 6.0) ** 2 + ((yy - 40) / 10.0) ** 2 + ((xx - 32) / 10.0) ** 2 <= 1.0
    labels = np.zeros(shape, dtype=np.int32)
    labels[n1] = 1
    labels[n2 & ~n1] = 2
    return labels


def test_touching_nuclei_reconstruction_methods() -> None:
    gt = _make_touching_nuclei()
    fg_prob = (gt > 0).astype(np.float32)
    bd_prob = extract_instance_boundaries(gt)
    grad = compute_centroid_gradient_field(gt)

    pred_a = distance_watershed_3d(fg_prob, min_distance=6, min_instance_voxels=20)
    pred_b = boundary_aware_watershed_3d(fg_prob, bd_prob, min_instance_voxels=20)
    pred_c = gradient_flow_grouping_3d(fg_prob, grad, n_iter=35, step_size=0.6, min_instance_voxels=20)

    for pred in (pred_a, pred_b, pred_c):
        assert pred.max() == 2
        sem = compute_semantic_metrics(pred > 0, gt > 0)
        inst = compute_instance_metrics(pred, gt)
        assert sem["dice"] > 0.95
        assert inst["pq"] > 0.85
        assert inst["aji"] > 0.85


def test_morphology_extraction() -> None:
    gt = _make_touching_nuclei()
    membrane = np.zeros_like(gt, dtype=np.float32)
    membrane[gt == 0] = 0.8
    morph = extract_instance_morphology(gt, spacing_zyx=(2.0, 0.5, 0.5), membrane_volume=membrane)
    assert len(morph) == 2
    assert morph[0]["voxel_count"] > 0
    assert morph[0]["volume_um3"] == morph[0]["voxel_count"] * 0.5
    assert 0.0 < morph[0]["sphericity"] <= 1.0
    assert morph[0]["nearest_neighbor_um"] > 0.0
    assert morph[0]["nc_ratio"] is not None and 0.0 < morph[0]["nc_ratio"] <= 1.0
