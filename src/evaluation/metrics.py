"""Semantic, instance (AJI, PQ, F1), and morphological metrics for 3D nuclear segmentation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from skimage.filters import threshold_otsu
from skimage.measure import marching_cubes, mesh_surface_area, regionprops
from skimage.segmentation import watershed


def compute_semantic_metrics(pred_fg: np.ndarray, gt_fg: np.ndarray) -> dict[str, float]:
    """Compute binary 3D Dice and IoU between predicted and ground-truth foreground masks."""
    p = pred_fg > 0
    g = gt_fg > 0
    intersection = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    total = float(p.sum() + g.sum())

    dice = (2.0 * intersection / total) if total > 0 else 1.0
    iou = (intersection / union) if union > 0 else 1.0
    return {"dice": dice, "iou": iou}


def compute_instance_metrics(
    pred_labels: np.ndarray,
    gt_labels: np.ndarray,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute AJI, Panoptic Quality (PQ = SQ * RQ), Precision, Recall, and F1."""
    gt_ids = [int(i) for i in np.unique(gt_labels) if i > 0]
    pred_ids = [int(i) for i in np.unique(pred_labels) if i > 0]

    if not gt_ids and not pred_ids:
        return {
            "aji": 1.0,
            "pq": 1.0,
            "sq": 1.0,
            "rq": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "tp": 0.0,
            "fp": 0.0,
            "fn": 0.0,
        }
    if not gt_ids or not pred_ids:
        return {
            "aji": 0.0,
            "pq": 0.0,
            "sq": 0.0,
            "rq": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0.0,
            "fp": float(len(pred_ids)),
            "fn": float(len(gt_ids)),
        }

    # Build pairwise IoU matrix efficiently via region masks
    gt_masks = {gid: (gt_labels == gid) for gid in gt_ids}
    pred_masks = {pid: (pred_labels == pid) for pid in pred_ids}

    iou_matrix = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
    inter_matrix = np.zeros_like(iou_matrix)
    union_matrix = np.zeros_like(iou_matrix)

    for i, gid in enumerate(gt_ids):
        gm = gt_masks[gid]
        for j, pid in enumerate(pred_ids):
            pm = pred_masks[pid]
            inter = float(np.logical_and(gm, pm).sum())
            if inter == 0.0:
                continue
            union = float(np.logical_or(gm, pm).sum())
            inter_matrix[i, j] = inter
            union_matrix[i, j] = union
            iou_matrix[i, j] = inter / union

    # AJI: match each GT instance to the single best predicted instance
    matched_pred_indices: set[int] = set()
    c_sum = 0.0
    u_sum = 0.0
    for i, gid in enumerate(gt_ids):
        best_j = int(np.argmax(iou_matrix[i]))
        if iou_matrix[i, best_j] > 0.0:
            c_sum += inter_matrix[i, best_j]
            u_sum += union_matrix[i, best_j]
            matched_pred_indices.add(best_j)
        else:
            u_sum += float(gt_masks[gid].sum())

    for j, pid in enumerate(pred_ids):
        if j not in matched_pred_indices:
            u_sum += float(pred_masks[pid].sum())

    aji = (c_sum / u_sum) if u_sum > 0 else 0.0

    # PQ / Precision / Recall / F1: 1-to-1 matching at iou >= iou_threshold
    tp = 0
    iou_sum = 0.0
    used_preds: set[int] = set()
    # Greedy descending IoU matching guarantees unique 1-to-1 pairs for IoU > 0.5
    candidates = [
        (iou_matrix[i, j], i, j)
        for i in range(len(gt_ids))
        for j in range(len(pred_ids))
        if iou_matrix[i, j] >= iou_threshold
    ]
    candidates.sort(reverse=True)
    used_gts: set[int] = set()
    for val, i, j in candidates:
        if i not in used_gts and j not in used_preds:
            used_gts.add(i)
            used_preds.add(j)
            tp += 1
            iou_sum += val

    fp = len(pred_ids) - tp
    fn = len(gt_ids) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    sq = (iou_sum / tp) if tp > 0 else 0.0
    rq = f1
    pq = sq * rq

    return {
        "aji": float(aji),
        "pq": float(pq),
        "sq": float(sq),
        "rq": float(rq),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def extract_instance_morphology(
    labels: np.ndarray,
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    membrane_volume: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Extract per-nucleus morphological, packing (NND), and N/C ratio measurements."""
    lbl_int = labels.astype(np.int32)
    voxel_vol = float(spacing_zyx[0] * spacing_zyx[1] * spacing_zyx[2])

    # Optional Nucleus-to-Cell (N/C) ratio from membrane channel via seeded 3D watershed
    cell_voxel_counts: dict[int, int] = {}
    if membrane_volume is not None and lbl_int.max() > 0:
        mem = membrane_volume.astype(np.float32, copy=False)
        try:
            mem_th = float(threshold_otsu(mem))
        except ValueError:
            mem_th = 0.2
        cell_mask = (mem > mem_th * 0.45) | (lbl_int > 0)
        cell_labels = watershed(mem, markers=lbl_int, mask=cell_mask)
        u_ids, u_counts = np.unique(cell_labels, return_counts=True)
        cell_voxel_counts = {int(k): int(v) for k, v in zip(u_ids, u_counts) if k > 0}

    records: list[dict[str, Any]] = []
    phys_centroids: list[np.ndarray] = []

    for prop in regionprops(lbl_int):
        z0, y0, x0, z1, y1, x1 = prop.bbox
        cz, cy, cx = prop.centroid
        vol_um3 = float(prop.area * voxel_vol)

        # Sphericity via marching cubes surface area on padded instance bbox
        sphericity = 0.0
        sub = np.pad((lbl_int[prop.slice] == prop.label).astype(np.uint8), 1, mode="constant")
        if min(sub.shape) >= 3 and prop.area >= 8:
            try:
                verts, faces, _, _ = marching_cubes(sub, level=0.5, spacing=spacing_zyx)
                area = float(mesh_surface_area(verts, faces))
                if area > 1e-6:
                    sphericity = min(1.0, float((np.pi ** (1.0 / 3.0)) * ((6.0 * vol_um3) ** (2.0 / 3.0)) / area))
            except (ValueError, RuntimeError):
                sphericity = 0.0

        nc_ratio: float | None = None
        if prop.label in cell_voxel_counts and cell_voxel_counts[prop.label] > 0:
            nc_ratio = round(min(1.0, float(prop.area) / float(cell_voxel_counts[prop.label])), 4)

        phys_centroids.append(np.array([cz * spacing_zyx[0], cy * spacing_zyx[1], cx * spacing_zyx[2]]))
        records.append(
            {
                "label_id": int(prop.label),
                "voxel_count": int(prop.area),
                "volume_um3": vol_um3,
                "sphericity": round(sphericity, 4),
                "nearest_neighbor_um": 0.0,
                "nc_ratio": nc_ratio,
                "centroid_zyx": [round(float(cz), 2), round(float(cy), 2), round(float(cx), 2)],
                "bbox_zyx": [int(z0), int(y0), int(x0), int(z1), int(y1), int(x1)],
                "extent": round(float(prop.extent), 4),
                "solidity": round(float(prop.solidity), 4),
            }
        )

    if len(phys_centroids) >= 2:
        dists = cdist(np.vstack(phys_centroids), np.vstack(phys_centroids))
        np.fill_diagonal(dists, np.inf)
        for idx, rec in enumerate(records):
            rec["nearest_neighbor_um"] = round(float(np.min(dists[idx])), 2)

    return records
