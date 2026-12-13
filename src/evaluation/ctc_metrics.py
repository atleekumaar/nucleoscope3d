"""Official Cell Tracking Challenge (CTC) SEG and DET evaluation metrics."""

from __future__ import annotations

import numpy as np


def compute_ctc_seg(pred_labels: np.ndarray, gt_labels: np.ndarray) -> float:
    """Compute official CTC SEG score (|G ∩ S| > 0.5 |G| matching criterion)."""
    gt_ids = [int(i) for i in np.unique(gt_labels) if i > 0]
    pred_ids = [int(i) for i in np.unique(pred_labels) if i > 0]
    if not gt_ids:
        return 1.0 if not pred_ids else 0.0
    if not pred_ids:
        return 0.0

    pred_masks = {pid: (pred_labels == pid) for pid in pred_ids}
    jaccards: list[float] = []

    for gid in gt_ids:
        gm = gt_labels == gid
        g_area = float(gm.sum())
        best_jaccard = 0.0
        for pid in pred_ids:
            pm = pred_masks[pid]
            inter = float(np.logical_and(gm, pm).sum())
            if inter > 0.5 * g_area:
                union = float(np.logical_or(gm, pm).sum())
                best_jaccard = inter / union
                break
        jaccards.append(best_jaccard)

    return float(np.mean(jaccards))


def compute_ctc_det(pred_labels: np.ndarray, gt_labels: np.ndarray) -> dict[str, float]:
    """Compute CTC-style detection precision, recall, and DET F1 (|G ∩ S| > 0.5 |G|)."""
    gt_ids = [int(i) for i in np.unique(gt_labels) if i > 0]
    pred_ids = [int(i) for i in np.unique(pred_labels) if i > 0]
    if not gt_ids and not pred_ids:
        return {"det_f1": 1.0, "det_precision": 1.0, "det_recall": 1.0}
    if not gt_ids or not pred_ids:
        return {"det_f1": 0.0, "det_precision": 0.0, "det_recall": 0.0}

    pred_masks = {pid: (pred_labels == pid) for pid in pred_ids}
    matched_preds: set[int] = set()
    tp = 0

    for gid in gt_ids:
        gm = gt_labels == gid
        g_area = float(gm.sum())
        for pid in pred_ids:
            if pid in matched_preds:
                continue
            inter = float(np.logical_and(gm, pred_masks[pid]).sum())
            if inter > 0.5 * g_area:
                matched_preds.add(pid)
                tp += 1
                break

    precision = tp / len(pred_ids)
    recall = tp / len(gt_ids)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "det_f1": round(float(f1), 4),
        "det_precision": round(float(precision), 4),
        "det_recall": round(float(recall), 4),
    }
