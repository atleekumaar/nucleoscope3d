"""3D+T Hungarian nuclear tracking and 1-to-2 mitotic split detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops


@dataclass(frozen=True)
class TrackLink:
    frame_t: int
    parent_label: int
    child_label: int
    track_id: int
    displacement_um: float
    iou: float


@dataclass(frozen=True)
class MitosisEvent:
    frame_t: int
    parent_label: int
    daughter_labels: tuple[int, int]
    parent_track_id: int
    daughter_track_ids: tuple[int, int]


@dataclass(frozen=True)
class TrackingResult:
    links: list[TrackLink]
    mitosis_events: list[MitosisEvent]
    num_tracks: int
    frame_count: int


def _frame_props(
    labels: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> dict[int, dict[str, object]]:
    props: dict[int, dict[str, object]] = {}
    for p in regionprops(labels.astype(np.int32)):
        cz, cy, cx = p.centroid
        centroid_um = np.array(
            [cz * spacing_zyx[0], cy * spacing_zyx[1], cx * spacing_zyx[2]],
            dtype=np.float32,
        )
        props[int(p.label)] = {
            "centroid_um": centroid_um,
            "volume": int(p.area),
        }
    return props


def _pairwise_iou(lbl_a: np.ndarray, ids_a: list[int], lbl_b: np.ndarray, ids_b: list[int]) -> np.ndarray:
    iou = np.zeros((len(ids_a), len(ids_b)), dtype=np.float32)
    masks_a = {i: (lbl_a == i) for i in ids_a}
    masks_b = {j: (lbl_b == j) for j in ids_b}
    for r, ia in enumerate(ids_a):
        ma = masks_a[ia]
        for c, jb in enumerate(ids_b):
            mb = masks_b[jb]
            inter = float(np.logical_and(ma, mb).sum())
            if inter > 0.0:
                union = float(np.logical_or(ma, mb).sum())
                iou[r, c] = inter / union
    return iou


def track_nuclei_3dt(
    label_sequence: Sequence[np.ndarray],
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    max_disp_um: float = 15.0,
    iou_weight: float = 0.5,
) -> TrackingResult:
    """Track 3D nuclei across t -> t+1 via Hungarian matching and detect 1->2 mitosis."""
    if len(label_sequence) < 2:
        raise ValueError("Need at least 2 time frames for 3D+T tracking")

    links: list[TrackLink] = []
    mitosis_events: list[MitosisEvent] = []

    first_props = _frame_props(label_sequence[0], spacing_zyx)
    active_tracks: dict[int, int] = {}
    next_track_id = 1
    for lid in sorted(first_props.keys()):
        active_tracks[lid] = next_track_id
        next_track_id += 1

    for t in range(len(label_sequence) - 1):
        lbl_t = label_sequence[t]
        lbl_next = label_sequence[t + 1]
        props_t = _frame_props(lbl_t, spacing_zyx)
        props_next = _frame_props(lbl_next, spacing_zyx)

        ids_t = sorted(props_t.keys())
        ids_next = sorted(props_next.keys())
        if not ids_t or not ids_next:
            active_tracks = {lid: next_track_id + i for i, lid in enumerate(ids_next)}
            next_track_id += len(ids_next)
            continue

        iou_mat = _pairwise_iou(lbl_t, ids_t, lbl_next, ids_next)
        cost = np.full((len(ids_t), len(ids_next)), 1e6, dtype=np.float64)
        disp_mat = np.zeros((len(ids_t), len(ids_next)), dtype=np.float32)

        for r, ia in enumerate(ids_t):
            ca = props_t[ia]["centroid_um"]  # type: ignore[index]
            for c, jb in enumerate(ids_next):
                cb = props_next[jb]["centroid_um"]  # type: ignore[index]
                dist = float(np.linalg.norm(ca - cb))
                disp_mat[r, c] = dist
                if dist <= max_disp_um:
                    cost[r, c] = (1.0 - iou_weight) * (dist / max_disp_um) + iou_weight * (
                        1.0 - float(iou_mat[r, c])
                    )

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_next: dict[int, int] = {}
        new_active: dict[int, int] = {}

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] >= 1e5:
                continue
            ia = ids_t[r]
            jb = ids_next[c]
            tid = active_tracks.get(ia, next_track_id)
            if ia not in active_tracks:
                next_track_id += 1
            new_active[jb] = tid
            matched_next[jb] = ia
            links.append(
                TrackLink(
                    frame_t=t,
                    parent_label=ia,
                    child_label=jb,
                    track_id=tid,
                    displacement_um=round(float(disp_mat[r, c]), 2),
                    iou=round(float(iou_mat[r, c]), 4),
                )
            )

        # Detect 1 -> 2 mitotic splits among unmatched nuclei in t+1
        unmatched_next = [jb for jb in ids_next if jb not in matched_next]
        parent_to_daughters: dict[int, list[int]] = {
            ia: [jb] for jb, ia in matched_next.items()
        }
        for jb in unmatched_next:
            cb = props_next[jb]["centroid_um"]  # type: ignore[index]
            best_parent = None
            best_dist = max_disp_um
            for ia in ids_t:
                ca = props_t[ia]["centroid_um"]  # type: ignore[index]
                dist = float(np.linalg.norm(ca - cb))
                if dist <= best_dist and len(parent_to_daughters.get(ia, [])) == 1:
                    best_dist = dist
                    best_parent = ia
            if best_parent is not None:
                d1 = parent_to_daughters[best_parent][0]
                d2 = jb
                parent_tid = active_tracks.get(best_parent, next_track_id)
                d1_tid = new_active[d1]
                d2_tid = next_track_id
                next_track_id += 1
                new_active[d2] = d2_tid
                parent_to_daughters[best_parent].append(d2)
                mitosis_events.append(
                    MitosisEvent(
                        frame_t=t,
                        parent_label=best_parent,
                        daughter_labels=(d1, d2),
                        parent_track_id=parent_tid,
                        daughter_track_ids=(d1_tid, d2_tid),
                    )
                )
            else:
                new_active[jb] = next_track_id
                next_track_id += 1

        active_tracks = new_active

    return TrackingResult(
        links=links,
        mitosis_events=mitosis_events,
        num_tracks=next_track_id - 1,
        frame_count=len(label_sequence),
    )
