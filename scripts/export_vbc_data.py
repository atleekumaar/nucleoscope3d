"""Fast export of VBC extensions: CTC SEG/DET, phenotyping (N/C ratio), 3D+T tracking, and OME-TIFF."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from skimage.data._fetchers import _fetch
from skimage.filters import threshold_otsu
import tifffile
import torch

from src.data import export_fiji_roi_csv, export_ome_tiff, normalize_intensity
from src.evaluation import (
    classify_nuclear_phenotypes,
    compute_ctc_det,
    compute_ctc_seg,
    extract_instance_morphology,
)
from src.inference import monai_sliding_window_inference_3d, sliding_window_inference_3d
from src.networks import MonaiSegResNet3D, ResUNet3D
from src.postprocessing import (
    boundary_aware_watershed_3d,
    distance_watershed_3d,
    gradient_flow_grouping_3d,
)
from src.tracking import track_nuclei_3dt


def _make_benchmark_gt_and_img() -> tuple[np.ndarray, np.ndarray]:
    from scripts.run_benchmark_and_export import _make_clustered_nuclei_volume

    return _make_clustered_nuclei_volume(seed=2026, n_nuclei=14)


def _simulate_3dt_mitosis_sequence() -> tuple[list[np.ndarray], tuple[float, float, float]]:
    shape = (24, 96, 96)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]

    def sphere(c: tuple[float, float, float], r: float) -> np.ndarray:
        return ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) <= r**2

    frames = []
    for t in range(4):
        lbl = np.zeros(shape, dtype=np.int32)
        # Nucleus 1: interphase drifting smoothly
        lbl[sphere((10.0, 24.0 + t * 1.5, 28.0 + t * 1.0), 6.0)] = 1
        # Nucleus 2: divides at t=2 (1 mother -> 2 daughters)
        if t < 2:
            lbl[sphere((12.0, 58.0 + t * 1.0, 60.0), 6.5)] = 2
        else:
            lbl[sphere((12.0, 52.0 - (t - 2) * 2.0, 60.0), 4.5)] = 2
            lbl[sphere((12.0, 66.0 + (t - 2) * 2.0, 60.0), 4.5)] = 3
        frames.append(lbl)
    return frames, (2.0, 0.5, 0.5)


def main() -> None:
    public_data = Path("app/public/data")
    summary_path = public_data / "benchmark_results.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # 1. Compute official CTC SEG & DET using saved checkpoints
    test_img, test_gt = _make_benchmark_gt_and_img()
    spacing = (2.0, 0.5, 0.5)

    resunet = ResUNet3D(channels=(8, 16, 32, 64), use_attention=True, use_gradient_head=True)
    resunet.load_state_dict(
        torch.load(Path("models/resunet/best_model.pt"), map_location="cpu", weights_only=True)["model_state_dict"]
    )
    monai_net = MonaiSegResNet3D(init_filters=8)
    monai_net.load_state_dict(
        torch.load(Path("models/monai_segresnet/best_model.pt"), map_location="cpu", weights_only=True)["model_state_dict"]
    )

    thresh = threshold_otsu(test_img)
    lbl_classical = distance_watershed_3d(
        (test_img >= thresh).astype(np.float32), fg_threshold=0.5, min_distance=6, min_instance_voxels=30, spacing_zyx=spacing
    )
    monai_res = monai_sliding_window_inference_3d(monai_net, test_img, patch_size=(16, 96, 96), overlap=0.25, use_amp=True)
    lbl_monai = boundary_aware_watershed_3d(
        monai_res.foreground_prob, monai_res.boundary_prob, fg_threshold=0.5, boundary_threshold=0.55, min_distance=5, min_instance_voxels=30, spacing_zyx=spacing
    )
    inf_res = sliding_window_inference_3d(resunet, test_img, patch_size=(16, 96, 96), stride=(12, 64, 64), use_amp=True)
    lbl_dist = distance_watershed_3d(inf_res.foreground_prob, fg_threshold=0.5, min_distance=5, min_instance_voxels=30, spacing_zyx=spacing)
    lbl_boundary = boundary_aware_watershed_3d(
        inf_res.foreground_prob, inf_res.boundary_prob, fg_threshold=0.5, boundary_threshold=0.55, min_distance=5, min_instance_voxels=30, spacing_zyx=spacing
    )
    assert inf_res.gradient_field is not None
    lbl_grad = gradient_flow_grouping_3d(inf_res.foreground_prob, inf_res.gradient_field, fg_threshold=0.5, n_iter=35, step_size=0.6, min_instance_voxels=30)

    ctc_by_method = {}
    for name, pred in [
        ("Classical Otsu + Watershed", lbl_classical),
        ("MONAI SegResNet3D (SlidingWindow)", lbl_monai),
        ("Compact ResUNet3D + Distance WS", lbl_dist),
        ("Multi-Task Boundary-Aware ResUNet3D", lbl_boundary),
        ("ResUNet3D + Gradient-Flow Grouping", lbl_grad),
    ]:
        seg = round(compute_ctc_seg(pred, test_gt), 4)
        det = compute_ctc_det(pred, test_gt)
        ctc_by_method[name] = {"ctc_seg": seg, "ctc_det": det["det_f1"]}

    for row in summary["benchmarks"]:
        extra = ctc_by_method.get(row["method"], {})
        row.update(extra)

    # 2. Biological phenotyping on real 3D confocal cells3d (Nuclei + Membrane -> N/C ratio)
    vol = tifffile.imread(_fetch("data/cells3d.tif"))
    membrane = normalize_intensity(vol[:, 0, :, :])
    nuclei_raw = normalize_intensity(vol[:, 1, :, :])
    c_spacing = (0.29, 0.26, 0.26)
    c_inf = sliding_window_inference_3d(resunet, nuclei_raw, patch_size=(16, 96, 96), stride=(12, 64, 64), use_amp=True)
    fg_blend = 0.65 * c_inf.foreground_prob + 0.35 * (nuclei_raw >= threshold_otsu(nuclei_raw)).astype(np.float32)
    c_labels = boundary_aware_watershed_3d(
        fg_blend, c_inf.boundary_prob, fg_threshold=0.5, boundary_threshold=0.55, min_distance=8, min_instance_voxels=150, spacing_zyx=c_spacing
    )

    phenos = classify_nuclear_phenotypes(c_labels, nuclei_raw, membrane_image=membrane, spacing_zyx=c_spacing)
    pheno_map = {p["label_id"]: p for p in phenos}

    c_inst_path = public_data / "cells3d" / "instances_3d.json"
    c_instances = json.loads(c_inst_path.read_text(encoding="utf-8"))
    for inst in c_instances:
        p = pheno_map.get(inst["label_id"], {})
        inst["cell_cycle_state"] = p.get("cell_cycle_state", "interphase")
        inst["nc_ratio"] = p.get("nc_ratio")
        inst["condensation_index"] = p.get("condensation_index")
    c_inst_path.write_text(json.dumps(c_instances), encoding="utf-8")

    # Export OME-TIFF + Fiji ROI CSV locally in experiments/sample_exports/
    c_morph = extract_instance_morphology(c_labels, spacing_zyx=c_spacing)
    export_ome_tiff(c_labels, Path("experiments/sample_exports/cells3d_nuclei.ome.tif"), spacing_zyx=c_spacing)
    export_fiji_roi_csv(c_morph, Path("experiments/sample_exports/cells3d_fiji_rois.csv"))

    # 3. 3D+T tracking & mitosis detection summary
    seq, t_spacing = _simulate_3dt_mitosis_sequence()
    track_res = track_nuclei_3dt(seq, spacing_zyx=t_spacing, max_disp_um=12.0)
    summary["tracking_3dt"] = {
        "frames": track_res.frame_count,
        "num_tracks": track_res.num_tracks,
        "mitosis_events": [
            {
                "frame_t": m.frame_t,
                "parent_label": m.parent_label,
                "daughter_labels": list(m.daughter_labels),
                "parent_track_id": m.parent_track_id,
                "daughter_track_ids": list(m.daughter_track_ids),
            }
            for m in track_res.mitosis_events
        ],
        "links": [
            {
                "frame_t": l.frame_t,
                "track_id": l.track_id,
                "parent_label": l.parent_label,
                "child_label": l.child_label,
                "displacement_um": l.displacement_um,
                "iou": l.iou,
            }
            for l in track_res.links
        ],
    }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("VBC extensions exported successfully -> app/public/data/benchmark_results.json")


if __name__ == "__main__":
    main()
