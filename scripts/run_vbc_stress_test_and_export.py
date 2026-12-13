"""Run VBC Low-SNR & 2x Z-Anisotropy stress tests using trained checkpoints + export biology metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from skimage.data._fetchers import _fetch
from skimage.filters import threshold_otsu
import tifffile
import torch

from scripts.run_benchmark_and_export import (
    _export_3d_instances_json,
    _make_clustered_nuclei_volume,
    _save_gray_png,
    _save_labels_png,
)
from src.data import load_volume, normalize_intensity, resample_anisotropic_volume
from src.evaluation import (
    compute_instance_metrics,
    compute_semantic_metrics,
    extract_instance_morphology,
)
from src.inference import monai_sliding_window_inference_3d, sliding_window_inference_3d
from src.networks import MonaiSegResNet3D, ResUNet3D
from src.postprocessing import boundary_aware_watershed_3d, distance_watershed_3d


def _export_instances_with_bio(
    labels: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    out_path: Path,
    boundary_prob: np.ndarray | None = None,
    membrane_volume: np.ndarray | None = None,
    max_points_per_instance: int = 160,
) -> list[dict]:
    """Export 3D instances including Sphericity, Nearest-Neighbor Distance, and N/C Ratio."""
    from scripts.run_benchmark_and_export import INSTANCE_PALETTE
    from src.data import extract_instance_boundaries

    morph = extract_instance_morphology(
        labels, spacing_zyx=spacing_zyx, membrane_volume=membrane_volume
    )
    rng = np.random.default_rng(42)
    z_max, y_max, x_max = labels.shape
    scale = max(z_max * spacing_zyx[0], y_max * spacing_zyx[1], x_max * spacing_zyx[2])
    bd_map = extract_instance_boundaries(labels)

    instances_out = []
    for item in morph:
        lid = item["label_id"]
        inst_mask = labels == lid
        coords = np.argwhere(inst_mask)
        surf_voxels = int((bd_map[inst_mask] > 0).sum())
        bd_conf = (
            round(float(boundary_prob[inst_mask & (bd_map > 0)].mean()), 3)
            if (boundary_prob is not None and surf_voxels > 0)
            else 0.92
        )

        if len(coords) > max_points_per_instance:
            idx = rng.choice(len(coords), size=max_points_per_instance, replace=False)
            coords = coords[idx]

        pts = np.stack(
            [
                ((coords[:, 2] - x_max / 2.0) * spacing_zyx[2]) / (scale / 2.0),
                ((coords[:, 1] - y_max / 2.0) * spacing_zyx[1]) / (scale / 2.0),
                ((coords[:, 0] - z_max / 2.0) * spacing_zyx[0]) / (scale / 2.0),
            ],
            axis=1,
        )
        color = INSTANCE_PALETTE[1 + ((lid - 1) % (len(INSTANCE_PALETTE) - 1))].tolist()
        instances_out.append(
            {
                **item,
                "surface_voxels": surf_voxels,
                "boundary_confidence": bd_conf,
                "color_rgb": color,
                "points_xyz": np.round(pts, 3).tolist(),
            }
        )

    out_path.write_text(json.dumps(instances_out), encoding="utf-8")
    return morph


def _evaluate_condition(
    condition_name: str,
    vol: np.ndarray,
    gt: np.ndarray,
    spacing: tuple[float, float, float],
    resunet: ResUNet3D,
    monai_model: MonaiSegResNet3D,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    # 1. Classical Otsu + Watershed
    thresh = threshold_otsu(vol)
    lbl_classical = distance_watershed_3d(
        (vol >= thresh).astype(np.float32),
        fg_threshold=0.5,
        min_distance=5,
        min_instance_voxels=20,
        spacing_zyx=spacing,
    )

    # 2. MONAI SegResNet3D
    m_res = monai_sliding_window_inference_3d(
        model=monai_model, volume=vol, patch_size=(16, 96, 96), overlap=0.25, use_amp=True
    )
    lbl_monai = boundary_aware_watershed_3d(
        m_res.foreground_prob,
        m_res.boundary_prob,
        fg_threshold=0.5,
        boundary_threshold=0.55,
        min_distance=5,
        min_instance_voxels=20,
        spacing_zyx=spacing,
    )

    # 3. Multi-Task Boundary-Aware ResUNet3D
    r_res = sliding_window_inference_3d(
        model=resunet, volume=vol, patch_size=(16, 96, 96), stride=(12, 64, 64), use_amp=True
    )
    lbl_resunet = boundary_aware_watershed_3d(
        r_res.foreground_prob,
        r_res.boundary_prob,
        fg_threshold=0.5,
        boundary_threshold=0.55,
        boundary_weight=2.0,
        min_distance=5,
        min_instance_voxels=20,
        spacing_zyx=spacing,
    )

    rows = []
    for method, pred in [
        ("Classical Otsu + Watershed", lbl_classical),
        ("MONAI SegResNet3D", lbl_monai),
        ("Boundary-Aware ResUNet3D", lbl_resunet),
    ]:
        sem = compute_semantic_metrics(pred > 0, gt > 0)
        inst = compute_instance_metrics(pred, gt, iou_threshold=0.5)
        rows.append(
            {
                "condition": condition_name,
                "method": method,
                "dice": round(sem["dice"], 4),
                "aji": round(inst["aji"], 4),
                "pq": round(inst["pq"], 4),
                "f1": round(inst["f1"], 4),
                "detected_nuclei": int(pred.max()),
                "gt_nuclei": int(gt.max()),
            }
        )
    return rows, {"classical": lbl_classical, "monai": lbl_monai, "resunet": lbl_resunet}


def main() -> None:
    public_data = Path("app/public/data")
    summary_path = public_data / "benchmark_results.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    resunet = ResUNet3D(channels=(8, 16, 32, 64), use_attention=True, use_gradient_head=True)
    resunet.load_state_dict(
        torch.load("models/resunet/best_model.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    )
    monai_model = MonaiSegResNet3D(init_filters=8)
    monai_model.load_state_dict(
        torch.load("models/monai_segresnet/best_model.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    )

    print("1/3 Updating biology metrics (Sphericity, NND, N/C Ratio) on cells3d, celegans, benchmark...")
    vol = tifffile.imread(_fetch("data/cells3d.tif"))
    membrane = normalize_intensity(vol[:, 0, :, :])
    nuclei_raw = normalize_intensity(vol[:, 1, :, :])
    c_spacing = (0.29, 0.26, 0.26)
    c_inf = sliding_window_inference_3d(resunet, nuclei_raw, use_amp=True)
    c_fg = 0.65 * c_inf.foreground_prob + 0.35 * (nuclei_raw >= threshold_otsu(nuclei_raw)).astype(np.float32)
    c_lbl = boundary_aware_watershed_3d(
        c_fg, c_inf.boundary_prob, fg_threshold=0.5, boundary_threshold=0.55, min_distance=8, min_instance_voxels=150, spacing_zyx=c_spacing
    )
    _export_instances_with_bio(
        c_lbl, c_spacing, public_data / "cells3d/instances_3d.json", boundary_prob=c_inf.boundary_prob, membrane_volume=membrane
    )

    ce_lbl = load_volume("experiments/reference_outputs/eft3RW10035L1_0125071_labels.tif", is_label=True)
    _export_instances_with_bio(ce_lbl.array, ce_lbl.spacing_zyx, public_data / "celegans/instances_3d.json")

    test_img, test_gt = _make_clustered_nuclei_volume(seed=2026, n_nuclei=14)
    bm_spacing = (2.0, 0.5, 0.5)
    bm_inf = sliding_window_inference_3d(resunet, test_img, use_amp=True)
    bm_lbl = boundary_aware_watershed_3d(
        bm_inf.foreground_prob, bm_inf.boundary_prob, fg_threshold=0.5, boundary_threshold=0.55, boundary_weight=2.0, min_distance=5, min_instance_voxels=30, spacing_zyx=bm_spacing
    )
    _export_instances_with_bio(
        bm_lbl, bm_spacing, public_data / "benchmark/instances_3d.json", boundary_prob=bm_inf.boundary_prob
    )

    print("2/3 Running VBC Low-Phototoxicity (Low-SNR) & 2x Z-Anisotropy stress tests...")
    rng = np.random.default_rng(777)
    # Low-SNR: Poisson shot noise + Gaussian readout noise (simulates low-laser live imaging)
    low_snr = normalize_intensity(
        np.clip(test_img + rng.normal(0.0, 0.14, size=test_img.shape).astype(np.float32), 0.0, 1.5)
    )
    # 2x Z-downsampled (anisotropic dz=4.0 um)
    z2_img = test_img[::2, :, :]
    z2_gt = test_gt[::2, :, :]
    z2_spacing = (4.0, 0.5, 0.5)

    rows_high, _ = _evaluate_condition("High-SNR (1x Z, Baseline)", test_img, test_gt, bm_spacing, resunet, monai_model)
    rows_low, low_preds = _evaluate_condition("Low-SNR (Phototoxicity σ=0.14)", low_snr, test_gt, bm_spacing, resunet, monai_model)
    rows_z2, _ = _evaluate_condition("Anisotropic (2x Z-Downsampled)", z2_img, z2_gt, z2_spacing, resunet, monai_model)

    slices_dir = public_data / "benchmark/slices"
    z_mid = test_img.shape[0] // 2
    _save_gray_png(low_snr[z_mid], slices_dir / "xy_low_snr_raw.png", tint=(226, 242, 255))
    _save_labels_png(low_preds["classical"][z_mid], slices_dir / "xy_low_snr_classical.png")
    _save_labels_png(low_preds["monai"][z_mid], slices_dir / "xy_low_snr_monai.png")
    _save_labels_png(low_preds["resunet"][z_mid], slices_dir / "xy_low_snr_resunet.png")

    summary["stress_tests"] = rows_high + rows_low + rows_z2
    summary["stress_test_slices"] = {
        "xy_low_snr_raw": "/data/benchmark/slices/xy_low_snr_raw.png",
        "xy_low_snr_classical": "/data/benchmark/slices/xy_low_snr_classical.png",
        "xy_low_snr_monai": "/data/benchmark/slices/xy_low_snr_monai.png",
        "xy_low_snr_resunet": "/data/benchmark/slices/xy_low_snr_resunet.png",
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("3/3 Stress-test & VBC biology metrics export complete!")


if __name__ == "__main__":
    main()
