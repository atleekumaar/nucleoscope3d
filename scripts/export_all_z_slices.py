"""CPU-only fast exporter for full Z-slice stacks (all 60 cells3d slices & all 32 benchmark slices)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.data._fetchers import _fetch
from skimage.filters import threshold_otsu
import tifffile
import torch

from src.data import extract_instance_boundaries, load_volume, normalize_intensity
from src.inference import sliding_window_inference_3d
from src.networks import ResUNet3D
from src.postprocessing import boundary_aware_watershed_3d
from scripts.run_benchmark_and_export import (
    _make_clustered_nuclei_volume,
    _save_error_png,
    _save_gray_png,
    _save_labels_png,
)


def main() -> None:
    public_data = Path("app/public/data")
    summary_path = public_data / "benchmark_results.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # 1. Export ALL 60 Z-slices (0..59) for cells3d using pre-computed OME-TIFF + raw cells3d.tif
    print("Exporting all 60 Z-slices (0..59) for cells3d...")
    vol = tifffile.imread(_fetch("data/cells3d.tif"))
    membrane = normalize_intensity(vol[:, 0, :, :])
    nuclei_raw = normalize_intensity(vol[:, 1, :, :])
    c_labels = load_volume("experiments/sample_exports/cells3d_nuclei.ome.tif", is_label=True).array
    c_bd = extract_instance_boundaries(c_labels)

    c_slices_dir = public_data / "cells3d" / "slices"
    c_slices_dir.mkdir(parents=True, exist_ok=True)
    c_z_slices = []
    for zi in range(nuclei_raw.shape[0]):
        _save_gray_png(nuclei_raw[zi], c_slices_dir / f"xy_raw_z{zi}.png", tint=(226, 242, 255))
        _save_gray_png(membrane[zi], c_slices_dir / f"xy_membrane_z{zi}.png", tint=(52, 211, 153))
        _save_gray_png(c_bd[zi], c_slices_dir / f"xy_bd_z{zi}.png", tint=(255, 179, 0))
        _save_labels_png(c_labels[zi], c_slices_dir / f"xy_labels_z{zi}.png")
        c_z_slices.append(
            {
                "z": int(zi),
                "raw": f"/data/cells3d/slices/xy_raw_z{zi}.png",
                "membrane": f"/data/cells3d/slices/xy_membrane_z{zi}.png",
                "bd": f"/data/cells3d/slices/xy_bd_z{zi}.png",
                "labels": f"/data/cells3d/slices/xy_labels_z{zi}.png",
            }
        )
    summary["cells3d"]["z_slices"] = c_z_slices

    # 2. Export ALL 32 Z-slices (0..31) for benchmark volume (CPU-only inference)
    print("Exporting all 32 Z-slices (0..31) for benchmark...")
    test_img, test_gt = _make_clustered_nuclei_volume(seed=2026, n_nuclei=14)
    spacing = (2.0, 0.5, 0.5)
    model = ResUNet3D(channels=(8, 16, 32, 64), use_attention=True, use_gradient_head=True)
    model.load_state_dict(
        torch.load(Path("models/resunet/best_model.pt"), map_location="cpu", weights_only=True)[
            "model_state_dict"
        ]
    )
    inf_res = sliding_window_inference_3d(
        model=model,
        volume=test_img,
        patch_size=(16, 96, 96),
        stride=(12, 64, 64),
        use_amp=False,
        device=torch.device("cpu"),
    )
    lbl_boundary = boundary_aware_watershed_3d(
        inf_res.foreground_prob,
        inf_res.boundary_prob,
        fg_threshold=0.5,
        boundary_threshold=0.55,
        min_distance=5,
        min_instance_voxels=30,
        spacing_zyx=spacing,
    )

    b_slices_dir = public_data / "benchmark" / "slices"
    b_slices_dir.mkdir(parents=True, exist_ok=True)
    b_z_slices = []
    for zi in range(test_img.shape[0]):
        _save_gray_png(test_img[zi], b_slices_dir / f"xy_raw_z{zi}.png", tint=(226, 242, 255))
        _save_labels_png(test_gt[zi], b_slices_dir / f"xy_gt_z{zi}.png")
        _save_gray_png(inf_res.foreground_prob[zi], b_slices_dir / f"xy_fg_z{zi}.png", tint=(0, 229, 255))
        _save_gray_png(inf_res.boundary_prob[zi], b_slices_dir / f"xy_bd_z{zi}.png", tint=(255, 179, 0))
        _save_labels_png(lbl_boundary[zi], b_slices_dir / f"xy_labels_z{zi}.png")
        _save_error_png(lbl_boundary[zi], test_gt[zi], b_slices_dir / f"xy_error_z{zi}.png")
        b_z_slices.append(
            {
                "z": int(zi),
                "raw": f"/data/benchmark/slices/xy_raw_z{zi}.png",
                "gt": f"/data/benchmark/slices/xy_gt_z{zi}.png",
                "fg": f"/data/benchmark/slices/xy_fg_z{zi}.png",
                "bd": f"/data/benchmark/slices/xy_bd_z{zi}.png",
                "labels": f"/data/benchmark/slices/xy_labels_z{zi}.png",
                "error": f"/data/benchmark/slices/xy_error_z{zi}.png",
            }
        )
    summary["benchmark_volume"]["z_slices"] = b_z_slices

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done: cells3d={len(c_z_slices)} slices, benchmark={len(b_z_slices)} slices.")


if __name__ == "__main__":
    main()
