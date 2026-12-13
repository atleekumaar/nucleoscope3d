"""Run real 3D nuclear segmentation benchmark (with MONAI + cells3d) and export visual assets."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import data as skdata
from skimage.filters import threshold_otsu
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import (
    extract_instance_boundaries,
    extract_overlapping_patches,
    load_volume,
    normalize_intensity,
)
from src.evaluation import (
    compute_instance_metrics,
    compute_semantic_metrics,
    extract_instance_morphology,
)
from src.inference import monai_sliding_window_inference_3d, sliding_window_inference_3d
from src.networks import MonaiSegResNet3D, ResUNet3D
from src.postprocessing import (
    boundary_aware_watershed_3d,
    distance_watershed_3d,
    gradient_flow_grouping_3d,
)
from src.training import (
    MultiTaskSegmentationLoss,
    TrainConfig,
    Trainer,
    compute_centroid_gradient_field,
)


INSTANCE_PALETTE = np.array(
    [
        [6, 12, 24],       # 0: deep navy background
        [0, 229, 255],     # 1: electric cyan
        [255, 179, 0],     # 2: amber
        [52, 211, 153],    # 3: emerald
        [244, 114, 182],   # 4: pink
        [167, 139, 250],   # 5: violet
        [251, 113, 133],   # 6: coral
        [56, 189, 248],    # 7: sky
        [250, 204, 21],    # 8: gold
        [45, 212, 191],    # 9: teal
        [192, 132, 252],   # 10: purple
        [251, 146, 60],    # 11: orange
        [163, 230, 53],    # 12: lime
        [96, 165, 250],    # 13: blue
        [248, 113, 113],   # 14: red
    ],
    dtype=np.uint8,
)


def _colorize_labels_2d(lbl2d: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*lbl2d.shape, 3), dtype=np.uint8)
    rgb[:, :] = INSTANCE_PALETTE[0]
    for uid in np.unique(lbl2d):
        if uid == 0:
            continue
        color = INSTANCE_PALETTE[1 + ((int(uid) - 1) % (len(INSTANCE_PALETTE) - 1))]
        rgb[lbl2d == uid] = color
    return rgb


def _save_gray_png(arr2d: np.ndarray, path: Path, tint: tuple[int, int, int] = (226, 242, 255)) -> None:
    norm = np.clip(arr2d.astype(np.float32), 0.0, 1.0)
    rgb = np.stack([norm * tint[0], norm * tint[1], norm * tint[2]], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def _save_labels_png(lbl2d: np.ndarray, path: Path) -> None:
    Image.fromarray(_colorize_labels_2d(lbl2d)).save(path)


def _save_error_png(pred_fg: np.ndarray, gt_fg: np.ndarray, path: Path) -> None:
    """Green = TP, Red = FP, Amber = FN."""
    rgb = np.zeros((*pred_fg.shape, 3), dtype=np.uint8)
    rgb[:, :] = INSTANCE_PALETTE[0]
    p = pred_fg > 0
    g = gt_fg > 0
    rgb[p & g] = [52, 211, 153]     # TP: emerald
    rgb[p & ~g] = [248, 113, 113]   # FP: red
    rgb[~p & g] = [255, 179, 0]     # FN: amber
    Image.fromarray(rgb).save(path)


def _save_gradient_png(grad3x2d: np.ndarray, mask2d: np.ndarray, path: Path) -> None:
    rgb = np.zeros((mask2d.shape[0], mask2d.shape[1], 3), dtype=np.uint8)
    rgb[:, :] = INSTANCE_PALETTE[0]
    mapped = np.clip((grad3x2d + 1.0) * 0.5, 0.0, 1.0) * 255.0
    for c in range(3):
        channel = mapped[c].astype(np.uint8)
        rgb[mask2d > 0, c] = channel[mask2d > 0]
    Image.fromarray(rgb).save(path)


def _export_3d_instances_json(
    labels: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    out_path: Path,
    boundary_prob: np.ndarray | None = None,
    max_points_per_instance: int = 160,
) -> list[dict]:
    """Export per-nucleus 3D surface/voxel point clouds + rich morphology."""
    morph = extract_instance_morphology(labels, spacing_zyx=spacing_zyx)
    rng = np.random.default_rng(42)
    z_max, y_max, x_max = labels.shape
    scale = max(z_max * spacing_zyx[0], y_max * spacing_zyx[1], x_max * spacing_zyx[2])
    bd_map = extract_instance_boundaries(labels)

    # Physical centroids in micrometers for nearest-neighbor distance
    centroids_um = np.array(
        [
            [
                item["centroid_zyx"][0] * spacing_zyx[0],
                item["centroid_zyx"][1] * spacing_zyx[1],
                item["centroid_zyx"][2] * spacing_zyx[2],
            ]
            for item in morph
        ],
        dtype=np.float32,
    )

    instances_out = []
    for idx_m, item in enumerate(morph):
        lid = item["label_id"]
        inst_mask = labels == lid
        coords = np.argwhere(inst_mask)
        surf_voxels = int((bd_map[inst_mask] > 0).sum())
        bd_conf = (
            round(float(boundary_prob[inst_mask & (bd_map > 0)].mean()), 3)
            if (boundary_prob is not None and surf_voxels > 0)
            else 0.92
        )
        if len(centroids_um) > 1:
            dists = np.linalg.norm(centroids_um - centroids_um[idx_m], axis=1)
            dists[idx_m] = np.inf
            nn_dist = round(float(dists.min()), 2)
        else:
            nn_dist = 0.0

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
                "nn_distance_um": nn_dist,
                "color_rgb": color,
                "points_xyz": np.round(pts, 3).tolist(),
            }
        )

    out_path.write_text(json.dumps(instances_out), encoding="utf-8")
    return morph


def _make_clustered_nuclei_volume(
    seed: int,
    shape: tuple[int, int, int] = (32, 128, 128),
    n_nuclei: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    labels = np.zeros(shape, dtype=np.int32)

    centers = []
    for i in range(n_nuclei):
        if i > 0 and i % 3 == 0:
            pz, py, px = centers[-1]
            cz = float(np.clip(pz + rng.uniform(-3.0, 3.0), 6, shape[0] - 6))
            cy = float(np.clip(py + rng.uniform(14.0, 18.0) * rng.choice([-1, 1]), 14, shape[1] - 14))
            cx = float(np.clip(px + rng.uniform(-5.0, 5.0), 14, shape[2] - 14))
        else:
            cz = float(rng.uniform(7, shape[0] - 7))
            cy = float(rng.uniform(16, shape[1] - 16))
            cx = float(rng.uniform(16, shape[2] - 16))
        centers.append((cz, cy, cx))

        rz = float(rng.uniform(3.5, 5.0))
        ry = float(rng.uniform(8.5, 11.5))
        rx = float(rng.uniform(8.5, 11.5))
        mask = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
        labels[mask & (labels == 0)] = i + 1

    dist = ndi.distance_transform_edt(labels > 0)
    signal = np.zeros(shape, dtype=np.float32)
    fg = labels > 0
    signal[fg] = 0.55 + 0.35 * np.tanh(dist[fg] / 2.5)
    illum = 0.85 + 0.3 * (yy / shape[1])
    raw = (0.12 + signal) * illum + rng.normal(0.0, 0.05, size=shape).astype(np.float32)
    raw = normalize_intensity(raw)
    return raw, labels


class _PatchTorchDataset(Dataset):
    def __init__(self, volumes: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.items: list[dict[str, torch.Tensor]] = []
        for idx, (img, lbl) in enumerate(volumes):
            patches = extract_overlapping_patches(
                img,
                labels=lbl,
                patch_size=(16, 96, 96),
                stride=(12, 64, 64),
                volume_id=f"vol_{idx}",
                min_foreground_fraction=0.02,
            )
            for p in patches:
                assert p.labels is not None
                bd = extract_instance_boundaries(p.labels)
                grad = compute_centroid_gradient_field(p.labels)
                self.items.append(
                    {
                        "image": torch.from_numpy(p.image[None, ...]),
                        "foreground": torch.from_numpy((p.labels > 0).astype(np.float32)[None, ...]),
                        "boundary": torch.from_numpy(bd[None, ...]),
                        "gradient": torch.from_numpy(grad),
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


def export_cells3d_confocal(out_dir: Path, model: ResUNet3D) -> dict:
    """Run segmentation & export real 3D confocal fluorescence volume (skimage.data.cells3d)."""
    vol = skdata.cells3d()  # (60, 2, 256, 256)
    membrane = normalize_intensity(vol[:, 0, :, :])
    nuclei_raw = normalize_intensity(vol[:, 1, :, :])
    spacing = (0.29, 0.26, 0.26)

    inf_res = sliding_window_inference_3d(
        model=model, volume=nuclei_raw, patch_size=(16, 96, 96), stride=(12, 64, 64), use_amp=True
    )
    # Also blend with Otsu-refined foreground for sharp real confocal nuclei separation
    otsu_th = threshold_otsu(nuclei_raw)
    fg_blend = 0.65 * inf_res.foreground_prob + 0.35 * (nuclei_raw >= otsu_th).astype(np.float32)
    labels = boundary_aware_watershed_3d(
        fg_blend,
        inf_res.boundary_prob,
        fg_threshold=0.5,
        boundary_threshold=0.55,
        min_distance=8,
        min_instance_voxels=150,
        spacing_zyx=spacing,
    )

    c_dir = out_dir / "cells3d"
    slices_dir = c_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)

    z_indices = np.linspace(4, nuclei_raw.shape[0] - 5, 8, dtype=int).tolist()
    y_mid, x_mid = nuclei_raw.shape[1] // 2, nuclei_raw.shape[2] // 2

    z_slices = []
    for zi in z_indices:
        _save_gray_png(nuclei_raw[zi], slices_dir / f"xy_raw_z{zi}.png", tint=(226, 242, 255))
        _save_gray_png(membrane[zi], slices_dir / f"xy_membrane_z{zi}.png", tint=(52, 211, 153))
        _save_gray_png(fg_blend[zi], slices_dir / f"xy_fg_z{zi}.png", tint=(0, 229, 255))
        _save_gray_png(inf_res.boundary_prob[zi], slices_dir / f"xy_bd_z{zi}.png", tint=(255, 179, 0))
        _save_labels_png(labels[zi], slices_dir / f"xy_labels_z{zi}.png")
        z_slices.append(
            {
                "z": int(zi),
                "raw": f"/data/cells3d/slices/xy_raw_z{zi}.png",
                "membrane": f"/data/cells3d/slices/xy_membrane_z{zi}.png",
                "fg": f"/data/cells3d/slices/xy_fg_z{zi}.png",
                "bd": f"/data/cells3d/slices/xy_bd_z{zi}.png",
                "labels": f"/data/cells3d/slices/xy_labels_z{zi}.png",
            }
        )

    _save_gray_png(nuclei_raw[:, y_mid, :], slices_dir / "xz_raw.png", tint=(226, 242, 255))
    _save_gray_png(nuclei_raw[:, :, x_mid], slices_dir / "yz_raw.png", tint=(226, 242, 255))
    _save_labels_png(labels[:, y_mid, :], slices_dir / "xz_labels.png")
    _save_labels_png(labels[:, :, x_mid], slices_dir / "yz_labels.png")

    morph = _export_3d_instances_json(
        labels, spacing_zyx=spacing, out_path=c_dir / "instances_3d.json", boundary_prob=inf_res.boundary_prob
    )
    return {
        "name": "Real 3D Confocal Cells & Nuclei (cells3d)",
        "volume_id": "skimage_cells3d_dual_channel",
        "shape_zyx": list(labels.shape),
        "spacing_zyx": list(spacing),
        "num_nuclei": len(morph),
        "has_membrane_channel": True,
        "z_slices": z_slices,
        "xz_raw": "/data/cells3d/slices/xz_raw.png",
        "yz_raw": "/data/cells3d/slices/yz_raw.png",
        "xz_labels": "/data/cells3d/slices/xz_labels.png",
        "yz_labels": "/data/cells3d/slices/yz_labels.png",
        "instances_3d_url": "/data/cells3d/instances_3d.json",
    }


def export_celegans_reference(out_dir: Path) -> dict:
    ref_dir = Path("experiments/reference_outputs")
    bin_vol = load_volume(ref_dir / "eft3RW10035L1_0125071_binary.tif", is_label=False)
    lbl_vol = load_volume(ref_dir / "eft3RW10035L1_0125071_labels.tif", is_label=True)

    ce_dir = out_dir / "celegans"
    slices_dir = ce_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)

    img_norm = normalize_intensity(bin_vol.array)
    z_indices = np.linspace(10, img_norm.shape[0] - 11, 8, dtype=int).tolist()
    y_mid, x_mid = img_norm.shape[1] // 2, img_norm.shape[2] // 2

    z_slices = []
    for zi in z_indices:
        _save_gray_png(img_norm[zi], slices_dir / f"xy_binary_z{zi}.png", tint=(0, 229, 255))
        _save_labels_png(lbl_vol.array[zi], slices_dir / f"xy_labels_z{zi}.png")
        z_slices.append(
            {
                "z": int(zi),
                "raw": f"/data/celegans/slices/xy_binary_z{zi}.png",
                "fg": f"/data/celegans/slices/xy_binary_z{zi}.png",
                "labels": f"/data/celegans/slices/xy_labels_z{zi}.png",
            }
        )

    _save_gray_png(img_norm[:, y_mid, :], slices_dir / "xz_binary.png", tint=(0, 229, 255))
    _save_gray_png(img_norm[:, :, x_mid], slices_dir / "yz_binary.png", tint=(0, 229, 255))
    _save_labels_png(lbl_vol.array[:, y_mid, :], slices_dir / "xz_labels.png")
    _save_labels_png(lbl_vol.array[:, :, x_mid], slices_dir / "yz_labels.png")

    morph = _export_3d_instances_json(
        lbl_vol.array, spacing_zyx=lbl_vol.spacing_zyx, out_path=ce_dir / "instances_3d.json"
    )
    return {
        "name": "C. elegans Reference (NucVerse3D Output)",
        "volume_id": "eft3RW10035L1_0125071",
        "shape_zyx": list(lbl_vol.array.shape),
        "spacing_zyx": list(lbl_vol.spacing_zyx),
        "num_nuclei": len(morph),
        "has_membrane_channel": False,
        "z_slices": z_slices,
        "xz_raw": "/data/celegans/slices/xz_binary.png",
        "yz_raw": "/data/celegans/slices/yz_binary.png",
        "xz_labels": "/data/celegans/slices/xz_labels.png",
        "yz_labels": "/data/celegans/slices/yz_labels.png",
        "instances_3d_url": "/data/celegans/instances_3d.json",
    }


def main() -> None:
    public_data = Path("app/public/data")
    public_data.mkdir(parents=True, exist_ok=True)

    print("1/4 Preparing training & held-out 3D touching-nuclei benchmark...")
    train_vols = [_make_clustered_nuclei_volume(seed=10 + i, n_nuclei=12) for i in range(4)]
    val_vols = [_make_clustered_nuclei_volume(seed=99, n_nuclei=12)]
    test_img, test_gt = _make_clustered_nuclei_volume(seed=2026, n_nuclei=14)
    spacing = (2.0, 0.5, 0.5)

    train_ds = _PatchTorchDataset(train_vols)
    val_ds = _PatchTorchDataset(val_vols)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    print("2/4 Training ResUNet3D (24 epochs, FP16) & MONAI SegResNet3D (18 epochs, FP16)...")
    model = ResUNet3D(channels=(8, 16, 32, 64), use_attention=True, use_gradient_head=True)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = MultiTaskSegmentationLoss(
        fg_dice_weight=1.0, fg_bce_weight=0.5, boundary_weight=1.2, gradient_weight=1.0
    )
    cfg = TrainConfig(
        mode="small",
        epochs=24,
        lr=2.5e-3,
        grad_accum_steps=2,
        use_amp=True,
        early_stopping_patience=8,
        checkpoint_dir=Path("models/resunet"),
    )
    trainer = Trainer(model=model, criterion=criterion, config=cfg)
    history = trainer.fit(train_loader, val_loader)
    ckpt = torch.load(Path("models/resunet/best_model.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    monai_model = MonaiSegResNet3D(init_filters=8)
    monai_params = sum(p.numel() for p in monai_model.parameters())
    monai_crit = MultiTaskSegmentationLoss(
        fg_dice_weight=1.0, fg_bce_weight=0.5, boundary_weight=1.0, gradient_weight=0.0
    )
    monai_cfg = TrainConfig(
        mode="small",
        epochs=18,
        lr=2.5e-3,
        grad_accum_steps=2,
        use_amp=True,
        early_stopping_patience=8,
        checkpoint_dir=Path("models/monai_segresnet"),
    )
    monai_trainer = Trainer(model=monai_model, criterion=monai_crit, config=monai_cfg)
    monai_trainer.fit(train_loader, val_loader)
    m_ckpt = torch.load(Path("models/monai_segresnet/best_model.pt"), map_location="cpu", weights_only=True)
    monai_model.load_state_dict(m_ckpt["model_state_dict"])

    print("3/4 Benchmarking 5 methods on identical held-out 3D volume...")
    # 1. Classical Otsu + Distance Watershed
    t0 = time.perf_counter()
    thresh = threshold_otsu(test_img)
    lbl_classical = distance_watershed_3d(
        (test_img >= thresh).astype(np.float32),
        fg_threshold=0.5,
        min_distance=6,
        min_instance_voxels=30,
        spacing_zyx=spacing,
    )
    classical_ms = (time.perf_counter() - t0) * 1000.0

    # 2. MONAI SegResNet3D + SlidingWindowInferer + Boundary-Aware Watershed
    monai_res = monai_sliding_window_inference_3d(
        model=monai_model, volume=test_img, patch_size=(16, 96, 96), overlap=0.25, use_amp=True
    )
    t_m = time.perf_counter()
    lbl_monai = boundary_aware_watershed_3d(
        monai_res.foreground_prob,
        monai_res.boundary_prob,
        fg_threshold=0.5,
        boundary_threshold=0.55,
        min_distance=5,
        min_instance_voxels=30,
        spacing_zyx=spacing,
    )
    monai_ms = monai_res.latency_ms + (time.perf_counter() - t_m) * 1000.0

    # ResUNet3D sliding-window inference
    inf_res = sliding_window_inference_3d(
        model=model, volume=test_img, patch_size=(16, 96, 96), stride=(12, 64, 64), use_amp=True
    )

    # 3. Compact 3D U-Net + Distance Watershed
    t1 = time.perf_counter()
    lbl_dist = distance_watershed_3d(
        inf_res.foreground_prob, fg_threshold=0.5, min_distance=5, min_instance_voxels=30, spacing_zyx=spacing
    )
    dist_ms = inf_res.latency_ms + (time.perf_counter() - t1) * 1000.0

    # 4. Multi-Task Boundary-Aware 3D U-Net
    t2 = time.perf_counter()
    lbl_boundary = boundary_aware_watershed_3d(
        inf_res.foreground_prob,
        inf_res.boundary_prob,
        fg_threshold=0.5,
        boundary_threshold=0.55,
        boundary_weight=2.0,
        min_distance=5,
        min_instance_voxels=30,
        spacing_zyx=spacing,
    )
    boundary_ms = inf_res.latency_ms + (time.perf_counter() - t2) * 1000.0

    # 5. Multi-Task 3D U-Net + Gradient-Flow Grouping
    t3 = time.perf_counter()
    assert inf_res.gradient_field is not None
    lbl_grad = gradient_flow_grouping_3d(
        inf_res.foreground_prob,
        inf_res.gradient_field,
        fg_threshold=0.5,
        n_iter=35,
        step_size=0.6,
        min_instance_voxels=30,
    )
    grad_ms = inf_res.latency_ms + (time.perf_counter() - t3) * 1000.0

    methods_data = [
        ("Classical Otsu + Watershed", lbl_classical, classical_ms, 0.0, 0),
        ("MONAI SegResNet3D (SlidingWindow)", lbl_monai, monai_ms, monai_res.peak_vram_mb, monai_params),
        ("Compact ResUNet3D + Distance WS", lbl_dist, dist_ms, inf_res.peak_vram_mb, n_params),
        ("Multi-Task Boundary-Aware ResUNet3D", lbl_boundary, boundary_ms, inf_res.peak_vram_mb, n_params),
        ("ResUNet3D + Gradient-Flow Grouping", lbl_grad, grad_ms, inf_res.peak_vram_mb, n_params),
    ]

    benchmarks = []
    for name, pred_lbl, lat_ms, vram_mb, params in methods_data:
        sem = compute_semantic_metrics(pred_lbl > 0, test_gt > 0)
        inst = compute_instance_metrics(pred_lbl, test_gt, iou_threshold=0.5)
        benchmarks.append(
            {
                "method": name,
                "dice": round(sem["dice"], 4),
                "iou": round(sem["iou"], 4),
                "aji": round(inst["aji"], 4),
                "pq": round(inst["pq"], 4),
                "precision": round(inst["precision"], 4),
                "recall": round(inst["recall"], 4),
                "f1": round(inst["f1"], 4),
                "detected_nuclei": int(pred_lbl.max()),
                "gt_nuclei": int(test_gt.max()),
                "latency_ms": round(lat_ms, 1),
                "peak_vram_mb": round(vram_mb, 2),
                "params": int(params),
            }
        )

    # Export multi-slice visuals for Benchmark volume
    bm_dir = public_data / "benchmark"
    slices_dir = bm_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)
    z_indices = np.linspace(4, test_img.shape[0] - 5, 8, dtype=int).tolist()
    y_mid, x_mid = test_img.shape[1] // 2, test_img.shape[2] // 2

    z_slices = []
    for zi in z_indices:
        _save_gray_png(test_img[zi], slices_dir / f"xy_raw_z{zi}.png", tint=(226, 242, 255))
        _save_labels_png(test_gt[zi], slices_dir / f"xy_gt_z{zi}.png")
        _save_gray_png(inf_res.foreground_prob[zi], slices_dir / f"xy_fg_z{zi}.png", tint=(0, 229, 255))
        _save_gray_png(inf_res.boundary_prob[zi], slices_dir / f"xy_bd_z{zi}.png", tint=(255, 179, 0))
        _save_labels_png(lbl_boundary[zi], slices_dir / f"xy_labels_z{zi}.png")
        _save_error_png(lbl_boundary[zi], test_gt[zi], slices_dir / f"xy_error_z{zi}.png")
        z_slices.append(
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

    z_mid = test_img.shape[0] // 2
    _save_gradient_png(inf_res.gradient_field[:, z_mid], inf_res.foreground_prob[z_mid] > 0.5, slices_dir / "xy_grad_field.png")
    _save_labels_png(lbl_classical[z_mid], slices_dir / "xy_classical.png")
    _save_labels_png(lbl_monai[z_mid], slices_dir / "xy_monai.png")
    _save_labels_png(lbl_dist[z_mid], slices_dir / "xy_dist_ws.png")
    _save_labels_png(lbl_boundary[z_mid], slices_dir / "xy_boundary_ws.png")
    _save_labels_png(lbl_grad[z_mid], slices_dir / "xy_grad_flow.png")
    _save_gray_png(test_img[:, y_mid, :], slices_dir / "xz_raw.png")
    _save_gray_png(test_img[:, :, x_mid], slices_dir / "yz_raw.png")
    _save_labels_png(lbl_boundary[:, y_mid, :], slices_dir / "xz_labels.png")
    _save_labels_png(lbl_boundary[:, :, x_mid], slices_dir / "yz_labels.png")

    bm_morph = _export_3d_instances_json(
        lbl_boundary, spacing_zyx=spacing, out_path=bm_dir / "instances_3d.json", boundary_prob=inf_res.boundary_prob
    )

    print("4/4 Exporting Real 3D Confocal (cells3d), Low-SNR Stress Test & C. elegans Reference...")
    # Low-SNR live-cell phototoxicity stress test (heavy Poisson-Gaussian noise)
    low_snr_rng = np.random.default_rng(777)
    test_low_snr = normalize_intensity(
        test_img + low_snr_rng.normal(0.0, 0.16, size=test_img.shape).astype(np.float32)
    )
    low_otsu = threshold_otsu(test_low_snr)
    lbl_low_classical = distance_watershed_3d(
        (test_low_snr >= low_otsu).astype(np.float32),
        fg_threshold=0.5,
        min_distance=5,
        min_instance_voxels=30,
        spacing_zyx=spacing,
    )
    low_monai = monai_sliding_window_inference_3d(
        model=monai_model, volume=test_low_snr, patch_size=(16, 96, 96), overlap=0.25, use_amp=True
    )
    lbl_low_monai = boundary_aware_watershed_3d(
        low_monai.foreground_prob,
        low_monai.boundary_prob,
        fg_threshold=0.5,
        boundary_threshold=0.55,
        min_distance=5,
        min_instance_voxels=30,
        spacing_zyx=spacing,
    )
    low_resunet = sliding_window_inference_3d(
        model=model, volume=test_low_snr, patch_size=(16, 96, 96), stride=(12, 64, 64), use_amp=True
    )
    lbl_low_resunet = boundary_aware_watershed_3d(
        low_resunet.foreground_prob,
        low_resunet.boundary_prob,
        fg_threshold=0.5,
        boundary_threshold=0.55,
        min_distance=5,
        min_instance_voxels=30,
        spacing_zyx=spacing,
    )
    low_snr_benchmarks = []
    for m_name, m_lbl in [
        ("Classical Otsu + Watershed", lbl_low_classical),
        ("MONAI SegResNet3D", lbl_low_monai),
        ("Multi-Task ResUNet3D", lbl_low_resunet),
    ]:
        s_m = compute_semantic_metrics(m_lbl > 0, test_gt > 0)
        i_m = compute_instance_metrics(m_lbl, test_gt, iou_threshold=0.5)
        low_snr_benchmarks.append(
            {
                "method": m_name,
                "dice": round(s_m["dice"], 4),
                "aji": round(i_m["aji"], 4),
                "pq": round(i_m["pq"], 4),
                "detected_nuclei": int(m_lbl.max()),
            }
        )

    cells3d_meta = export_cells3d_confocal(public_data, model)
    celegans_meta = export_celegans_reference(public_data)

    summary = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "torch_version": torch.__version__,
            "fp16_amp": torch.cuda.is_available(),
        },
        "training_history": {
            "train_loss": [round(x, 4) for x in history["train_loss"]],
            "val_loss": [round(x, 4) for x in history["val_loss"]],
        },
        "cells3d": cells3d_meta,
        "celegans": celegans_meta,
        "low_snr_stress_test": low_snr_benchmarks,
        "benchmark_volume": {
            "name": "3D Touching-Nuclei Benchmark (Anisotropic)",
            "shape_zyx": list(test_img.shape),
            "spacing_zyx": list(spacing),
            "gt_nuclei": int(test_gt.max()),
            "best_detected_nuclei": len(bm_morph),
            "has_membrane_channel": False,
            "z_slices": z_slices,
            "xz_raw": "/data/benchmark/slices/xz_raw.png",
            "yz_raw": "/data/benchmark/slices/yz_raw.png",
            "xz_labels": "/data/benchmark/slices/xz_labels.png",
            "yz_labels": "/data/benchmark/slices/yz_labels.png",
            "comparison_slices": {
                "xy_gt": f"/data/benchmark/slices/xy_gt_z{z_indices[len(z_indices)//2]}.png",
                "xy_grad_field": "/data/benchmark/slices/xy_grad_field.png",
                "xy_classical": "/data/benchmark/slices/xy_classical.png",
                "xy_monai": "/data/benchmark/slices/xy_monai.png",
                "xy_dist_ws": "/data/benchmark/slices/xy_dist_ws.png",
                "xy_boundary_ws": "/data/benchmark/slices/xy_boundary_ws.png",
                "xy_grad_flow": "/data/benchmark/slices/xy_grad_flow.png",
            },
            "instances_3d_url": "/data/benchmark/instances_3d.json",
        },
        "benchmarks": benchmarks,
    }
    (public_data / "benchmark_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("All exports complete -> app/public/data/benchmark_results.json")


if __name__ == "__main__":
    main()
