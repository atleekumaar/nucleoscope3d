"""Hugging Face Spaces Gradio app for live 3D .tif nuclear segmentation."""

from __future__ import annotations

from pathlib import Path
import tempfile

import gradio as gr
import numpy as np
from PIL import Image
import torch

from src.data import export_fiji_roi_csv, export_ome_tiff, load_volume, normalize_intensity
from src.evaluation import classify_nuclear_phenotypes, extract_instance_morphology
from src.inference import sliding_window_inference_3d
from src.networks import ResUNet3D
from src.postprocessing import boundary_aware_watershed_3d

_MODEL: ResUNet3D | None = None


def _get_model() -> ResUNet3D:
    global _MODEL
    if _MODEL is None:
        model = ResUNet3D(channels=(8, 16, 32, 64), use_attention=True, use_gradient_head=True)
        ckpt_path = Path("models/resunet/best_model.pt")
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
        _MODEL = model
    return _MODEL


def segment_3d_tiff(tiff_file: str, boundary_threshold: float = 0.55) -> tuple[Image.Image, str, str, str]:
    vol = load_volume(tiff_file, is_label=False)
    norm = normalize_intensity(vol.array)
    model = _get_model()

    res = sliding_window_inference_3d(
        model=model, volume=norm, patch_size=(16, 96, 96), stride=(12, 64, 64), use_amp=True
    )
    labels = boundary_aware_watershed_3d(
        res.foreground_prob,
        res.boundary_prob,
        fg_threshold=0.5,
        boundary_threshold=boundary_threshold,
        min_instance_voxels=30,
        spacing_zyx=vol.spacing_zyx,
    )

    morph = extract_instance_morphology(labels, spacing_zyx=vol.spacing_zyx)
    phenos = classify_nuclear_phenotypes(labels, norm, spacing_zyx=vol.spacing_zyx)
    mitotic_count = sum(1 for p in phenos if p["cell_cycle_state"] == "mitotic_condensed")

    tmp_dir = Path(tempfile.mkdtemp())
    ome_path = export_ome_tiff(labels, tmp_dir / "nucleoscope3d_labels.ome.tif", spacing_zyx=vol.spacing_zyx)
    csv_path = export_fiji_roi_csv(morph, tmp_dir / "nucleoscope3d_fiji_rois.csv")

    z_mid = norm.shape[0] // 2
    raw_rgb = np.stack([norm[z_mid] * 255] * 3, axis=-1).astype(np.uint8)
    lbl_slice = labels[z_mid]
    overlay = raw_rgb.copy()
    overlay[lbl_slice > 0] = [0, 229, 255]
    combined = np.concatenate([raw_rgb, overlay], axis=1)

    summary = (
        f"Volume Shape (Z,Y,X): {vol.array.shape}\n"
        f"Voxel Spacing (µm): {vol.spacing_zyx}\n"
        f"Detected 3D Nuclei: {len(morph)}\n"
        f"Mitotic/Condensed Candidates: {mitotic_count}\n"
        f"Latency: {res.latency_ms:.1f} ms | Peak VRAM: {res.peak_vram_mb:.2f} MB"
    )
    return Image.fromarray(combined), summary, str(ome_path), str(csv_path)


demo = gr.Interface(
    fn=segment_3d_tiff,
    inputs=[
        gr.File(label="Upload 3D Fluorescence TIFF (.tif / .ome.tif)", type="filepath"),
        gr.Slider(0.3, 0.8, value=0.55, step=0.05, label="Boundary Threshold"),
    ],
    outputs=[
        gr.Image(label="Mid-Z Raw (Left) vs Segmented Overlay (Right)"),
        gr.Textbox(label="Quantitative Microscopy Summary", lines=5),
        gr.File(label="Download OME-TIFF Instance Labels"),
        gr.File(label="Download Fiji/ImageJ ROI CSV"),
    ],
    title="NucleoScope3D — Live 3D Nuclear Instance Segmentation",
    description="Upload a 3D fluorescence TIFF stack to segment nuclei with FP16 ResUNet3D + Boundary-Aware 3D Watershed.",
)

if __name__ == "__main__":
    demo.launch()
