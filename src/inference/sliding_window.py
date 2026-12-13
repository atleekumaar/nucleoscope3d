"""FP16 3D sliding-window inference with Hann-window blending and VRAM measurement."""

from __future__ import annotations

from dataclasses import dataclass
import time

from monai.inferers import SlidingWindowInferer
import numpy as np
import torch
import torch.nn as nn

from src.data.patch_extraction import _compute_axis_starts, _pad_to_min_shape


@dataclass(frozen=True)
class InferenceResult:
    """Outputs and hardware telemetry from 3D sliding-window inference."""

    foreground_prob: np.ndarray
    boundary_prob: np.ndarray
    gradient_field: np.ndarray | None
    latency_ms: float
    peak_vram_mb: float


def _make_blend_window(patch_size: tuple[int, int, int]) -> np.ndarray:
    """Create a smooth 3D Hann blending window with positive floor to avoid zero weights."""
    wz = np.hanning(patch_size[0])
    wy = np.hanning(patch_size[1])
    wx = np.hanning(patch_size[2])
    win = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
    win = np.maximum(win, 0.05).astype(np.float32)
    return win


@torch.no_grad()
def sliding_window_inference_3d(
    model: nn.Module,
    volume: np.ndarray,
    patch_size: tuple[int, int, int] = (16, 96, 96),
    stride: tuple[int, int, int] = (12, 64, 64),
    use_amp: bool = True,
    device: torch.device | None = None,
) -> InferenceResult:
    """Run memory-efficient 3D sliding-window inference on a normalized (Z, Y, X) volume."""
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume.shape}")

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.eval()

    orig_shape = volume.shape
    padded = _pad_to_min_shape(volume.astype(np.float32, copy=False), patch_size, mode="reflect")
    pz, py, px = patch_size
    sz, sy, sx = stride

    z_starts = _compute_axis_starts(padded.shape[0], pz, sz)
    y_starts = _compute_axis_starts(padded.shape[1], py, sy)
    x_starts = _compute_axis_starts(padded.shape[2], px, sx)

    blend = _make_blend_window(patch_size)
    fg_acc = np.zeros(padded.shape, dtype=np.float32)
    bd_acc = np.zeros(padded.shape, dtype=np.float32)
    w_acc = np.zeros(padded.shape, dtype=np.float32)
    grad_acc: np.ndarray | None = None

    amp_enabled = use_amp and dev.type == "cuda"
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()

    for z in z_starts:
        for y in y_starts:
            for x in x_starts:
                patch = padded[z : z + pz, y : y + py, x : x + px]
                tensor = torch.from_numpy(patch[None, None, ...]).to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    out = model(tensor)
                    fg = torch.sigmoid(out["foreground"]).squeeze(0).squeeze(0)
                    bd = torch.sigmoid(out["boundary"]).squeeze(0).squeeze(0)
                    grad = out.get("gradient")
                    if grad is not None:
                        grad = grad.squeeze(0)

                fg_np = fg.float().cpu().numpy()
                bd_np = bd.float().cpu().numpy()

                fg_acc[z : z + pz, y : y + py, x : x + px] += fg_np * blend
                bd_acc[z : z + pz, y : y + py, x : x + px] += bd_np * blend
                w_acc[z : z + pz, y : y + py, x : x + px] += blend

                if grad is not None:
                    if grad_acc is None:
                        grad_acc = np.zeros((3, *padded.shape), dtype=np.float32)
                    grad_np = grad.float().cpu().numpy()
                    grad_acc[:, z : z + pz, y : y + py, x : x + px] += grad_np * blend[None, ...]

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
        torch.cuda.empty_cache()
    else:
        peak_vram_mb = 0.0

    latency_ms = (time.perf_counter() - t0) * 1000.0

    safe_w = np.maximum(w_acc, 1e-6)
    oz, oy, ox = orig_shape
    fg_prob = (fg_acc / safe_w)[:oz, :oy, :ox]
    bd_prob = (bd_acc / safe_w)[:oz, :oy, :ox]
    grad_out = (grad_acc / safe_w[None, ...])[:, :oz, :oy, :ox] if grad_acc is not None else None

    return InferenceResult(
        foreground_prob=fg_prob,
        boundary_prob=bd_prob,
        gradient_field=grad_out,
        latency_ms=float(latency_ms),
        peak_vram_mb=float(peak_vram_mb),
    )


@torch.no_grad()
def monai_sliding_window_inference_3d(
    model: nn.Module,
    volume: np.ndarray,
    patch_size: tuple[int, int, int] = (16, 96, 96),
    overlap: float = 0.25,
    use_amp: bool = True,
    device: torch.device | None = None,
) -> InferenceResult:
    """Run MONAI SlidingWindowInferer with FP16 AMP and Gaussian patch blending."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.eval()

    inferer = SlidingWindowInferer(
        roi_size=patch_size,
        sw_batch_size=1,
        overlap=overlap,
        mode="gaussian",
    )

    vol_t = torch.from_numpy(volume.astype(np.float32, copy=False)[None, None, ...]).to(dev)
    amp_enabled = use_amp and dev.type == "cuda"
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()

    def _predictor(x: torch.Tensor) -> torch.Tensor:
        out = model(x)
        return torch.cat([torch.sigmoid(out["foreground"]), torch.sigmoid(out["boundary"])], dim=1)

    with torch.amp.autocast("cuda", enabled=amp_enabled):
        preds = inferer(vol_t, _predictor)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
        torch.cuda.empty_cache()
    else:
        peak_vram_mb = 0.0

    latency_ms = (time.perf_counter() - t0) * 1000.0
    preds_np = preds.squeeze(0).float().cpu().numpy()
    return InferenceResult(
        foreground_prob=preds_np[0],
        boundary_prob=preds_np[1],
        gradient_field=None,
        latency_ms=float(latency_ms),
        peak_vram_mb=float(peak_vram_mb),
    )
