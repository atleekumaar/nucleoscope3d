"""Unit tests for Phase 7 sliding-window 3D inference."""

from __future__ import annotations

import numpy as np
import torch

from src.inference import sliding_window_inference_3d
from src.networks import ResUNet3D


def test_sliding_window_inference_3d() -> None:
    model = ResUNet3D(channels=(8, 16, 32, 64), use_attention=True, use_gradient_head=True)
    vol = np.random.default_rng(1).uniform(0.0, 1.0, size=(20, 110, 110)).astype(np.float32)

    res = sliding_window_inference_3d(
        model=model,
        volume=vol,
        patch_size=(16, 96, 96),
        stride=(12, 64, 64),
        use_amp=True,
    )
    assert res.foreground_prob.shape == vol.shape
    assert res.boundary_prob.shape == vol.shape
    assert res.gradient_field is not None
    assert res.gradient_field.shape == (3, *vol.shape)
    assert 0.0 <= float(res.foreground_prob.min()) <= float(res.foreground_prob.max()) <= 1.0
    assert res.latency_ms > 0.0
    if torch.cuda.is_available():
        assert res.peak_vram_mb > 0.0
        assert res.peak_vram_mb < 1500.0
