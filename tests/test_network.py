"""Unit and GPU VRAM tests for Phase 2 ResUNet3D architecture."""

from __future__ import annotations

import pytest
import torch

from src.networks import ResUNet3D


def test_resunet3d_forward_cpu() -> None:
    model = ResUNet3D(
        in_channels=1,
        channels=(8, 16, 32, 64),
        use_attention=True,
        use_gradient_head=True,
    )
    x = torch.randn(1, 1, 16, 96, 96)
    out = model(x)

    assert set(out.keys()) == {"foreground", "boundary", "gradient"}
    assert out["foreground"].shape == (1, 1, 16, 96, 96)
    assert out["boundary"].shape == (1, 1, 16, 96, 96)
    assert out["gradient"].shape == (1, 3, 16, 96, 96)

    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 500_000  # Lightweight compared to NucVerse3D's ~30M+ params


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_resunet3d_fp16_vram_budget() -> None:
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    model = ResUNet3D(
        in_channels=1,
        channels=(8, 16, 32, 64),
        use_attention=True,
        use_gradient_head=True,
    ).to(device)
    x = torch.randn(1, 1, 16, 96, 96, device=device)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(x)
        loss = out["foreground"].mean() + out["boundary"].mean() + out["gradient"].mean()
    loss.backward()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    # Must fit comfortably inside 6 GB (6141 MiB) laptop GPU
    assert peak_mb < 1500.0
