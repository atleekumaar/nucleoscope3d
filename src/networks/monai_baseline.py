"""MONAI SegResNet 3D baseline wrapper returning foreground and boundary logits."""

from __future__ import annotations

from monai.networks.nets import SegResNet
import torch
import torch.nn as nn


class MonaiSegResNet3D(nn.Module):
    """MONAI SegResNet 3D configured for 6 GB VRAM (init_filters=8) with dual heads."""

    def __init__(self, init_filters: int = 8) -> None:
        super().__init__()
        self.backbone = SegResNet(
            spatial_dims=3,
            init_filters=init_filters,
            in_channels=1,
            out_channels=2,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.backbone(x)
        return {
            "foreground": logits[:, 0:1],
            "boundary": logits[:, 1:2],
        }
