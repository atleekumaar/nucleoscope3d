"""Compact 3D Residual Multi-Task U-Net with optional attention gates and gradient head."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock3D(nn.Module):
    """3D residual convolution block with InstanceNorm and SiLU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.drop = nn.Dropout3d(p=dropout) if dropout > 0.0 else nn.Identity()

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        return self.act(out + residual)


class AttentionGate3D(nn.Module):
    """Lightweight 3D additive attention gate for U-Net skip connections."""

    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int) -> None:
        super().__init__()
        self.w_g = nn.Conv3d(gate_channels, inter_channels, kernel_size=1, bias=False)
        self.w_x = nn.Conv3d(skip_channels, inter_channels, kernel_size=1, bias=False)
        self.psi = nn.Sequential(
            nn.Conv3d(inter_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(gate)
        x1 = self.w_x(skip)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="trilinear", align_corners=False)
        attn = self.psi(self.relu(g1 + x1))
        return skip * attn


class ResUNet3D(nn.Module):
    """Compact 3D Multi-Task Residual U-Net for foreground, boundary, and 3D gradient fields."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: Sequence[int] = (8, 16, 32, 64),
        dropout: float = 0.1,
        use_attention: bool = True,
        use_gradient_head: bool = True,
    ) -> None:
        super().__init__()
        if len(channels) < 2:
            raise ValueError("channels must have at least 2 resolution levels")

        self.channels = tuple(channels)
        self.use_attention = use_attention
        self.use_gradient_head = use_gradient_head

        # Encoder
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_ch = in_channels
        for idx, ch in enumerate(self.channels[:-1]):
            self.encoders.append(ResidualBlock3D(prev_ch, ch, dropout=dropout if idx > 0 else 0.0))
            self.pools.append(nn.MaxPool3d(kernel_size=2, stride=2))
            prev_ch = ch

        # Bottleneck
        self.bottleneck = ResidualBlock3D(prev_ch, self.channels[-1], dropout=dropout)

        # Decoder
        self.upconvs = nn.ModuleList()
        self.attentions = nn.ModuleList()
        self.decoders = nn.ModuleList()

        rev_skips = list(reversed(self.channels[:-1]))
        dec_in = self.channels[-1]
        for skip_ch in rev_skips:
            self.upconvs.append(
                nn.ConvTranspose3d(dec_in, skip_ch, kernel_size=2, stride=2)
            )
            if use_attention:
                self.attentions.append(
                    AttentionGate3D(
                        gate_channels=skip_ch,
                        skip_channels=skip_ch,
                        inter_channels=max(4, skip_ch // 2),
                    )
                )
            self.decoders.append(ResidualBlock3D(skip_ch * 2, skip_ch, dropout=0.0))
            dec_in = skip_ch

        out_ch = self.channels[0]
        # Multi-task prediction heads
        self.foreground_head = nn.Conv3d(out_ch, 1, kernel_size=1)
        self.boundary_head = nn.Conv3d(out_ch, 1, kernel_size=1)
        self.gradient_head = (
            nn.Conv3d(out_ch, 3, kernel_size=1) if use_gradient_head else None
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        skips: list[torch.Tensor] = []
        feat = x
        for enc, pool in zip(self.encoders, self.pools):
            feat = enc(feat)
            skips.append(feat)
            feat = pool(feat)

        feat = self.bottleneck(feat)

        for idx, (up, dec) in enumerate(zip(self.upconvs, self.decoders)):
            skip = skips[-(idx + 1)]
            feat = up(feat)
            if feat.shape[2:] != skip.shape[2:]:
                feat = F.interpolate(feat, size=skip.shape[2:], mode="trilinear", align_corners=False)
            if self.use_attention:
                skip = self.attentions[idx](gate=feat, skip=skip)
            feat = dec(torch.cat([feat, skip], dim=1))

        outputs: dict[str, torch.Tensor] = {
            "foreground": self.foreground_head(feat),
            "boundary": self.boundary_head(feat),
        }
        if self.gradient_head is not None:
            outputs["gradient"] = self.gradient_head(feat)
        return outputs
