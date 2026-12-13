"""Multi-task 3D segmentation losses (Dice, BCE, Boundary, and 3D Gradient Field)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_centroid_gradient_field(labels: np.ndarray) -> np.ndarray:
    """Compute unit 3D vector field (3, Z, Y, X) pointing toward each nucleus centroid."""
    if labels.ndim != 3:
        raise ValueError(f"Expected 3D labels, got shape {labels.shape}")

    grad = np.zeros((3, *labels.shape), dtype=np.float32)
    instance_ids = np.unique(labels)
    for inst_id in instance_ids:
        if inst_id == 0:
            continue
        coords = np.argwhere(labels == inst_id)
        if coords.shape[0] == 0:
            continue
        centroid = coords.mean(axis=0)
        dz = centroid[0] - coords[:, 0]
        dy = centroid[1] - coords[:, 1]
        dx = centroid[2] - coords[:, 2]
        norm = np.sqrt(dz**2 + dy**2 + dx**2) + 1e-6
        grad[0, coords[:, 0], coords[:, 1], coords[:, 2]] = dz / norm
        grad[1, coords[:, 0], coords[:, 1], coords[:, 2]] = dy / norm
        grad[2, coords[:, 0], coords[:, 1], coords[:, 2]] = dx / norm
    return grad


class DiceLoss(nn.Module):
    """Soft 3D binary Dice loss operating on logits."""

    def __init__(self, smooth: float = 1e-5) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = tuple(range(1, probs.ndim))
        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class BoundaryLoss(nn.Module):
    """Class-imbalance-aware boundary loss combining Dice and weighted BCE."""

    def __init__(self, pos_weight: float = 4.0, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.pos_weight = pos_weight
        self.bce_weight = bce_weight
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pw = torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
        dice = self.dice(logits, targets)
        return self.bce_weight * bce + (1.0 - self.bce_weight) * dice


class GradientFieldLoss(nn.Module):
    """Masked MSE loss on 3D centroid-direction vectors (inspired by NucVerse3D)."""

    def forward(
        self,
        pred_grad: torch.Tensor,
        target_grad: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = fg_mask.expand_as(pred_grad)
        denom = mask.sum().clamp_min(1.0)
        sq_err = ((pred_grad - target_grad) ** 2) * mask
        return sq_err.sum() / denom


class MultiTaskSegmentationLoss(nn.Module):
    """Configurable weighted multi-task objective for foreground, boundary, and gradient."""

    def __init__(
        self,
        fg_dice_weight: float = 1.0,
        fg_bce_weight: float = 0.5,
        boundary_weight: float = 1.0,
        gradient_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.fg_dice_weight = fg_dice_weight
        self.fg_bce_weight = fg_bce_weight
        self.boundary_weight = boundary_weight
        self.gradient_weight = gradient_weight

        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.boundary_loss = BoundaryLoss()
        self.gradient_loss = GradientFieldLoss()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        fg_target = targets["foreground"]
        bd_target = targets["boundary"]

        loss_fg_dice = self.dice(outputs["foreground"], fg_target)
        loss_fg_bce = self.bce(outputs["foreground"], fg_target)
        loss_bd = self.boundary_loss(outputs["boundary"], bd_target)

        total = (
            self.fg_dice_weight * loss_fg_dice
            + self.fg_bce_weight * loss_fg_bce
            + self.boundary_weight * loss_bd
        )
        metrics = {
            "fg_dice": float(loss_fg_dice.detach()),
            "fg_bce": float(loss_fg_bce.detach()),
            "boundary": float(loss_bd.detach()),
        }

        if "gradient" in outputs and "gradient" in targets:
            loss_grad = self.gradient_loss(outputs["gradient"], targets["gradient"], fg_target)
            total = total + self.gradient_weight * loss_grad
            metrics["gradient"] = float(loss_grad.detach())

        metrics["total"] = float(total.detach())
        return total, metrics
