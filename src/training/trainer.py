"""Memory-efficient 3D trainer with AdamW, FP16 AMP, gradient accumulation, and early stopping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn

from .losses import MultiTaskSegmentationLoss

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional dependency
    SummaryWriter = None  # type: ignore[assignment]


@dataclass
class TrainConfig:
    """Configuration supporting smoke-test, small experimental, and full training modes."""

    mode: str = "smoke"  # "smoke" | "small" | "full"
    epochs: int = 2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_accum_steps: int = 1
    use_amp: bool = True
    early_stopping_patience: int = 10
    checkpoint_dir: Path = Path("models")
    log_dir: Path | None = None

    @classmethod
    def for_mode(cls, mode: str, checkpoint_dir: Path = Path("models")) -> "TrainConfig":
        if mode == "smoke":
            return cls(mode="smoke", epochs=2, grad_accum_steps=1, early_stopping_patience=2, checkpoint_dir=checkpoint_dir)
        if mode == "small":
            return cls(mode="small", epochs=15, grad_accum_steps=2, early_stopping_patience=5, checkpoint_dir=checkpoint_dir)
        if mode == "full":
            return cls(mode="full", epochs=100, grad_accum_steps=4, early_stopping_patience=15, checkpoint_dir=checkpoint_dir)
        raise ValueError(f"Unknown training mode: {mode}")


class Trainer:
    """PyTorch 3D trainer designed for 6 GB VRAM GPUs."""

    def __init__(
        self,
        model: nn.Module,
        criterion: MultiTaskSegmentationLoss,
        config: TrainConfig,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.config = config

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.amp_enabled = config.use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.writer = (
            SummaryWriter(log_dir=str(config.log_dir))
            if (config.log_dir is not None and SummaryWriter is not None)
            else None
        )

    def _move_batch(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = batch["image"].to(self.device, non_blocking=True)
        targets = {
            k: v.to(self.device, non_blocking=True)
            for k, v in batch.items()
            if k != "image"
        }
        return x, targets

    def train_epoch(self, loader: Iterable[dict[str, torch.Tensor]]) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps = 0

        for step_idx, batch in enumerate(loader, start=1):
            x, targets = self._move_batch(batch)
            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                outputs = self.model(x)
                loss, _ = self.criterion(outputs, targets)
                scaled_loss = loss / max(1, self.config.grad_accum_steps)

            self.scaler.scale(scaled_loss).backward()

            if step_idx % self.config.grad_accum_steps == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.detach())
            steps += 1

        if steps > 0 and steps % self.config.grad_accum_steps != 0:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

        return running_loss / max(1, steps)

    @torch.no_grad()
    def validate_epoch(self, loader: Iterable[dict[str, torch.Tensor]]) -> float:
        self.model.eval()
        running_loss = 0.0
        steps = 0
        for batch in loader:
            x, targets = self._move_batch(batch)
            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                outputs = self.model(x)
                loss, _ = self.criterion(outputs, targets)
            running_loss += float(loss.detach())
            steps += 1
        return running_loss / max(1, steps)

    def fit(
        self,
        train_loader: Iterable[dict[str, torch.Tensor]],
        val_loader: Iterable[dict[str, torch.Tensor]],
    ) -> dict[str, list[float]]:
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt = self.config.checkpoint_dir / "best_model.pt"

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        patience_counter = 0

        for epoch in range(1, self.config.epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate_epoch(val_loader)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if self.writer is not None:
                self.writer.add_scalar("Loss/train", train_loss, epoch)
                self.writer.add_scalar("Loss/val", val_loss, epoch)

            if val_loss < best_val:
                best_val = val_loss
                patience_counter = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "val_loss": val_loss,
                    },
                    best_ckpt,
                )
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stopping_patience:
                    break

        if self.writer is not None:
            self.writer.close()
        return history
