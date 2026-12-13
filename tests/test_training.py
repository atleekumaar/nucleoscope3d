"""Smoke tests for Phase 3 multi-task losses and trainer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import extract_instance_boundaries, normalize_intensity
from src.networks import ResUNet3D
from src.training import (
    MultiTaskSegmentationLoss,
    TrainConfig,
    Trainer,
    compute_centroid_gradient_field,
)


class _SyntheticPatchDataset(Dataset):
    def __init__(self, n_samples: int = 2) -> None:
        self.samples = []
        shape = (16, 96, 96)
        zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
        for idx in range(n_samples):
            labels = np.zeros(shape, dtype=np.int32)
            n1 = ((zz - 8) / 4.0) ** 2 + ((yy - (40 + idx * 4)) / 10.0) ** 2 + ((xx - 48) / 10.0) ** 2 <= 1.0
            labels[n1] = 1
            img = np.full(shape, 0.1, dtype=np.float32)
            img[labels > 0] = 0.9
            img = normalize_intensity(img)
            bd = extract_instance_boundaries(labels)
            grad = compute_centroid_gradient_field(labels)
            self.samples.append(
                {
                    "image": torch.from_numpy(img[None, ...]),
                    "foreground": torch.from_numpy((labels > 0).astype(np.float32)[None, ...]),
                    "boundary": torch.from_numpy(bd[None, ...]),
                    "gradient": torch.from_numpy(grad),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def test_smoke_training_pipeline(tmp_path: Path) -> None:
    train_ds = _SyntheticPatchDataset(n_samples=2)
    val_ds = _SyntheticPatchDataset(n_samples=1)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = ResUNet3D(channels=(8, 16, 32, 64), use_attention=True, use_gradient_head=True)
    criterion = MultiTaskSegmentationLoss()
    cfg = TrainConfig.for_mode("smoke", checkpoint_dir=tmp_path / "ckpts")
    trainer = Trainer(model=model, criterion=criterion, config=cfg)

    history = trainer.fit(train_loader, val_loader)
    assert len(history["train_loss"]) == 2
    assert len(history["val_loss"]) == 2
    assert (cfg.checkpoint_dir / "best_model.pt").exists()
