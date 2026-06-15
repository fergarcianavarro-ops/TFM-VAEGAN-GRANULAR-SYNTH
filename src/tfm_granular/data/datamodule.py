"""PyTorch Lightning DataModule del proyecto."""
from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader, random_split
import pytorch_lightning as pl

from .dataset import AudioFileGrainDataset, SyntheticGrainDataset


class GranularDataModule(pl.LightningDataModule):
    def __init__(
        self,
        grain_size: int,
        hop_size: int,
        g: int,
        sample_rate: int,
        batch_size: int,
        val_fraction: float,
        use_synthetic: bool = True,
        num_samples: int = 2000,
        audio_dir: Optional[str] = None,
        max_files: Optional[int] = None,
        stride_seqs: Optional[int] = None,
        num_workers: int = 0,
        seed: int = 42,
        families: Optional[list[str]] = None,
        sources: Optional[list[str]] = None,
    ) -> None:
        super().__init__()
        if not 0.0 < val_fraction < 1.0:
            raise ValueError("val_fraction debe estar entre 0 y 1.")
        self.grain_size = grain_size
        self.hop_size = hop_size
        self.g = g
        self.sample_rate = sample_rate
        self.batch_size = batch_size
        self.val_fraction = val_fraction
        self.use_synthetic = use_synthetic
        self.num_samples = num_samples
        self.audio_dir = audio_dir
        self.max_files = max_files
        self.stride_seqs = stride_seqs
        self.num_workers = num_workers
        self.seed = seed
        self.families = families
        self.sources = sources
        self.train_ds = None
        self.val_ds = None

    def setup(self, stage: str | None = None) -> None:
        if self.train_ds is not None and self.val_ds is not None:
            return
        if self.use_synthetic:
            full = SyntheticGrainDataset(
                num_samples=self.num_samples,
                sample_rate=self.sample_rate,
                grain_size=self.grain_size,
                hop_size=self.hop_size,
                g=self.g,
                seed=self.seed,
            )
        else:
            if not self.audio_dir:
                raise ValueError("audio_dir es obligatorio cuando use_synthetic=False.")
            full = AudioFileGrainDataset(
                audio_dir=self.audio_dir,
                grain_size=self.grain_size,
                hop_size=self.hop_size,
                g=self.g,
                sample_rate=self.sample_rate,
                max_files=self.max_files,
                stride_seqs=self.stride_seqs,
                families=self.families,
                sources=self.sources,
            )
        n_val = max(1, int(round(len(full) * self.val_fraction)))
        n_train = len(full) - n_val
        if n_train < 1:
            raise ValueError("El dataset necesita al menos dos secuencias.")
        self.train_ds, self.val_ds = random_split(
            full, [n_train, n_val], generator=torch.Generator().manual_seed(self.seed)
        )
        print(f"Dataset: {len(full)} secuencias | train={n_train} | val={n_val}")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
        )


def build_datamodule_from_config(cfg: dict) -> GranularDataModule:
    return GranularDataModule(
        grain_size=cfg["grain_size"],
        hop_size=cfg["hop_size"],
        g=cfg["g"],
        sample_rate=cfg["sample_rate"],
        batch_size=cfg["batch_size"],
        val_fraction=cfg["val_fraction"],
        use_synthetic=cfg["use_synthetic_dataset"],
        num_samples=cfg["num_synthetic"],
        audio_dir=cfg["nsynth_audio_dir"],
        max_files=cfg["max_files_nsynth"],
        stride_seqs=cfg["stride_seqs"],
        num_workers=cfg["num_workers"],
        seed=cfg["seed"],
        families=cfg.get("nsynth_families"),
        sources=cfg.get("nsynth_sources"),
    )
