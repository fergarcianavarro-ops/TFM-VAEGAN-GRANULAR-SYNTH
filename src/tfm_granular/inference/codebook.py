"""Construcción de un codebook latente desde un DataLoader."""
from __future__ import annotations

from pathlib import Path

import torch


@torch.no_grad()
def build_codebook(model, dataloader, device: str = "cpu", save_path: str | Path | None = None) -> torch.Tensor:
    model = model.to(device).eval()
    chunks = []
    for batch in dataloader:
        batch = batch.to(device)
        mu, _ = model.encode(batch)
        chunks.append(mu.reshape(-1, mu.shape[-1]).cpu())
    if not chunks:
        raise ValueError("No se pudo construir el codebook: DataLoader vacío.")
    codebook = torch.cat(chunks, dim=0)
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(codebook, path)
    return codebook
