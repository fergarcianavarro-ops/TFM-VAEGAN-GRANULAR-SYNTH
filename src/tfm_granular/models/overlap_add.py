"""Reconstrucción de waveform por overlap-add."""
from __future__ import annotations

import torch


def overlap_add(grains: torch.Tensor, hop_size: int) -> torch.Tensor:
    if grains.ndim != 3:
        raise ValueError("grains debe tener forma [B, g, grain_size].")
    if hop_size <= 0:
        raise ValueError("hop_size debe ser positivo.")
    batch, n_grains, grain_size = grains.shape
    output_length = hop_size * (n_grains - 1) + grain_size
    window = torch.hann_window(grain_size, periodic=False, device=grains.device, dtype=grains.dtype)
    output = grains.new_zeros(batch, output_length)
    norm = grains.new_zeros(batch, output_length)
    for index in range(n_grains):
        start = index * hop_size
        end = start + grain_size
        output[:, start:end] += grains[:, index] * window
        norm[:, start:end] += window
    return output / norm.clamp_min(1e-6)
