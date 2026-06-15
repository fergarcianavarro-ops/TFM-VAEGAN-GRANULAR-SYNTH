"""Encoder granular y dinámica latente."""
from __future__ import annotations

import torch
from torch import nn


class GrainEncoder(nn.Module):
    def __init__(self, grain_size: int, dz: int) -> None:
        super().__init__()
        if grain_size % 8 != 0:
            raise ValueError("grain_size debe ser múltiplo de 8.")
        self.dz = dz
        self.convs = nn.Sequential(
            nn.Conv1d(1, 32, 7, stride=2, padding=3),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, 5, stride=2, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
        )
        flat = 128 * (grain_size // 8)
        self.mu_head = nn.Linear(flat, dz)
        self.logvar_head = nn.Linear(flat, dz)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("La entrada del encoder debe tener forma [B, g, grain_size].")
        batch, grains, length = x.shape
        hidden = self.convs(x.reshape(batch * grains, 1, length)).flatten(1)
        return (
            self.mu_head(hidden).reshape(batch, grains, self.dz),
            self.logvar_head(hidden).reshape(batch, grains, self.dz),
        )


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    if not torch.is_grad_enabled():
        return mu
    return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)


class LatentRNN(nn.Module):
    def __init__(self, dz: int, hidden: int, num_layers: int = 1, residual_scale: float = 0.1) -> None:
        super().__init__()
        self.residual_scale = residual_scale
        self.gru = nn.GRU(dz, hidden, num_layers=num_layers, batch_first=True)
        self.proj = nn.Linear(hidden, dz)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.gru(z)
        return z + self.residual_scale * self.proj(hidden)
