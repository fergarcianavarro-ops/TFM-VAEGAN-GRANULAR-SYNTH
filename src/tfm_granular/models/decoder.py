"""Decodificadores, PostNet y discriminador."""
from __future__ import annotations

import torch
from torch import nn


class TemporalGrainDecoder(nn.Module):
    def __init__(self, dz: int, grain_size: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.grain_size = grain_size
        self.net = nn.Sequential(
            nn.Linear(dz, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, grain_size), nn.Tanh(),
        )

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        batch, grains, dz = z_seq.shape
        return self.net(z_seq.reshape(batch * grains, dz)).reshape(batch, grains, self.grain_size)


class SpectralDecoder(nn.Module):
    def __init__(self, dz: int, grain_size: int) -> None:
        super().__init__()
        self.grain_size = grain_size
        n_bins = grain_size // 2 + 1
        self.mlp = nn.Sequential(
            nn.Linear(dz, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, n_bins), nn.Softplus(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        batch, grains, dz = z.shape
        response = self.mlp(z.reshape(batch * grains, dz))
        noise = torch.rand(batch * grains, self.grain_size, device=z.device, dtype=z.dtype) * 2 - 1
        output = torch.fft.irfft(torch.fft.rfft(noise) * response, n=self.grain_size)
        return torch.tanh(output).reshape(batch, grains, self.grain_size)


class PostNet(nn.Module):
    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, channels, 15, padding=7), nn.Tanh(),
            nn.Conv1d(channels, 1, 15, padding=7),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x.unsqueeze(1)).squeeze(1)


class Discriminator1D(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 15, stride=4, padding=7), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(32, 64, 9, stride=4, padding=4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64, 128, 5, stride=2, padding=2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(128, 1, 3, padding=1),
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.net(wav.unsqueeze(1)).mean(dim=-1).squeeze(1)
