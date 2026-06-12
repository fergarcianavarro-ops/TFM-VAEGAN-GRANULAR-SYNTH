from ..common import *

class TemporalGrainDecoder(nn.Module):
    """
    Decoder temporal baseline:
    z_i → grano directamente en dominio temporal.
    """

    def __init__(self, dz: int, grain_size: int, hidden_dim: int = 512):
        super().__init__()
        self.grain_size = grain_size
        self.net = nn.Sequential(
            nn.Linear(dz, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, grain_size),
        )

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        B, g, dz = z_seq.shape
        z = z_seq.reshape(B * g, dz)
        grains = self.net(z)
        grains = torch.tanh(grains)
        return grains.reshape(B, g, self.grain_size)


class SpectralDecoder(nn.Module):
    """
    Decoder espectral simple.
    z_i → filtro espectral; ruido → rFFT → filtrado → iFFT.
    """

    def __init__(self, dz: int, grain_size: int):
        super().__init__()
        self.grain_size = grain_size
        self.n_bins = grain_size // 2 + 1
        self.mlp = nn.Sequential(
            nn.Linear(dz, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, self.n_bins),
            nn.Softplus()
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, g, _ = z.shape
        z_flat = z.reshape(B * g, -1)
        H = self.mlp(z_flat)

        noise = torch.rand(B * g, self.grain_size, device=z.device, dtype=z.dtype) * 2.0 - 1.0
        spec = torch.fft.rfft(noise, n=self.grain_size)
        filtered = spec * H
        grains = torch.fft.irfft(filtered, n=self.grain_size)
        grains = torch.tanh(grains)

        return grains.reshape(B, g, self.grain_size)


class PostNet(nn.Module):
    """
    Refinamiento ligero de waveform con conexión residual.
    """

    def __init__(self, channels: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=15, padding=7),
            nn.Tanh(),
            nn.Conv1d(channels, 1, kernel_size=15, padding=7),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        correction = self.net(x.unsqueeze(1)).squeeze(1)
        return x + correction


class Discriminator1D(nn.Module):
    """
    Discriminador Conv1D sencillo. Sin sigmoid porque se usa LSGAN.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(32, 64, kernel_size=9, stride=4, padding=4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(128, 1, kernel_size=3, padding=1),
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        scores = self.net(wav.unsqueeze(1))
        return scores.mean(dim=-1).squeeze(1)