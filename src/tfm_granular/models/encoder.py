from ..common import *

class GrainEncoder(nn.Module):
    """
    Encoder VAE por grano.
    Entrada: (B, g, grain_size)
    Salida: mu/logvar (B, g, dz)
    """

    def __init__(self, grain_size: int, dz: int):
        super().__init__()
        self.grain_size = grain_size
        self.dz = dz

        self.convs = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
        )

        flat = 128 * (grain_size // 8)
        self.mu_head = nn.Linear(flat, dz)
        self.logvar_head = nn.Linear(flat, dz)

    def forward(self, x: torch.Tensor):
        B, g, L = x.shape
        h = x.reshape(B * g, 1, L)
        h = self.convs(h).flatten(1)

        mu = self.mu_head(h).reshape(B, g, self.dz)
        logvar = self.logvar_head(h).reshape(B, g, self.dz)

        return mu, logvar


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    Reparametrización VAE.
    En evaluación/no_grad devuelve mu.
    """
    if not torch.is_grad_enabled():
        return mu

    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)

    return mu + eps * std


class LatentRNN(nn.Module):
    """
    GRU residual para trayectorias temporales latentes.
    """

    def __init__(self, dz: int, hidden: int, num_layers: int = 1, residual_scale: float = 0.1):
        super().__init__()
        self.residual_scale = residual_scale
        self.gru = nn.GRU(dz, hidden, num_layers=num_layers, batch_first=True)
        self.proj = nn.Linear(hidden, dz)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(z)
        delta = self.proj(h)
        return z + self.residual_scale * delta