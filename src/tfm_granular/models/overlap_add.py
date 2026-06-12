from ..common import *

def overlap_add(grains: torch.Tensor, hop_size: int) -> torch.Tensor:
    """
    Reconstruye waveform desde granos mediante overlap-add.
    La ventana Hann se aplica aquí, no durante la extracción.
    """
    B, g, N = grains.shape
    T = hop_size * (g - 1) + N

    window = torch.hann_window(N, device=grains.device, dtype=grains.dtype)

    output = torch.zeros(B, T, device=grains.device, dtype=grains.dtype)
    norm = torch.zeros(B, T, device=grains.device, dtype=grains.dtype)

    for i in range(g):
        s = i * hop_size
        e = s + N
        output[:, s:e] += grains[:, i, :] * window
        norm[:, s:e] += window

    return output / norm.clamp(min=1e-8)


dummy = torch.randn(4, G, GRAIN_SIZE)
wav = overlap_add(dummy, HOP_SIZE)
assert wav.shape == (4, T_SIGNAL), f"Error: {wav.shape}"
print(f"overlap_add OK → {wav.shape}")