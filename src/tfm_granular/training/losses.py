"""Funciones de pérdida del modelo granular."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _stft_magnitude(signal: torch.Tensor, n_fft: int, hop: int, win_length: int) -> torch.Tensor:
    window = torch.hann_window(win_length, device=signal.device, dtype=signal.dtype)
    return torch.stft(
        signal,
        n_fft=n_fft,
        hop_length=hop,
        win_length=win_length,
        window=window,
        return_complex=True,
    ).abs().clamp_min(1e-8)


def multiscale_stft_loss(real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    scales = [(256, 64, 256), (512, 128, 512), (1024, 256, 1024)]
    valid = [scale for scale in scales if real.shape[-1] >= scale[2]]
    if not valid:
        return F.l1_loss(fake, real)
    losses = []
    for n_fft, hop, win in valid:
        real_mag = _stft_magnitude(real, n_fft, hop, win)
        fake_mag = _stft_magnitude(fake, n_fft, hop, win)
        losses.append(F.l1_loss(fake_mag, real_mag) + F.l1_loss(torch.log(fake_mag), torch.log(real_mag)))
    return torch.stack(losses).mean()


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return (-0.5 * (1 + logvar - mu.square() - logvar.exp())).mean()


def lsgan_disc_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    return 0.5 * (
        F.mse_loss(real_scores, torch.ones_like(real_scores))
        + F.mse_loss(fake_scores, torch.zeros_like(fake_scores))
    )


def lsgan_gen_loss(fake_scores: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(fake_scores, torch.ones_like(fake_scores))


def beta_schedule(epoch: int, beta_max: float, warmup: int) -> float:
    return beta_max if warmup <= 0 else beta_max * min(1.0, max(0.0, epoch / warmup))


def lambda_adv_schedule(epoch: int, adv_start: int, warmup: int, maximum: float) -> float:
    if epoch < adv_start:
        return 0.0
    return maximum if warmup <= 0 else maximum * min(1.0, max(0.0, (epoch - adv_start) / warmup))


def temporal_l1_loss(real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(fake, real)


def rms_loss(real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    real_rms = torch.sqrt(real.square().mean(dim=-1) + 1e-8)
    fake_rms = torch.sqrt(fake.square().mean(dim=-1) + 1e-8)
    return F.l1_loss(fake_rms, real_rms)
