from ..common import *

def _stft_mag(sig, n_fft, hop, win_len):
    window = torch.hann_window(win_len, device=sig.device, dtype=sig.dtype)
    spec = torch.stft(
        sig,
        n_fft=n_fft,
        hop_length=hop,
        win_length=win_len,
        window=window,
        return_complex=True
    )
    return torch.abs(spec).clamp(min=1e-8)


def stft_loss_single(x, xh, n_fft, hop, win_len):
    X = _stft_mag(x, n_fft, hop, win_len)
    Xh = _stft_mag(xh, n_fft, hop, win_len)
    return F.l1_loss(Xh, X) + F.l1_loss(torch.log(Xh), torch.log(X))


def multiscale_stft_loss(x: torch.Tensor, xh: torch.Tensor) -> torch.Tensor:
    scales = [(256, 64, 256), (512, 128, 512), (1024, 256, 1024)]
    losses = [stft_loss_single(x, xh, *s) for s in scales if x.shape[-1] >= s[2]]

    if len(losses) == 0:
        raise ValueError(f"Señal demasiado corta para STFT: T={x.shape[-1]}")

    return sum(losses) / len(losses)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    return kl.mean()


def lsgan_disc_loss(real_scores, fake_scores):
    real_loss = F.mse_loss(real_scores, torch.ones_like(real_scores))
    fake_loss = F.mse_loss(fake_scores, torch.zeros_like(fake_scores))
    return 0.5 * (real_loss + fake_loss)


def lsgan_gen_loss(fake_scores):
    return F.mse_loss(fake_scores, torch.ones_like(fake_scores))


def beta_schedule(epoch, beta_max, warmup):
    if warmup <= 0:
        return beta_max
    progress = min(1.0, max(0.0, epoch / warmup))
    return beta_max * progress


def lambda_adv_schedule(epoch, adv_start, warmup, lam_max):
    if epoch < adv_start:
        return 0.0
    if warmup <= 0:
        return lam_max
    progress = min(1.0, max(0.0, (epoch - adv_start) / warmup))
    return lam_max * progress


def temporal_l1_loss(x: torch.Tensor, xh: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(xh, x)


def rms_loss(x: torch.Tensor, xh: torch.Tensor) -> torch.Tensor:
    rms_x = torch.sqrt(torch.mean(x ** 2, dim=-1) + 1e-8)
    rms_xh = torch.sqrt(torch.mean(xh ** 2, dim=-1) + 1e-8)
    return F.l1_loss(rms_xh, rms_x)


print("Funciones de pérdida definidas.")