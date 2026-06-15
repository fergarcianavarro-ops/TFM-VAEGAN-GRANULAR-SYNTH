"""Exportación de pares original/reconstrucción para evaluación cualitativa."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..data.audio_utils import save_figure, save_wav, to_numpy_1d
from ..models.overlap_add import overlap_add
from .metrics import plot_log_spectrogram


@torch.no_grad()
def reconstruct_val(
    lightning_model,
    datamodule,
    output_dir: str | Path,
    plot_dir: str | Path,
    sample_rate: int,
    hop_size: int,
    n_examples: int = 4,
    use_mu_for_recon: bool | None = None,
) -> list[dict[str, str]]:
    datamodule.setup()
    batch = next(iter(datamodule.val_dataloader()))[:n_examples].to(lightning_model.device)
    model = lightning_model.model
    model.eval()
    use_mu = lightning_model.hparams.use_mu_for_recon if use_mu_for_recon is None else use_mu_for_recon
    real = overlap_add(batch, hop_size)
    fake, _, _ = model(
        batch,
        use_rnn=lightning_model.hparams.use_rnn,
        apply_postnet=lightning_model.hparams.use_postnet,
        use_mu_for_recon=use_mu,
    )
    length = min(real.shape[-1], fake.shape[-1])
    real, fake = real[..., :length].cpu(), fake[..., :length].cpu()
    audio_root, figure_root = Path(output_dir), Path(plot_dir)
    records = []
    for index in range(real.shape[0]):
        original_path = audio_root / f"sample_{index + 1:02d}_original.wav"
        reconstruction_path = audio_root / f"sample_{index + 1:02d}_reconstruction.wav"
        save_wav(real[index], original_path, sample_rate)
        save_wav(fake[index], reconstruction_path, sample_rate)

        original = to_numpy_1d(real[index])
        reconstruction = to_numpy_1d(fake[index])
        fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
        time = np.arange(length) / sample_rate
        axes[0, 0].plot(time, original, linewidth=0.7)
        axes[0, 0].set_title("Original")
        axes[0, 1].plot(time, reconstruction, linewidth=0.7)
        axes[0, 1].set_title("Reconstrucción")
        image_a = plot_log_spectrogram(axes[1, 0], original, sample_rate, "Espectrograma original")
        plot_log_spectrogram(axes[1, 1], reconstruction, sample_rate, "Espectrograma reconstrucción")
        fig.colorbar(image_a, ax=axes[1, :].tolist(), shrink=0.8, label="dB")
        figure_path = figure_root / f"sample_{index + 1:02d}_comparison.png"
        save_figure(fig, figure_path)
        records.append(
            {
                "original": str(original_path),
                "reconstruction": str(reconstruction_path),
                "figure": str(figure_path),
            }
        )
    return records
