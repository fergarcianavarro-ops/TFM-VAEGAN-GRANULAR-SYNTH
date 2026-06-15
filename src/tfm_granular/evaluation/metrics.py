"""Persistencia y visualización de métricas de entrenamiento."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.audio_utils import save_figure


def save_history_csv(history: dict[str, list], path: str | Path) -> str:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    max_len = max((len(values) for values in history.values()), default=0)
    data = {
        key: list(values) + [np.nan] * (max_len - len(values))
        for key, values in history.items()
    }
    pd.DataFrame(data).to_csv(output, index=False)
    return str(output)


def plot_training_curves_from_file(
    metrics_path: str | Path,
    output_path: str | Path,
    beta_warmup: int | None = None,
    adv_start_epoch: int | None = None,
) -> str:
    frame = pd.read_csv(metrics_path)
    if frame.empty:
        raise ValueError(f"El CSV de métricas está vacío: {metrics_path}")
    epochs = np.arange(1, len(frame) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    groups = [
        ("Pérdida total", ["train_total", "val_total"]),
        ("Reconstrucción STFT", ["train_rec", "val_rec"]),
        ("Dominio temporal y RMS", ["train_time", "val_time", "train_rms", "val_rms"]),
        ("Regularización", ["train_kl", "val_kl", "train_gen_adv", "train_disc"]),
    ]
    for ax, (title, columns) in zip(axes.ravel(), groups):
        plotted = False
        for column in columns:
            if column in frame and frame[column].notna().any():
                ax.plot(epochs, frame[column], label=column)
                plotted = True
        if beta_warmup and beta_warmup > 0:
            ax.axvline(beta_warmup, linestyle="--", alpha=0.35, label="fin warmup KL")
        if adv_start_epoch is not None and adv_start_epoch < len(frame):
            ax.axvline(adv_start_epoch + 1, linestyle=":", alpha=0.35, label="inicio GAN")
        ax.set_title(title)
        ax.set_xlabel("Época")
        ax.grid(alpha=0.25)
        if plotted:
            ax.legend(fontsize=8)
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_log_spectrogram(ax, waveform: np.ndarray, sample_rate: int, title: str):
    """Espectrograma logarítmico sin depender de librosa/numba."""
    import torch

    signal = torch.as_tensor(np.asarray(waveform), dtype=torch.float32)
    n_fft = min(512, max(64, 2 ** int(np.floor(np.log2(max(64, len(signal)))))))
    hop = max(1, n_fft // 4)
    window = torch.hann_window(n_fft)
    spectrum = torch.stft(
        signal, n_fft=n_fft, hop_length=hop, win_length=n_fft,
        window=window, return_complex=True
    ).abs().clamp_min(1e-8)
    db = 20.0 * torch.log10(spectrum / spectrum.max().clamp_min(1e-8))
    duration = len(signal) / sample_rate
    image = ax.imshow(
        db.numpy(), origin="lower", aspect="auto",
        extent=[0.0, duration, 0.0, sample_rate / 2.0],
        cmap="magma", vmin=-80, vmax=0
    )
    ax.set_title(title)
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Frecuencia (Hz)")
    return image
