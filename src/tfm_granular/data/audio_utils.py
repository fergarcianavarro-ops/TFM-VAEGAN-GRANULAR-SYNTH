"""Utilidades de entrada/salida y visualización de audio."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch


def to_numpy_1d(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value).squeeze().astype(np.float32)


def save_wav(value, path: str | Path, sr: int = 16000, normalize: bool = True) -> str:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = to_numpy_1d(value)
    if normalize:
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        if peak > 1e-8:
            data = data / peak
    sf.write(output, data, sr)
    return str(output)


def save_figure(fig, path: str | Path, dpi: int = 180, close: bool = True) -> str:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    if close:
        plt.close(fig)
    return str(output)


def audio_stats(value) -> dict[str, float]:
    tensor = torch.as_tensor(value).detach().cpu().float()
    return {
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "mean_abs": float(tensor.abs().mean()),
        "rms": float(torch.sqrt(torch.mean(tensor.square()) + 1e-8)),
    }
