"""Síntesis granular a partir de un codebook latente."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..data.audio_utils import save_figure, save_wav, to_numpy_1d
from ..evaluation.metrics import plot_log_spectrogram
from ..models.overlap_add import overlap_add

SYNTH_CONFIGS = {
    "oklou_like": {
        "duration_seconds": 5.0,
        "segment_length": 16,
        "jitter": 0.02,
        "use_rnn": True,
        "apply_postnet": True,
        "description": "Textura suave, aérea y granular.",
    },
    "smooth_pad": {
        "duration_seconds": 5.0,
        "segment_length": 32,
        "jitter": 0.01,
        "use_rnn": True,
        "apply_postnet": True,
        "description": "Pad granular con evolución lenta.",
    },
    "chaotic_grains": {
        "duration_seconds": 4.0,
        "segment_length": 4,
        "jitter": 0.20,
        "use_rnn": False,
        "apply_postnet": False,
        "description": "Granularidad caótica con saltos bruscos.",
    },
}


def interpolate_trajectory(
    codebook: torch.Tensor,
    n_grains: int,
    segment_length: int = 32,
    jitter: float = 0.05,
    seed: Optional[int] = None,
) -> torch.Tensor:
    if len(codebook) == 0:
        raise ValueError("El codebook está vacío.")
    generator = torch.Generator(device=codebook.device)
    if seed is not None:
        generator.manual_seed(seed)
    segment_length = max(1, int(segment_length))
    n_control = math.ceil(n_grains / segment_length) + 1
    indices = torch.randint(0, len(codebook), (n_control,), generator=generator, device=codebook.device)
    controls = codebook[indices]
    trajectory = []
    for index in range(n_control - 1):
        for step in range(segment_length):
            alpha = step / max(1, segment_length - 1)
            trajectory.append((1 - alpha) * controls[index] + alpha * controls[index + 1])
    result = torch.stack(trajectory[:n_grains])
    if jitter > 0:
        noise = torch.randn(result.shape, generator=generator, device=result.device, dtype=result.dtype)
        result = result + jitter * noise
    return result.unsqueeze(0)


@torch.no_grad()
def synthesize_from_codebook(
    model,
    codebook: torch.Tensor,
    duration_seconds: float,
    sample_rate: int,
    grain_size: int,
    hop_size: int,
    g: int,
    segment_length: int = 32,
    jitter: float = 0.05,
    use_rnn: bool = True,
    apply_postnet: bool = True,
    device: str = "cpu",
    seed: Optional[int] = None,
) -> torch.Tensor:
    model = model.to(device).eval()
    codebook = codebook.to(device)
    total_samples = int(duration_seconds * sample_rate)
    n_grains = max(1, math.ceil(max(0, total_samples - grain_size) / hop_size) + 1)
    n_blocks = math.ceil(n_grains / g)
    trajectory = interpolate_trajectory(
        codebook, n_blocks * g, segment_length=segment_length, jitter=jitter, seed=seed
    ).to(device)
    decoded = []
    for block in range(n_blocks):
        latent = trajectory[:, block * g : (block + 1) * g]
        if use_rnn:
            latent = model.rnn(latent)
        decoded.append(model.decoder(latent))
    grains = torch.cat(decoded, dim=1)[:, :n_grains]
    waveform = overlap_add(grains, hop_size)
    if apply_postnet:
        waveform = model.postnet(waveform)
    waveform = waveform.squeeze(0)[:total_samples]
    return (waveform / waveform.abs().max().clamp_min(1e-8)).cpu()


def _save_synth_plot(waveform: torch.Tensor, sample_rate: int, output_path: Path, title: str) -> str:
    array = to_numpy_1d(waveform)
    time = np.arange(len(array)) / sample_rate
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    axes[0].plot(time, array, linewidth=0.7)
    axes[0].set_title(f"Waveform — {title}")
    axes[0].set_xlabel("Tiempo (s)")
    image = plot_log_spectrogram(axes[1], array, sample_rate, f"Espectrograma — {title}")
    fig.colorbar(image, ax=axes[1], label="dB")
    fig.tight_layout()
    return save_figure(fig, output_path)


def generate_synth_configs(
    lightning_model,
    codebook: torch.Tensor,
    cfg: dict,
    audio_dir: str | Path,
    plot_dir: str | Path,
    configs: dict | None = None,
    seed: int = 42,
) -> dict:
    configs = configs or SYNTH_CONFIGS
    audio_root, plot_root = Path(audio_dir), Path(plot_dir)
    audio_root.mkdir(parents=True, exist_ok=True)
    plot_root.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, synth_cfg in configs.items():
        waveform = synthesize_from_codebook(
            model=lightning_model.model,
            codebook=codebook,
            duration_seconds=synth_cfg["duration_seconds"],
            sample_rate=cfg["sample_rate"],
            grain_size=cfg["grain_size"],
            hop_size=cfg["hop_size"],
            g=cfg["g"],
            segment_length=synth_cfg["segment_length"],
            jitter=synth_cfg["jitter"],
            use_rnn=synth_cfg["use_rnn"] and cfg["use_rnn"],
            apply_postnet=synth_cfg["apply_postnet"] and cfg["use_postnet"],
            device=cfg["device"],
            seed=seed,
        )
        wav_path = audio_root / f"synth_{name}.wav"
        plot_path = plot_root / f"synth_{name}.png"
        metadata_path = audio_root / f"synth_{name}.json"
        save_wav(waveform, wav_path, cfg["sample_rate"])
        _save_synth_plot(waveform, cfg["sample_rate"], plot_path, name)
        metadata = {**synth_cfg, "wav_path": str(wav_path), "plot_path": str(plot_path), "seed": seed}
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        results[name] = metadata
    return results
