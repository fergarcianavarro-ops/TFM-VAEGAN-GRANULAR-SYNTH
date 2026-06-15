"""Datasets sintético y NSynth para secuencias de granos."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


class SyntheticGrainDataset(Dataset):
    def __init__(
        self,
        num_samples: int,
        sample_rate: int,
        grain_size: int,
        hop_size: int,
        g: int,
        seed: int = 42,
        f0_min: float = 80.0,
        f0_max: float = 900.0,
        noise_amp: float = 0.05,
    ) -> None:
        if num_samples < 2:
            raise ValueError("num_samples debe ser al menos 2 para crear train y validación.")
        if grain_size <= 0 or hop_size <= 0 or g <= 0:
            raise ValueError("grain_size, hop_size y g deben ser positivos.")
        self.num_samples = int(num_samples)
        self.sample_rate = int(sample_rate)
        self.grain_size = int(grain_size)
        self.hop_size = int(hop_size)
        self.g = int(g)
        self.sig_len = self.hop_size * (self.g - 1) + self.grain_size
        self.f0_min = float(f0_min)
        self.f0_max = float(f0_max)
        self.noise_amp = float(noise_amp)

        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        rng = np.random.default_rng(self.seed + int(idx))
        grains = self._extract_grains(self._generate_signal(rng))
        return torch.from_numpy(grains).float()

    def _generate_signal(self, rng: np.random.Generator) -> np.ndarray:
        t = np.arange(self.sig_len, dtype=np.float32) / self.sample_rate
        f0 = rng.uniform(self.f0_min, self.f0_max)
        amplitudes = rng.uniform([0.8, 0.3, 0.1], [1.0, 0.6, 0.35])
        phases = rng.uniform(0.0, 2.0 * np.pi, size=3)
        signal = (
            amplitudes[0] * np.sin(2 * np.pi * f0 * t + phases[0])
            + amplitudes[1] * np.cos(2 * np.pi * 2 * f0 * t + phases[1])
            + amplitudes[2] * np.sin(2 * np.pi * 3 * f0 * t + phases[2])
        )
        signal += self.noise_amp * rng.standard_normal(self.sig_len)
        peak = np.max(np.abs(signal))
        return (signal / max(float(peak), 1e-8)).astype(np.float32)

    def _extract_grains(self, signal: np.ndarray) -> np.ndarray:
        return np.stack(
            [signal[i * self.hop_size : i * self.hop_size + self.grain_size] for i in range(self.g)]
        ).astype(np.float32)


class AudioFileGrainDataset(Dataset):
    """Carga WAVs y extrae secuencias de ``g`` granos solapados."""

    @staticmethod
    def parse_nsynth_filename(filename: str) -> tuple[str, str, str]:
        stem = Path(filename).stem
        parts = stem.split("_")
        if len(parts) < 3:
            raise ValueError(f"Nombre NSynth no válido: {filename}")
        return "_".join(parts[:-2]), parts[-2], parts[-1]

    def __init__(
        self,
        audio_dir: str | Path,
        grain_size: int,
        hop_size: int,
        g: int,
        sample_rate: int,
        max_files: Optional[int] = None,
        stride_seqs: Optional[int] = None,
        families: Optional[list[str]] = None,
        sources: Optional[list[str]] = None,
    ) -> None:
        self.audio_dir = Path(audio_dir)
        if not self.audio_dir.exists():
            raise FileNotFoundError(
                f"No existe la carpeta de audio NSynth: {self.audio_dir}\n"
                "Descarga NSynth con: python -m tfm_granular.setup.download_nsynth"
            )
        self.grain_size = int(grain_size)
        self.hop_size = int(hop_size)
        self.g = int(g)
        self.sample_rate = int(sample_rate)
        self.stride_seqs = stride_seqs

        all_files = sorted(self.audio_dir.glob("*.wav"))
        files: list[Path] = []
        for path in all_files:
            try:
                family, source, _ = self.parse_nsynth_filename(path.name)
            except ValueError:
                if families is None and sources is None:
                    files.append(path)
                continue
            if families is not None and family not in families:
                continue
            if sources is not None and source not in sources:
                continue
            files.append(path)
        if max_files is not None:
            files = files[: int(max_files)]
        if not files:
            raise ValueError(
                f"No se encontraron WAVs válidos en {self.audio_dir} con "
                f"families={families} y sources={sources}."
            )

        self.data: list[torch.Tensor] = []
        self.metadata: list[dict] = []
        failed = 0
        for path in files:
            try:
                signal, sr = sf.read(path, dtype="float32", always_2d=False)
                if signal.ndim > 1:
                    signal = signal.mean(axis=1)
                if sr != self.sample_rate:
                    signal = librosa.resample(signal, orig_sr=sr, target_sr=self.sample_rate)
                signal = np.asarray(signal, dtype=np.float32)
                peak = float(np.max(np.abs(signal))) if signal.size else 0.0
                if peak > 1e-8:
                    signal = signal / peak
                family, source, note_info = self._safe_metadata(path.name)
                for grains, start in self._extract_all_sequences(signal):
                    self.data.append(torch.from_numpy(grains).float())
                    self.metadata.append(
                        {
                            "file": path.name,
                            "family": family,
                            "source": source,
                            "note_info": note_info,
                            "sequence_start": start,
                        }
                    )
            except Exception as exc:
                failed += 1
                print(f"[AVISO] Archivo omitido {path.name}: {exc}")
        if not self.data:
            raise ValueError(
                "No se pudo extraer ninguna secuencia. Comprueba la duración de los WAVs "
                "y los parámetros grain_size, hop_size y g."
            )
        print(
            f"NSynth: {len(files)} archivos seleccionados, {len(self.data)} secuencias, "
            f"{failed} archivos omitidos."
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]

    def _safe_metadata(self, filename: str) -> tuple[str | None, str | None, str | None]:
        try:
            return self.parse_nsynth_filename(filename)
        except ValueError:
            return None, None, None

    def _extract_all_sequences(self, signal: np.ndarray) -> list[tuple[np.ndarray, int]]:
        stride_grains = self.stride_seqs if self.stride_seqs is not None else max(1, self.g // 2)
        sequence_length = self.hop_size * (self.g - 1) + self.grain_size
        step = self.hop_size * int(stride_grains)
        output: list[tuple[np.ndarray, int]] = []
        for start in range(0, max(0, len(signal) - sequence_length + 1), step):
            grains = np.stack(
                [
                    signal[start + i * self.hop_size : start + i * self.hop_size + self.grain_size]
                    for i in range(self.g)
                ]
            ).astype(np.float32)
            output.append((grains, start))
        return output
