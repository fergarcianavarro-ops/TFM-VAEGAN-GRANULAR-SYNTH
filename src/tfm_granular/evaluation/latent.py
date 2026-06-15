"""Análisis PCA del espacio latente."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.decomposition import PCA

from ..data.audio_utils import save_figure


def plot_latent_pca_and_histogram(codebook: torch.Tensor, output_path: str | Path) -> str:
    array = codebook.detach().cpu().numpy()
    if len(array) < 2:
        raise ValueError("Se necesitan al menos dos vectores latentes para PCA.")
    sample = array[: min(len(array), 10000)]
    embedding = PCA(n_components=2).fit_transform(sample)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(embedding[:, 0], embedding[:, 1], s=5, alpha=0.35)
    axes[0].set_title("PCA del codebook")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[1].hist(sample.ravel(), bins=80, alpha=0.8)
    axes[1].set_title("Distribución de activaciones latentes")
    fig.tight_layout()
    return save_figure(fig, output_path)
