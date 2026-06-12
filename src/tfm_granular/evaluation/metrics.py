from ..common import *
from ..data.audio_utils import save_current_plot

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


METRIC_COLUMNS = [
    "epoch",
    "train_rec", "val_rec",
    "train_time", "val_time",
    "train_rms", "val_rms",
    "train_kl", "val_kl",
    "train_kl_raw", "val_kl_raw",
    "train_gen_adv", "train_gen_adv_raw",
    "train_disc",
    "train_total", "val_total",
    "beta", "lambda_adv",
]


def history_to_dataframe(history: dict) -> pd.DataFrame:
    """
    Convierte model.history en un DataFrame tabular.
    Mantiene todas las métricas disponibles y rellena con NaN si alguna lista
    tiene longitud distinta.
    """
    metric_keys = [k for k, v in history.items() if isinstance(v, list)]

    if len(metric_keys) == 0:
        return pd.DataFrame(columns=METRIC_COLUMNS)

    n = max(len(history[k]) for k in metric_keys)

    data = {}
    for k in METRIC_COLUMNS:
        if k == "epoch":
            data[k] = np.arange(n)
        elif k in history:
            values = list(history[k])
            if len(values) < n:
                values = values + [np.nan] * (n - len(values))
            data[k] = values[:n]
        else:
            data[k] = [np.nan] * n

    return pd.DataFrame(data)


def save_history_csv(history: dict, path: str) -> str:
    """
    Guarda el historial de entrenamiento en CSV.
    El entrenamiento no genera plots: solo métricas tabulares.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = history_to_dataframe(history)
    df.to_csv(path, index=False)
    print("Historial CSV guardado en:", path)
    return path


def load_history_as_dataframe(path: str) -> pd.DataFrame:
    """
    Carga métricas guardadas desde:
    - .csv: formato recomendado
    - .json: compatibilidad con experimentos antiguos
    """
    if path.endswith(".csv"):
        df = pd.read_csv(path)
        if "epoch" not in df.columns:
            df["epoch"] = np.arange(len(df))

    elif path.endswith(".json"):
        with open(path, "r") as f:
            hist = json.load(f)
        df = history_to_dataframe(hist)

    else:
        raise ValueError("Formato no soportado. Usa .csv o .json")

    for col in df.columns:
        if col != "epoch":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.sort_values("epoch").reset_index(drop=True)


def plot_training_curves_from_file(
    metrics_path,
    subdir="training_curves",
    filename="training_curves_reordered.png",
    beta_warmup=None,
    adv_start_epoch=None,
    max_epochs=None,
    save=True,
):
    """
    Genera la figura completa de curvas de entrenamiento desde un CSV.

    Layout:
    - figura 18x19
    - grid 4x2
    - fila 1: Multi-scale STFT | L1 temporal
    - fila 2: RMS              | KL
    - fila 3: Train Gen Adv    | Train Disc
    - fila 4: Pérdida Total ocupando toda la fila
    """
    df = load_history_as_dataframe(metrics_path)

    fig = plt.figure(figsize=(18, 19))

    gs = fig.add_gridspec(
        4, 2,
        height_ratios=[1, 1, 1, 1.25],
        hspace=0.42,
        wspace=0.25,
    )

    ax_rec   = fig.add_subplot(gs[0, 0])
    ax_l1    = fig.add_subplot(gs[0, 1])
    ax_rms   = fig.add_subplot(gs[1, 0])
    ax_kl    = fig.add_subplot(gs[1, 1])
    ax_gen   = fig.add_subplot(gs[2, 0])
    ax_disc  = fig.add_subplot(gs[2, 1])
    ax_total = fig.add_subplot(gs[3, :])

    axes = [ax_rec, ax_l1, ax_rms, ax_kl, ax_gen, ax_disc, ax_total]

    def plot_if_exists(ax, columns, title, hue_name="split"):
        available = [c for c in columns if c in df.columns]

        if len(available) == 0:
            ax.set_title(title + " (sin datos)", fontweight="bold", fontsize=14)
            ax.axis("off")
            return

        plot_df = df.melt(
            id_vars="epoch",
            value_vars=available,
            var_name=hue_name,
            value_name="loss",
        ).dropna(subset=["loss"])

        if plot_df.empty:
            ax.set_title(title + " (sin datos)", fontweight="bold", fontsize=14)
            ax.axis("off")
            return

        sns.lineplot(
            data=plot_df,
            x="epoch",
            y="loss",
            hue=hue_name,
            ax=ax,
            linewidth=2.2,
        )

        ax.set_title(title, fontweight="bold", fontsize=14)
        ax.set_xlabel("Época", fontsize=12)
        ax.set_ylabel("Loss", fontsize=12)
        ax.tick_params(axis="both", labelsize=11)
        ax.grid(True, alpha=0.25)
        sns.despine(ax=ax)

    plot_if_exists(ax_rec,   ["train_rec", "val_rec"], "Multi-scale STFT")
    plot_if_exists(ax_l1,    ["train_time", "val_time"], "L1 temporal")
    plot_if_exists(ax_rms,   ["train_rms", "val_rms"], "RMS")
    plot_if_exists(ax_kl,    ["train_kl", "val_kl", "train_kl_raw", "val_kl_raw"], "KL")
    plot_if_exists(ax_gen,   ["train_gen_adv", "train_gen_adv_raw"], "Train Gen Adv")
    plot_if_exists(ax_disc,  ["train_disc"], "Train Disc")
    plot_if_exists(ax_total, ["train_total", "val_total"], "Pérdida Total")

    if beta_warmup is not None and beta_warmup > 0:
        for ax in [ax_rec, ax_kl, ax_total]:
            if ax.has_data():
                ax.axvline(
                    beta_warmup,
                    color="black",
                    linestyle=":",
                    linewidth=1.5,
                    alpha=0.85,
                    label="fin KL warm-up",
                )

    if adv_start_epoch is not None:
        if max_epochs is None or adv_start_epoch < max_epochs:
            for ax in [ax_rec, ax_gen, ax_disc, ax_total]:
                if ax.has_data():
                    ax.axvline(
                        adv_start_epoch,
                        color="crimson",
                        linestyle="--",
                        linewidth=1.5,
                        alpha=0.85,
                        label="GAN start",
                    )

    for ax in axes:
        if ax.has_data():
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                by_label = dict(zip(labels, handles))
                ax.legend(by_label.values(), by_label.keys(), fontsize=10)

    plt.tight_layout()

    if save:
        os.makedirs(subdir, exist_ok=True)
        out_path = os.path.join(subdir, filename)
        plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
        print("Figura guardada en:", out_path)

    plt.show()


print("Funciones externas de métricas y plotting definidas.")
