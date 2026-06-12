from ..common import *
from ..models.overlap_add import overlap_add
from ..data.audio_utils import to_numpy_1d, save_wav, save_current_plot

# Valores por defecto. Los scripts actualizan estos valores desde cfg/dirs.
DEVICE = DEFAULT_DEVICE
HOP_SIZE = 512
SAMPLE_RATE = 16000
AUDIO_OUT_DIR = "audios"
PLOT_DIR = "figures"

def plot_log_spectrogram(
    ax,
    audio_np,
    sr,
    title,
    n_fft=1024,
    hop_length=128,
    fmin=32,
    fmax=None,
    show_ylabel=True
):
    """
    Espectrograma con estética más bonita:
    - eje temporal normal
    - eje de frecuencia logarítmico
    - colormap magma
    - fondo oscuro
    - sin grid
    - ticks de frecuencia más musicales/legibles
    """
    audio_np = to_numpy_1d(audio_np)

    if fmax is None:
        fmax = sr // 2

    D = np.abs(
        librosa.stft(
            audio_np,
            n_fft=n_fft,
            hop_length=hop_length,
            window="hann"
        )
    )
    S_db = librosa.amplitude_to_db(D, ref=np.max)

    img = librosa.display.specshow(
        S_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="log",
        cmap="magma",
        ax=ax
    )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Tiempo (s)")

    if show_ylabel:
        ax.set_ylabel("Frecuencia (Hz)")
    else:
        ax.set_ylabel("")

    # Estética tipo análisis/síntesis
    ax.set_facecolor("black")
    ax.grid(False)
    ax.set_ylim(fmin, fmax)

    yticks = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    yticks = [y for y in yticks if fmin <= y <= fmax]
    ax.set_yticks(yticks)

    if show_ylabel:
        ax.set_yticklabels([str(y) for y in yticks])
    else:
        ax.set_yticklabels([])

    return img


def reconstruct_val(
    model,
    dm,
    n_examples: int = 4,
    subdir: str = "reconstruction",
    use_mu_for_recon: Optional[bool] = None,
    zoom_seconds: float = 0.15
):
    model.eval()
    model.to(DEVICE)

    batch = next(iter(dm.val_dataloader()))[:n_examples].to(DEVICE)

    with torch.no_grad():
        real_wav = overlap_add(batch, HOP_SIZE)

        if use_mu_for_recon is None:
            use_mu_for_recon = model.hparams.use_mu_for_recon

        fake_wav, _, _ = model.model(
            batch,
            use_rnn=model.hparams.use_rnn,
            apply_postnet=model.hparams.use_postnet,
            use_mu_for_recon=use_mu_for_recon
        )

    min_len = min(real_wav.shape[-1], fake_wav.shape[-1])
    real_wav = real_wav[:, :min_len]
    fake_wav = fake_wav[:, :min_len]

    out_dir = os.path.join(AUDIO_OUT_DIR, subdir)
    waveform_plot_dir = os.path.join(subdir, "waveforms")
    spec_plot_dir = os.path.join(subdir, "spectrograms")
    os.makedirs(out_dir, exist_ok=True)

    for i in range(n_examples):
        orig_path = os.path.join(out_dir, f"orig_{i:02d}.wav")
        rec_path = os.path.join(out_dir, f"rec_{i:02d}.wav")

        save_wav(real_wav[i], orig_path, SAMPLE_RATE)
        save_wav(fake_wav[i], rec_path, SAMPLE_RATE)

        r = to_numpy_1d(real_wav[i])
        rec = to_numpy_1d(fake_wav[i])

        # ======================================================
        # Waveform individual + zoom
        # ======================================================
        t = np.arange(len(r)) / SAMPLE_RATE
        zoom_mask = t <= zoom_seconds

        fig, axes = plt.subplots(
            2, 1,
            figsize=(13, 7),
            sharex=False,
            gridspec_kw={"height_ratios": [2, 1.3]}
        )

        fig.suptitle(
            f"Waveform original vs reconstrucción #{i}",
            fontsize=14,
            fontweight="bold",
            y=1.02
        )

        # ── Arriba: waveform completa ─────────────────────────
        axes[0].plot(t, r, lw=0.75, color="steelblue", label="Original", alpha=0.95)
        axes[0].plot(t, rec, lw=0.75, color="coral", label="Reconstrucción", alpha=0.85)
        axes[0].set_title("Vista completa", fontweight="bold")
        axes[0].set_xlabel("Tiempo (s)")
        axes[0].set_ylabel("Amplitud")
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.25)
        sns.despine(ax=axes[0])

        # ── Abajo: zoom temporal ──────────────────────────────
        axes[1].plot(t[zoom_mask], r[zoom_mask], lw=1.0, color="steelblue", label="Original", alpha=0.95)
        axes[1].plot(t[zoom_mask], rec[zoom_mask], lw=1.0, color="coral", label="Reconstrucción", alpha=0.85)
        axes[1].set_title(f"Zoom temporal (0 – {zoom_seconds:.2f} s)", fontweight="bold")
        axes[1].set_xlabel("Tiempo (s)")
        axes[1].set_ylabel("Amplitud")
        axes[1].set_xlim(0, zoom_seconds)
        axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.25)
        sns.despine(ax=axes[1])

        plt.tight_layout()
        save_current_plot(
            f"waveform_original_vs_recon_{i:02d}.png",
            subdir=waveform_plot_dir
        )
        plt.show()

        # ======================================================
        # Espectrogramas por pareja
        # ======================================================
        fig = plt.figure(figsize=(16, 4.6))

        gs = fig.add_gridspec(
            1, 3,
            width_ratios=[1, 1, 0.035],
            wspace=0.18
        )

        ax_orig = fig.add_subplot(gs[0, 0])
        ax_rec  = fig.add_subplot(gs[0, 1])
        cax     = fig.add_subplot(gs[0, 2])

        fig.suptitle(
            f"Espectrograma original vs reconstrucción #{i} (escala log)",
            fontsize=14,
            fontweight="bold",
            y=1.03
        )

        img_orig = plot_log_spectrogram(
            ax_orig,
            r,
            SAMPLE_RATE,
            f"Original #{i}",
            n_fft=1024,
            hop_length=128,
            show_ylabel=True
        )

        img_rec = plot_log_spectrogram(
            ax_rec,
            rec,
            SAMPLE_RATE,
            f"Reconstrucción #{i}",
            n_fft=1024,
            hop_length=128,
            show_ylabel=False
        )

        cbar = fig.colorbar(
            img_rec,
            cax=cax,
            format="%+2.0f dB"
        )
        cbar.set_label("Magnitud (dB)")

        sns.despine(ax=ax_orig, left=False, bottom=False)
        sns.despine(ax=ax_rec, left=False, bottom=False)

        plt.tight_layout()

        save_current_plot(
            f"spectrogram_original_vs_recon_{i:02d}.png",
            subdir=spec_plot_dir
        )

        plt.show()

    for i in range(n_examples):
        print(f"── Original {i}")
        display(Audio(to_numpy_1d(real_wav[i]), rate=SAMPLE_RATE))
        print(f"── Reconstrucción {i}")
        display(Audio(to_numpy_1d(fake_wav[i]), rate=SAMPLE_RATE))

    print_audio_stats("real_wav", real_wav)
    print_audio_stats("fake_wav", fake_wav)

    return real_wav.detach().cpu(), fake_wav.detach().cpu()