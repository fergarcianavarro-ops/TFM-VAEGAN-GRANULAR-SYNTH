from ..common import *
from ..models.overlap_add import overlap_add
from ..models.vae_rnn_gan import VaeRnnGan
from ..training.lightning_module import GranularLightningModule
from ..data.audio_utils import to_numpy_1d, save_wav, save_current_plot
from ..evaluation.reconstruction import plot_log_spectrogram

# Valores por defecto. El script de ejecución actualiza estos valores.
DEVICE = DEFAULT_DEVICE
SAMPLE_RATE = 16000
GRAIN_SIZE = 1024
HOP_SIZE = 512
G = 32
AUDIO_OUT_DIR = "audios"
PLOT_DIR = "figures"
CFG = {"name": "default"}

SYNTH_CONFIGS = {
    "oklou_like": {
        "duration_seconds": 5.0,
        "segment_length": 16,
        "jitter": 0.02,
        "use_rnn": True,
        "apply_postnet": True,
        "description": "Textura suave, aérea, granular y delicada.",
    },
    "smooth_pad": {
        "duration_seconds": 5.0,
        "segment_length": 32,
        "jitter": 0.01,
        "use_rnn": True,
        "apply_postnet": True,
        "description": "Pad granular suave con evolución lenta.",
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

print("SYNTH_CONFIGS definido.")


def interpolate_trajectory(codebook: torch.Tensor, n_grains: int, segment_length: int = 32, jitter: float = 0.05, seed: Optional[int] = None) -> torch.Tensor:
    if seed is not None:
        torch.manual_seed(seed)

    segment_length = max(1, segment_length)
    n_cp = math.ceil(n_grains / segment_length) + 1

    idx = torch.randint(0, len(codebook), (n_cp,), device=codebook.device)
    cps = codebook[idx]

    traj = []
    for i in range(n_cp - 1):
        for t in range(segment_length):
            alpha = t / max(1, segment_length - 1)
            z_interp = (1.0 - alpha) * cps[i] + alpha * cps[i + 1]
            traj.append(z_interp)

    traj = torch.stack(traj[:n_grains])

    if jitter > 0:
        traj = traj + jitter * torch.randn_like(traj)

    return traj.unsqueeze(0)


@torch.no_grad()
def synthesize_from_codebook(
    model: VaeRnnGan,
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

    T_total = int(duration_seconds * sample_rate)
    n_grains = math.ceil((T_total - grain_size) / hop_size) + 1
    n_grains = max(1, n_grains)

    n_blocks = math.ceil(n_grains / g)
    n_grains_padded = n_blocks * g

    print(f"Síntesis: {duration_seconds:.2f}s → {n_grains} granos → {n_blocks} bloques de {g}")

    traj = interpolate_trajectory(
        codebook=codebook,
        n_grains=n_grains_padded,
        segment_length=segment_length,
        jitter=jitter,
        seed=seed
    ).to(device)

    all_grains = []
    for b in range(n_blocks):
        z_block = traj[:, b * g : (b + 1) * g, :]

        if use_rnn:
            z_block = model.rnn(z_block)

        grains_b = model.decoder(z_block)
        all_grains.append(grains_b)

    all_grains = torch.cat(all_grains, dim=1)
    all_grains = all_grains[:, :n_grains, :]

    wav = overlap_add(all_grains, hop_size)

    if apply_postnet:
        wav = model.postnet(wav)

    wav = wav.squeeze(0)[:T_total]
    wav = wav / (wav.abs().max() + 1e-8)

    return wav.detach().cpu()

def plot_synth_waveform_and_spectrogram(
    wav,
    sample_rate,
    title,
    filename_prefix,
    subdir
):
    """
    Guarda dos plots por cada audio generado:
    1. waveform
    2. espectrograma
    """
    wav_np = to_numpy_1d(wav)
    t = np.arange(len(wav_np)) / sample_rate

    plot_subdir = os.path.join(subdir, "plots")
    os.makedirs(os.path.join(PLOT_DIR, plot_subdir), exist_ok=True)

    # ======================================================
    # 1. Waveform generado
    # ======================================================
    fig, ax = plt.subplots(figsize=(13, 4))

    ax.plot(
        t,
        wav_np,
        lw=0.75,
        color="steelblue",
        alpha=0.95
    )

    ax.set_title(
        f"Waveform generado — {title}",
        fontsize=13,
        fontweight="bold"
    )
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Amplitud")
    ax.grid(True, alpha=0.25)

    sns.despine(ax=ax)

    plt.tight_layout()

    save_current_plot(
        f"{filename_prefix}_waveform.png",
        subdir=plot_subdir
    )

    plt.show()

    # ======================================================
    # 2. Espectrograma generado
    # ======================================================
    fig, ax = plt.subplots(figsize=(13, 4.8))

    img = plot_log_spectrogram(
        ax,
        wav_np,
        sample_rate,
        f"Espectrograma generado — {title}",
        n_fft=512,
        hop_length=128
    )

    cbar = fig.colorbar(
        img,
        ax=ax,
        format="%+2.0f dB",
        shrink=0.9
    )
    cbar.set_label("Magnitud (dB)")

    sns.despine(ax=ax, left=False, bottom=False)

    plt.tight_layout()

    save_current_plot(
        f"{filename_prefix}_spectrogram.png",
        subdir=plot_subdir
    )

    plt.show()

def generate_synth_configs(
    model,
    codebook,
    configs=SYNTH_CONFIGS,
    seed=42,
    subdir=None
):
    if subdir is None:
        subdir = os.path.join(CFG["name"], "synthesis")

    out_dir = os.path.join(AUDIO_OUT_DIR, subdir)
    os.makedirs(out_dir, exist_ok=True)

    results = {}

    vae_model = model.model if isinstance(model, GranularLightningModule) else model

    for name, cfg in configs.items():
        print("\n" + "─" * 60)
        print(f"Config: {name}")
        print(cfg["description"])

        wav = synthesize_from_codebook(
            model=vae_model,
            codebook=codebook,
            duration_seconds=cfg["duration_seconds"],
            sample_rate=SAMPLE_RATE,
            grain_size=GRAIN_SIZE,
            hop_size=HOP_SIZE,
            g=G,
            segment_length=cfg["segment_length"],
            jitter=cfg["jitter"],
            use_rnn=cfg["use_rnn"],
            apply_postnet=cfg["apply_postnet"],
            device=DEVICE,
            seed=seed,
        )

        # ======================================================
        # Guardar audio
        # ======================================================
        wav_path = os.path.join(out_dir, f"synth_{name}.wav")
        save_wav(wav, wav_path, SAMPLE_RATE)

        # ======================================================
        # Guardar metadata/config
        # ======================================================
        meta_path = os.path.join(out_dir, f"synth_{name}_config.json")

        metadata = {
            "name": name,
            "description": cfg.get("description", ""),
            "duration_seconds": cfg.get("duration_seconds"),
            "segment_length": cfg.get("segment_length"),
            "jitter": cfg.get("jitter"),
            "use_rnn": cfg.get("use_rnn"),
            "apply_postnet": cfg.get("apply_postnet"),
            "seed": seed,
            "wav_path": wav_path,
        }

        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=4)

        print(f"Audio generado guardado en: {wav_path}")
        print(f"Metadata guardada en: {meta_path}")

        # ======================================================
        # Plot waveform + espectrograma
        # ======================================================
        plot_synth_waveform_and_spectrogram(
            wav=wav,
            sample_rate=SAMPLE_RATE,
            title=name,
            filename_prefix=f"synth_{name}",
            subdir=subdir
        )

        # ======================================================
        # Mostrar audio en Colab
        # ======================================================
        display(Audio(to_numpy_1d(wav), rate=SAMPLE_RATE))

        results[name] = {
            "wav": wav,
            "path": wav_path,
            "config": cfg,
            "metadata": metadata,
        }

    return results

