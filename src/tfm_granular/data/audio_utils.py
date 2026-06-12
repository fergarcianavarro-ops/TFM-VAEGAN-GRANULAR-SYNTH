from ..common import *

def to_numpy_1d(x) -> np.ndarray:
    # Convierte tensor CPU/GPU o numpy a array 1D float32.
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x).squeeze().astype(np.float32)


def save_wav(tensor_1d, path: str, sr: int = 16000) -> str:
    # Guarda audio mono normalizado como .wav.
    os.makedirs(os.path.dirname(path), exist_ok=True)

    data = to_numpy_1d(tensor_1d)
    data = data / (np.max(np.abs(data)) + 1e-8)

    sf.write(path, data, sr)
    print(f"Guardado: {path} ({len(data) / sr:.2f}s)")

    return path


def save_current_plot(filename: str, subdir: str = "", dpi: int = 200, show: bool = True) -> str:
    # Guarda el plot actual en PLOT_DIR/subdir.
    out_dir = os.path.join(os.environ.get("TFM_PLOT_DIR", "figures"), subdir)
    os.makedirs(out_dir, exist_ok=True)

    path = os.path.join(out_dir, filename)
    plt.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    print("Plot guardado en:", path)

    if show:
        plt.show()

    return path


def print_audio_stats(name: str, x):
    # Imprime estadísticos simples de amplitud/energía.
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x)

    x = x.detach().cpu().float()

    print(
        name,
        "| min:", float(x.min()),
        "| max:", float(x.max()),
        "| mean_abs:", float(x.abs().mean()),
        "| rms:", float(torch.sqrt((x ** 2).mean()))
    )