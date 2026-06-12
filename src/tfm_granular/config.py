"""
Configuración de experimentos.

El notebook original estaba atado a Google Drive. Aquí se sustituyen esas rutas
por rutas relativas al repositorio. Si se usa Colab, basta con clonar el repo y,
opcionalmente, montar Drive solo para datasets/checkpoints pesados.
"""
from .common import *

PROJECT_ROOT = Path(os.environ.get("TFM_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
ROOT_PATH = Path(os.environ.get("TFM_OUTPUT_ROOT", PROJECT_ROOT)).resolve()

DATA_DIR = str(ROOT_PATH / "data")
EXPERIMENTS_ROOT = str(ROOT_PATH / "experiments")
DEFAULT_EXPERIMENT_NAME = os.environ.get("TFM_EXPERIMENT", "A_RECON_BASE")

# ── Sistema de configuración por experimentos ──────────────────
# A partir de ahora, el diccionario CFG es la fuente de verdad.
# Cambia únicamente EXPERIMENT_NAME para lanzar otra configuración.

BASE_CONFIG = {
    # General
    "seed": 42,

    # Dataset
    "sample_rate": 16000,
    "grain_size": 1024,
    "hop_size": 512,
    "g": 32,
    "num_synthetic": 2000,

    "nsynth_dir": os.path.join(DATA_DIR, "nsynth"),
    "nsynth_audio_dir": os.path.join(DATA_DIR, "nsynth", "nsynth-test", "audio"),

    # Filtros NSynth
    # None = usar todas las familias / fuentes
    "nsynth_families": None,
    "nsynth_sources": None,

    "max_files_nsynth": 1000,
    "stride_seqs": None,

    # Dataloader
    "batch_size": 32,
    "val_fraction": 0.15,
    "num_workers": 0,

    # Training
    "max_epochs": 100,
    "lr_gen": 3e-4,
    "lr_disc": 1e-4,
    "grad_clip": 5.0,
    "early_stop_patience": 20,
    "checkpoint_every_n_epochs": 10,

    # Curriculum / parada por umbral
    "stop_when_metric_below": False,
    "stop_monitor": "val_rec",
    "stop_threshold": 1.0,
    "stop_min_epoch": 0,

    # Modelo
    "dz": 64,
    "rnn_hidden": 128,
    "decoder_type": "temporal",
    "decoder_hidden": 512,
    "rnn_residual_scale": 0.1,

    # Síntesis
    "duration_seconds": 5.0,
    "jitter": 0.05,
    "use_rnn_synth": False,
    "apply_postnet_synth": False,
}

CONFIG_A_RECON_BASE = {
    "name": "A_RECON_BASE",
    "description": "Autoencoder granular determinista. Reconstrucción básica sin KL, sin RNN, sin GAN y sin PostNet.",

    "use_synthetic_dataset": True,

    "use_rnn": False,
    "use_postnet": False,
    "use_adversarial": False,
    "use_mu_for_recon": True,

    "beta_max": 0.0,
    "beta_warmup": 0,
    "lambda_time": 1.0,
    "lambda_rms": 1.0,

    "adv_start_epoch": 9999,
    "lambda_adv_max": 0.0,
    "lambda_adv_warmup": 0,

    "max_epochs": 100,
}

CONFIG_B_VAE_RNN_SUAVE = {
    "name": "B_VAE_RNN_SUAVE",
    "description": "VAE granular con KL suave y RNN residual. Sin GAN. Entrenado sobre keyboard_electronic de NSynth para estudiar el espacio latente temporal en un dominio real acotado.",

    "use_synthetic_dataset": False,

    # Filtro NSynth: dominio real pero controlado
    "nsynth_families": ["keyboard"],
    "nsynth_sources": ["electronic"],

    "use_rnn": True,
    "use_postnet": False,
    "use_adversarial": False,
    "use_mu_for_recon": False,

    "beta_max": 0.0005,
    "beta_warmup": 30,
    "lambda_time": 1.0,
    "lambda_rms": 0.5,

    "adv_start_epoch": 9999,
    "lambda_adv_max": 0.0,
    "lambda_adv_warmup": 0,

    "max_epochs": 120,
    "use_rnn_synth": True,
    "apply_postnet_synth": False,
}

CONFIG_B_SINTETICO = {
    "name": "B_SINTETICO",
    "description": "DATASET SINTÉTICO. VAE granular con KL suave y RNN residual. Sin GAN. Busca equilibrio entre reconstrucción y espacio latente utilizable.",

    "use_synthetic_dataset": True,

    "use_rnn": True,
    "use_postnet": False,
    "use_adversarial": False,
    "use_mu_for_recon": False,

    "beta_max": 0.0005,
    "beta_warmup": 30,
    "lambda_time": 1.0,
    "lambda_rms": 0.5,

    "adv_start_epoch": 9999,
    "lambda_adv_max": 0.0,
    "lambda_adv_warmup": 0,

    "max_epochs": 120,
    "use_rnn_synth": True,
    "apply_postnet_synth": False,
}

CONFIG_C_MODELO_COMPLETO = {
    "name": "C_MODELO_COMPLETO",
    "description": "Modelo completo: VAE granular + RNN residual + PostNet + discriminador LSGAN suave y tardío. Usa el mismo subconjunto keyboard_electronic que B para comparar de forma justa el efecto de PostNet y GAN.",

    "use_synthetic_dataset": False,

    # Mismo filtro que B para comparación justa
    "nsynth_families": ["keyboard"],
    "nsynth_sources": ["electronic"],

    "use_rnn": True,
    "use_postnet": True,
    "use_adversarial": True,
    "use_mu_for_recon": False,

    "beta_max": 0.0005,
    "beta_warmup": 30,
    "lambda_time": 1.0,
    "lambda_rms": 0.5,

    "adv_start_epoch": 90,
    "lambda_adv_max": 0.0005,
    "lambda_adv_warmup": 30,

    "max_epochs": 150,
    "use_rnn_synth": True,
    "apply_postnet_synth": True,
}

CONFIG_C_SINTETICO = {
    "name": "C_SINTÉTICO",
    "description": "DATASET SINTÉTICO. Modelo completo: VAE granular + RNN residual + PostNet + discriminador LSGAN suave y tardío.",

    "use_synthetic_dataset": True,

    "use_rnn": True,
    "use_postnet": True,
    "use_adversarial": True,
    "use_mu_for_recon": False,

    "beta_max": 0.0005,
    "beta_warmup": 30,
    "lambda_time": 1.0,
    "lambda_rms": 0.5,

    "adv_start_epoch": 90,
    "lambda_adv_max": 0.0005,
    "lambda_adv_warmup": 30,

    "max_epochs": 150,
    "use_rnn_synth": True,
    "apply_postnet_synth": True,
}

CONFIG_C_SYNTH_PRETRAIN = {
    "name": "C_SYNTH_PRETRAIN",
    "description": "Pretraining sintético del modelo completo hasta alcanzar buena reconstrucción.",

    "use_synthetic_dataset": True,

    "use_rnn": True,
    "use_postnet": True,
    "use_adversarial": True,
    "use_mu_for_recon": False,

    "beta_max": 0.0005,
    "beta_warmup": 30,
    "lambda_time": 1.0,
    "lambda_rms": 1.0,

    "adv_start_epoch": 90,
    "lambda_adv_max": 0.0005,
    "lambda_adv_warmup": 30,

    "max_epochs": 150,

    # Curriculum stop
    "stop_when_metric_below": True,
    "stop_monitor": "val_rec",
    "stop_threshold": 0.7,
    "stop_min_epoch": 120,

    "use_rnn_synth": True,
    "apply_postnet_synth": True,
}

CONFIG_C_NSYNTH_FINETUNE = {
    "name": "C_NSYNTH_FINETUNE",
    "description": "Fine-tuning en NSynth filtrado partiendo del pretraining sintético del modelo completo.",

    # Ahora cambiamos a NSynth
    "use_synthetic_dataset": False,

    # Filtro NSynth controlado
    # Cambia esto según el subconjunto que quieras probar
    "nsynth_families": ["bass"],
    "nsynth_sources": ["synthetic"],

    # Misma arquitectura que C_SYNTH_PRETRAIN
    "use_rnn": True,
    "use_postnet": True,
    "use_adversarial": True,
    "use_mu_for_recon": False,

    # KL suave
    "beta_max": 0.0005,
    "beta_warmup": 20,

    # Más presión de reconstrucción/amplitud en NSynth
    "lambda_time": 1.0,
    "lambda_rms": 1.0,

    # GAN más suave y algo más tardía dentro del fine-tuning
    "adv_start_epoch": 50,
    "lambda_adv_max": 0.0003,
    "lambda_adv_warmup": 30,

    # Fine-tuning: menos épocas que pretraining
    "max_epochs": 100,

    # Fine-tuning: learning rates más bajos
    "lr_gen": 1e-4,
    "lr_disc": 5e-5,

    # En síntesis queremos usar el modelo completo
    "use_rnn_synth": True,
    "apply_postnet_synth": True,

    # Aquí no quieres parar por umbral de sintético
    "stop_when_metric_below": False,
}

EXPERIMENTS = {
    "A_RECON_BASE": CONFIG_A_RECON_BASE,
    "B_VAE_RNN_SUAVE": CONFIG_B_VAE_RNN_SUAVE,
    "C_MODELO_COMPLETO": CONFIG_C_MODELO_COMPLETO,
    "B_SINTETICO": CONFIG_B_SINTETICO,
    "C_SINTETICO": CONFIG_C_SINTETICO,
    "C_SYNTH_PRETRAIN": CONFIG_C_SYNTH_PRETRAIN,
    "C_NSYNTH_FINETUNE": CONFIG_C_NSYNTH_FINETUNE
}


def make_config(experiment_name: str) -> dict:
    """Combina BASE_CONFIG con el experimento elegido y añade campos derivados."""
    if experiment_name not in EXPERIMENTS:
        raise ValueError(f"Experimento desconocido: {experiment_name}. Opciones: {list(EXPERIMENTS)}")

    cfg = BASE_CONFIG.copy()
    cfg.update(EXPERIMENTS[experiment_name])

    cfg["experiment_name"] = experiment_name
    cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["t_signal"] = cfg["hop_size"] * (cfg["g"] - 1) + cfg["grain_size"]
    cfg["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return cfg


def setup_experiment_dirs(cfg: dict) -> dict:
    """Crea y devuelve las carpetas propias de un experimento."""
    exp_root = os.path.join(EXPERIMENTS_ROOT, cfg["name"])
    dirs = {
        "exp_root": exp_root,
        "ckpt_dir": os.path.join(exp_root, "checkpoints"),
        "log_dir": os.path.join(exp_root, "logs"),
        "audio_dir": os.path.join(exp_root, "audio"),
        "plot_dir": os.path.join(exp_root, "plots"),
        "config_dir": os.path.join(exp_root, "config"),
        "codebook_dir": os.path.join(exp_root, "codebook"),
        "metrics_dir": os.path.join(exp_root, "metrics"),
    }

    for path in dirs.values():
        os.makedirs(path, exist_ok=True)

    return dirs


def save_experiment_config(cfg: dict, config_dir: str) -> str:
    """Guarda la configuración del experimento como JSON reproducible."""
    os.makedirs(config_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(config_dir, f"config_{cfg['name']}_{timestamp}.json")

    with open(path, "w") as f:
        json.dump(cfg, f, indent=4)

    # Copia estable con el último config del experimento.
    latest_path = os.path.join(config_dir, "config_latest.json")
    with open(latest_path, "w") as f:
        json.dump(cfg, f, indent=4)

    print("Config guardada en:", path)
    return path


def apply_config_globals(cfg: dict, dirs: dict):
    """Exporta CFG a variables globales para mantener compatibilidad con el resto del notebook."""
    global SEED, DEVICE
    global USE_SYNTHETIC_DATASET, SAMPLE_RATE, GRAIN_SIZE, HOP_SIZE, G, T_SIGNAL
    global NUM_SYNTHETIC, NSYNTH_DIR, NSYNTH_AUDIO_DIR, MAX_FILES_NSYNTH, STRIDE_SEQS
    global BATCH_SIZE, VAL_FRACTION, NUM_WORKERS
    global MAX_EPOCHS, LR_GEN, LR_DISC
    global DZ, RNN_HIDDEN, DECODER_TYPE, DECODER_HIDDEN
    global USE_RNN, USE_POSTNET, USE_ADVERSARIAL, USE_MU_FOR_RECON, RNN_RESIDUAL_SCALE
    global BETA_MAX, BETA_WARMUP, LAMBDA_TIME, LAMBDA_RMS
    global ADV_START_EPOCH, LAMBDA_ADV_MAX, LAMBDA_ADV_WARMUP, GRAD_CLIP
    global DURATION_SECONDS, JITTER, USE_RNN_SYNTH, APPLY_POSTNET_SYNTH
    global CKPT_DIR, LOG_DIR, AUDIO_OUT_DIR, PLOT_DIR, CONFIG_DIR, CODEBOOK_DIR, METRICS_DIR
    global CODEBOOK_PATH

    SEED = cfg["seed"]
    DEVICE = cfg["device"]

    USE_SYNTHETIC_DATASET = cfg["use_synthetic_dataset"]
    SAMPLE_RATE = cfg["sample_rate"]
    GRAIN_SIZE = cfg["grain_size"]
    HOP_SIZE = cfg["hop_size"]
    G = cfg["g"]
    T_SIGNAL = cfg["t_signal"]

    NUM_SYNTHETIC = cfg["num_synthetic"]
    NSYNTH_DIR = cfg["nsynth_dir"]
    NSYNTH_AUDIO_DIR = cfg["nsynth_audio_dir"]
    MAX_FILES_NSYNTH = cfg["max_files_nsynth"]
    STRIDE_SEQS = cfg["stride_seqs"]

    BATCH_SIZE = cfg["batch_size"]
    VAL_FRACTION = cfg["val_fraction"]
    NUM_WORKERS = cfg["num_workers"]

    MAX_EPOCHS = cfg["max_epochs"]
    LR_GEN = cfg["lr_gen"]
    LR_DISC = cfg["lr_disc"]
    GRAD_CLIP = cfg["grad_clip"]

    DZ = cfg["dz"]
    RNN_HIDDEN = cfg["rnn_hidden"]
    DECODER_TYPE = cfg["decoder_type"]
    DECODER_HIDDEN = cfg["decoder_hidden"]
    RNN_RESIDUAL_SCALE = cfg["rnn_residual_scale"]

    USE_RNN = cfg["use_rnn"]
    USE_POSTNET = cfg["use_postnet"]
    USE_ADVERSARIAL = cfg["use_adversarial"]
    USE_MU_FOR_RECON = cfg["use_mu_for_recon"]

    BETA_MAX = cfg["beta_max"]
    BETA_WARMUP = cfg["beta_warmup"]
    LAMBDA_TIME = cfg["lambda_time"]
    LAMBDA_RMS = cfg["lambda_rms"]
    ADV_START_EPOCH = cfg["adv_start_epoch"]
    LAMBDA_ADV_MAX = cfg["lambda_adv_max"]
    LAMBDA_ADV_WARMUP = cfg["lambda_adv_warmup"]

    DURATION_SECONDS = cfg["duration_seconds"]
    JITTER = cfg["jitter"]
    USE_RNN_SYNTH = cfg["use_rnn_synth"]
    APPLY_POSTNET_SYNTH = cfg["apply_postnet_synth"]

    CKPT_DIR = dirs["ckpt_dir"]
    LOG_DIR = dirs["log_dir"]
    AUDIO_OUT_DIR = dirs["audio_dir"]
    PLOT_DIR = dirs["plot_dir"]
    CONFIG_DIR = dirs["config_dir"]
    CODEBOOK_DIR = dirs["codebook_dir"]
    METRICS_DIR = dirs["metrics_dir"]
    CODEBOOK_PATH = os.path.join(CODEBOOK_DIR, "codebook.pt")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed, workers=True)




def load_config(experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> dict:
    """Devuelve una configuración completa por nombre de experimento."""
    return make_config(experiment_name)


def prepare_experiment(experiment_name: str = DEFAULT_EXPERIMENT_NAME):
    """Crea configuración, carpetas y fija semilla. Devuelve (cfg, dirs)."""
    cfg = make_config(experiment_name)
    dirs = setup_experiment_dirs(cfg)
    seed_everything(cfg["seed"])
    return cfg, dirs
