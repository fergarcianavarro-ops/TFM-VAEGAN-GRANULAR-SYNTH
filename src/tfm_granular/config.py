"""Configuración central y rutas reproducibles del proyecto."""
from __future__ import annotations

import json
import os
import random
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import pytorch_lightning as pl
except ImportError:  # pragma: no cover
    pl = None

PROJECT_ROOT = Path(
    os.environ.get("TFM_PROJECT_ROOT", Path(__file__).resolve().parents[2])
).expanduser().resolve()

DATA_DIR = Path(os.environ.get("TFM_DATA_DIR", PROJECT_ROOT / "data")).expanduser().resolve()

BASE_CONFIG: dict[str, Any] = {
    "seed": 42,
    "sample_rate": 16000,
    "grain_size": 1024,
    "hop_size": 512,
    "g": 32,
    "num_synthetic": 2000,
    "nsynth_dir": str(DATA_DIR / "nsynth"),
    "nsynth_audio_dir": str(
        Path(os.environ.get("TFM_NSYNTH_AUDIO_DIR", DATA_DIR / "nsynth" / "nsynth-test" / "audio"))
        .expanduser()
        .resolve()
    ),
    "nsynth_families": None,
    "nsynth_sources": None,
    "max_files_nsynth": 1000,
    "stride_seqs": None,
    "batch_size": 32,
    "val_fraction": 0.15,
    "num_workers": 0,
    "max_epochs": 100,
    "lr_gen": 3e-4,
    "lr_disc": 1e-4,
    "grad_clip": 5.0,
    "early_stop_patience": 20,
    "stop_when_metric_below": False,
    "stop_monitor": "val_rec",
    "stop_threshold": 1.0,
    "stop_min_epoch": 0,
    "dz": 64,
    "rnn_hidden": 128,
    "decoder_type": "temporal",
    "decoder_hidden": 512,
    "rnn_residual_scale": 0.1,
    "duration_seconds": 5.0,
    "jitter": 0.05,
    "use_rnn_synth": False,
    "apply_postnet_synth": False,
    "log_every_n_steps": 10,
    "enable_progress_bar": True,
}

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "A_RECON_BASE": {
        "name": "A_RECON_BASE",
        "description": "Autoencoder granular determinista sin KL, RNN, GAN ni PostNet.",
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
    },
    "B_VAE_RNN_SUAVE": {
        "name": "B_VAE_RNN_SUAVE",
        "description": "VAE granular con KL suave y RNN residual sobre keyboard/electronic de NSynth.",
        "use_synthetic_dataset": False,
        "nsynth_families": ["keyboard"],
        "nsynth_sources": ["electronic"],
        "use_rnn": True,
        "use_postnet": False,
        "use_adversarial": False,
        "use_mu_for_recon": False,
        "beta_max": 5e-4,
        "beta_warmup": 30,
        "lambda_time": 1.0,
        "lambda_rms": 0.5,
        "adv_start_epoch": 9999,
        "lambda_adv_max": 0.0,
        "lambda_adv_warmup": 0,
        "max_epochs": 120,
        "use_rnn_synth": True,
        "apply_postnet_synth": False,
    },
    "B_SINTETICO": {
        "name": "B_SINTETICO",
        "description": "VAE granular con KL suave y RNN residual sobre datos sintéticos.",
        "use_synthetic_dataset": True,
        "use_rnn": True,
        "use_postnet": False,
        "use_adversarial": False,
        "use_mu_for_recon": False,
        "beta_max": 5e-4,
        "beta_warmup": 30,
        "lambda_time": 1.0,
        "lambda_rms": 0.5,
        "adv_start_epoch": 9999,
        "lambda_adv_max": 0.0,
        "lambda_adv_warmup": 0,
        "max_epochs": 120,
        "use_rnn_synth": True,
        "apply_postnet_synth": False,
    },
    "C_MODELO_COMPLETO": {
        "name": "C_MODELO_COMPLETO",
        "description": "VAE + RNN + PostNet + LSGAN sobre keyboard/electronic de NSynth.",
        "use_synthetic_dataset": False,
        "nsynth_families": ["keyboard"],
        "nsynth_sources": ["electronic"],
        "use_rnn": True,
        "use_postnet": True,
        "use_adversarial": True,
        "use_mu_for_recon": False,
        "beta_max": 5e-4,
        "beta_warmup": 30,
        "lambda_time": 1.0,
        "lambda_rms": 0.5,
        "adv_start_epoch": 90,
        "lambda_adv_max": 5e-4,
        "lambda_adv_warmup": 30,
        "max_epochs": 150,
        "use_rnn_synth": True,
        "apply_postnet_synth": True,
    },
    "C_SINTETICO": {
        "name": "C_SINTETICO",
        "description": "VAE + RNN + PostNet + LSGAN sobre datos sintéticos.",
        "use_synthetic_dataset": True,
        "use_rnn": True,
        "use_postnet": True,
        "use_adversarial": True,
        "use_mu_for_recon": False,
        "beta_max": 5e-4,
        "beta_warmup": 30,
        "lambda_time": 1.0,
        "lambda_rms": 0.5,
        "adv_start_epoch": 90,
        "lambda_adv_max": 5e-4,
        "lambda_adv_warmup": 30,
        "max_epochs": 150,
        "use_rnn_synth": True,
        "apply_postnet_synth": True,
    },
    "C_SYNTH_PRETRAIN": {
        "name": "C_SYNTH_PRETRAIN",
        "description": "Preentrenamiento sintético del modelo completo.",
        "use_synthetic_dataset": True,
        "use_rnn": True,
        "use_postnet": True,
        "use_adversarial": True,
        "use_mu_for_recon": False,
        "beta_max": 5e-4,
        "beta_warmup": 30,
        "lambda_time": 1.0,
        "lambda_rms": 1.0,
        "adv_start_epoch": 90,
        "lambda_adv_max": 5e-4,
        "lambda_adv_warmup": 30,
        "max_epochs": 150,
        "stop_when_metric_below": True,
        "stop_monitor": "val_rec",
        "stop_threshold": 0.7,
        "stop_min_epoch": 120,
        "use_rnn_synth": True,
        "apply_postnet_synth": True,
    },
    "C_NSYNTH_FINETUNE": {
        "name": "C_NSYNTH_FINETUNE",
        "description": "Fine-tuning del modelo completo sobre bass/synthetic de NSynth.",
        "use_synthetic_dataset": False,
        "nsynth_families": ["bass"],
        "nsynth_sources": ["synthetic"],
        "use_rnn": True,
        "use_postnet": True,
        "use_adversarial": True,
        "use_mu_for_recon": False,
        "beta_max": 5e-4,
        "beta_warmup": 20,
        "lambda_time": 1.0,
        "lambda_rms": 1.0,
        "adv_start_epoch": 50,
        "lambda_adv_max": 3e-4,
        "lambda_adv_warmup": 30,
        "max_epochs": 100,
        "lr_gen": 1e-4,
        "lr_disc": 5e-5,
        "use_rnn_synth": True,
        "apply_postnet_synth": True,
        "stop_when_metric_below": False,
    },
}

OUTPUT_ALIASES = {
    "A_RECON_BASE": "exp1_artificial",
    "B_VAE_RNN_SUAVE": "exp2_nsynth",
    "B_SINTETICO": "exp2_artificial",
    "C_MODELO_COMPLETO": "exp3_nsynth_full",
    "C_SINTETICO": "exp3_artificial_full",
    "C_SYNTH_PRETRAIN": "exp3_artificial_pretrain",
    "C_NSYNTH_FINETUNE": "exp3_nsynth_finetune",
}


def available_experiments() -> list[str]:
    return list(EXPERIMENTS)


def make_config(experiment_name: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    if experiment_name not in EXPERIMENTS:
        raise ValueError(
            f"Experimento desconocido: {experiment_name}. "
            f"Opciones: {', '.join(available_experiments())}"
        )
    cfg = deepcopy(BASE_CONFIG)
    cfg.update(deepcopy(EXPERIMENTS[experiment_name]))
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg["experiment_name"] = experiment_name
    cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["t_signal"] = cfg["hop_size"] * (cfg["g"] - 1) + cfg["grain_size"]
    cfg["created_at"] = datetime.now().isoformat(timespec="seconds")
    return cfg


def setup_experiment_dirs(cfg: dict[str, Any]) -> dict[str, str]:
    name = cfg["name"]
    slug = OUTPUT_ALIASES.get(name, name.lower())
    cfg["output_slug"] = slug
    paths = {
        "ckpt_dir": PROJECT_ROOT / "checkpoints" / slug,
        "log_dir": PROJECT_ROOT / "logs" / slug,
        "audio_dir": PROJECT_ROOT / "audios" / slug,
        "plot_dir": PROJECT_ROOT / "figures" / slug,
        "config_dir": PROJECT_ROOT / "experiments" / "generated" / slug,
        "codebook_dir": PROJECT_ROOT / "codebooks" / slug,
        "metrics_dir": PROJECT_ROOT / "metrics" / slug,
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return {key: str(value) for key, value in paths.items()}


def save_experiment_config(cfg: dict[str, Any], config_dir: str | Path) -> str:
    config_path = Path(config_dir)
    config_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = config_path / f"config_{cfg['name']}_{timestamp}.json"
    latest_path = config_path / "config_latest.json"
    for output in (path, latest_path):
        output.write_text(json.dumps(cfg, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Configuración guardada en: {path}")
    return str(path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if pl is not None:
        pl.seed_everything(seed, workers=True)
