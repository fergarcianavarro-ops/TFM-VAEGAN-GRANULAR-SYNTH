"""Factorías de modelo, Trainer y carga de checkpoints."""
from __future__ import annotations

from pathlib import Path

import pytorch_lightning as pl
import torch

from .lightning_module import GranularLightningModule


def build_lightning_model_from_config(cfg: dict) -> GranularLightningModule:
    return GranularLightningModule(
        grain_size=cfg["grain_size"],
        dz=cfg["dz"],
        rnn_hidden=cfg["rnn_hidden"],
        hop_size=cfg["hop_size"],
        lr_gen=cfg["lr_gen"],
        lr_disc=cfg["lr_disc"],
        beta_max=cfg["beta_max"],
        beta_warmup=cfg["beta_warmup"],
        adv_start_epoch=cfg["adv_start_epoch"],
        lambda_adv_max=cfg["lambda_adv_max"],
        lambda_adv_warmup=cfg["lambda_adv_warmup"],
        decoder_type=cfg["decoder_type"],
        decoder_hidden=cfg["decoder_hidden"],
        use_rnn=cfg["use_rnn"],
        use_postnet=cfg["use_postnet"],
        use_adversarial=cfg["use_adversarial"],
        use_mu_for_recon=cfg["use_mu_for_recon"],
        lambda_time=cfg["lambda_time"],
        lambda_rms=cfg["lambda_rms"],
        rnn_residual_scale=cfg["rnn_residual_scale"],
        grad_clip=cfg["grad_clip"],
    )


def build_trainer_from_config(cfg: dict, callbacks, logger) -> pl.Trainer:
    return pl.Trainer(
        max_epochs=cfg["max_epochs"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=max(1, int(cfg.get("log_every_n_steps", 10))),
        enable_progress_bar=bool(cfg.get("enable_progress_bar", True)),
        enable_model_summary=bool(cfg.get("enable_model_summary", True)),
        num_sanity_val_steps=int(cfg.get("num_sanity_val_steps", 2)),
        limit_train_batches=cfg.get("limit_train_batches", 1.0),
        limit_val_batches=cfg.get("limit_val_batches", 1.0),
        deterministic=bool(cfg.get("deterministic", False)),
    )


def print_experiment_summary(cfg: dict) -> None:
    print("=" * 72)
    print(f"EXPERIMENTO: {cfg['name']}")
    print(cfg["description"])
    print(f"Dataset: {'sintético' if cfg['use_synthetic_dataset'] else 'NSynth'}")
    if not cfg["use_synthetic_dataset"]:
        print(f"Ruta NSynth: {cfg['nsynth_audio_dir']}")
        print(f"Filtro: families={cfg.get('nsynth_families')} sources={cfg.get('nsynth_sources')}")
    print(
        f"Arquitectura: decoder={cfg['decoder_type']} | RNN={cfg['use_rnn']} | "
        f"PostNet={cfg['use_postnet']} | GAN={cfg['use_adversarial']}"
    )
    print(f"Épocas={cfg['max_epochs']} | batch={cfg['batch_size']} | device={cfg['device']}")
    print("=" * 72)


def load_pretrained_weights(model, ckpt_path: str | Path, strict: bool = True, cfg: dict | None = None):
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el checkpoint: {path}")
    checkpoint = torch.load(path, map_location=(cfg or {}).get("device", "cpu"), weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    result = model.load_state_dict(state_dict, strict=strict)
    if not strict:
        print("Missing keys:", result.missing_keys)
        print("Unexpected keys:", result.unexpected_keys)
    print(f"Checkpoint cargado: {path}")
    return model
