"""Orquestación reproducible de entrenamiento, evaluación y síntesis."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from torch.utils.data import DataLoader

from .config import make_config, save_experiment_config, seed_everything, setup_experiment_dirs
from .data.datamodule import build_datamodule_from_config
from .evaluation.latent import plot_latent_pca_and_histogram
from .evaluation.metrics import plot_training_curves_from_file, save_history_csv
from .evaluation.reconstruction import reconstruct_val
from .inference.codebook import build_codebook
from .inference.synthesis import SYNTH_CONFIGS, generate_synth_configs
from .training.callbacks import build_callbacks_and_logger
from .training.factory import (
    build_lightning_model_from_config,
    build_trainer_from_config,
    load_pretrained_weights,
    print_experiment_summary,
)


def run_full_experiment_pipeline(
    experiment_name: str,
    pretrained_ckpt_path: Optional[str] = None,
    strict_pretrained: bool = True,
    run_training: bool = True,
    n_examples: int = 4,
    run_synthesis: bool = True,
    run_post_training_analysis: bool = True,
    plot_training_curves: bool = True,
    overrides: dict[str, Any] | None = None,
) -> dict:
    print("\n" + "═" * 80)
    print(f"PIPELINE: {experiment_name}")
    print("═" * 80)

    cfg = make_config(experiment_name, overrides=overrides)
    dirs = setup_experiment_dirs(cfg)
    seed_everything(cfg["seed"])
    save_experiment_config(cfg, dirs["config_dir"])
    print_experiment_summary(cfg)

    datamodule = build_datamodule_from_config(cfg)
    datamodule.setup()
    model = build_lightning_model_from_config(cfg)
    if pretrained_ckpt_path:
        load_pretrained_weights(model, pretrained_ckpt_path, strict=strict_pretrained, cfg=cfg)

    callbacks, logger, checkpoint = build_callbacks_and_logger(cfg, dirs)
    trainer = build_trainer_from_config(cfg, callbacks, logger)
    metrics_path = Path(dirs["metrics_dir"]) / f"history_{cfg['name']}.csv"
    best_checkpoint = None

    if run_training:
        trainer.fit(model, datamodule=datamodule)
        if hasattr(model, "curriculum_stop_message"):
            print(model.curriculum_stop_message)
        best_checkpoint = checkpoint.best_model_path or checkpoint.last_model_path or None
        save_history_csv(dict(model.history), metrics_path)
        if plot_training_curves:
            plot_training_curves_from_file(
                metrics_path,
                Path(dirs["plot_dir"]) / "training_curves.png",
                beta_warmup=cfg.get("beta_warmup"),
                adv_start_epoch=cfg.get("adv_start_epoch"),
            )
        if best_checkpoint:
            load_pretrained_weights(model, best_checkpoint, strict=True, cfg=cfg)
    elif pretrained_ckpt_path is None:
        raise ValueError("--no-training requiere --pretrained-ckpt para ejecutar evaluación con pesos entrenados.")

    codebook = None
    reconstruction_records = []
    synth_results = None
    if run_post_training_analysis:
        reconstruction_records = reconstruct_val(
            model,
            datamodule,
            output_dir=Path(dirs["audio_dir"]) / "reconstruction",
            plot_dir=Path(dirs["plot_dir"]) / "reconstruction",
            sample_rate=cfg["sample_rate"],
            hop_size=cfg["hop_size"],
            n_examples=n_examples,
            use_mu_for_recon=cfg["use_mu_for_recon"],
        )
        loader = DataLoader(datamodule.train_ds, batch_size=64, shuffle=False, num_workers=0)
        codebook_path = Path(dirs["codebook_dir"]) / "codebook.pt"
        codebook = build_codebook(model.model, loader, device=cfg["device"], save_path=codebook_path)
        plot_latent_pca_and_histogram(codebook, Path(dirs["plot_dir"]) / "latent_pca.png")
        if run_synthesis:
            synth_configs = SYNTH_CONFIGS
            if cfg.get("smoke_test", False):
                synth_configs = {
                    "smoke": {
                        "duration_seconds": 0.05,
                        "segment_length": 2,
                        "jitter": 0.01,
                        "use_rnn": cfg["use_rnn"],
                        "apply_postnet": cfg["use_postnet"],
                        "description": "Síntesis mínima para validar el pipeline.",
                    }
                }
            synth_results = generate_synth_configs(
                model,
                codebook,
                cfg,
                audio_dir=Path(dirs["audio_dir"]) / "synthesis",
                plot_dir=Path(dirs["plot_dir"]) / "synthesis",
                configs=synth_configs,
                seed=cfg["seed"],
            )

    print("\n" + "═" * 80)
    print(f"PIPELINE COMPLETADO: {experiment_name}")
    print(f"Métricas: {metrics_path}")
    print(f"Audios:   {dirs['audio_dir']}")
    print(f"Figuras:  {dirs['plot_dir']}")
    print("═" * 80)
    return {
        "experiment_name": experiment_name,
        "cfg": cfg,
        "dirs": dirs,
        "model": model,
        "dm": datamodule,
        "trainer": trainer,
        "best_ckpt_path": best_checkpoint,
        "metrics_csv_path": str(metrics_path),
        "codebook": codebook,
        "reconstructions": reconstruction_records,
        "synthesis": synth_results,
    }
