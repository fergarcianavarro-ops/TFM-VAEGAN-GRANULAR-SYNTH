"""CLI para ejecutar experimentos sin abrir el notebook."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from tfm_granular.config import available_experiments
from tfm_granular.pipeline import run_full_experiment_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Entrena y evalúa el sintetizador granular neuronal.")
    parser.add_argument("--experiment", default="A_RECON_BASE", choices=available_experiments())
    parser.add_argument("--config", default=None, help="YAML opcional con experiment y overrides.")
    parser.add_argument("--pretrained-ckpt", default=None)
    parser.add_argument("--no-training", action="store_true")
    parser.add_argument("--no-analysis", action="store_true")
    parser.add_argument("--no-synthesis", action="store_true")
    parser.add_argument("--n-examples", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-synthetic", type=int, default=None)
    parser.add_argument("--max-files-nsynth", type=int, default=None)
    parser.add_argument("--nsynth-audio-dir", default=None)
    parser.add_argument("--smoke-test", action="store_true", help="Prueba rápida de 1 época con modelo y datos reducidos.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    yaml_config = {}
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            raise FileNotFoundError(f"No existe el YAML: {config_path}")
        yaml_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    experiment_name = yaml_config.pop("experiment", args.experiment)
    yaml_config.pop("description", None)
    overrides = {
        "max_epochs": args.max_epochs,
        "batch_size": args.batch_size,
        "num_synthetic": args.num_synthetic,
        "max_files_nsynth": args.max_files_nsynth,
        "nsynth_audio_dir": args.nsynth_audio_dir,
    }
    overrides.update(yaml_config)
    if args.smoke_test:
        overrides.update(
            {
                "smoke_test": True,
                "max_epochs": 1,
                "batch_size": 1,
                "num_synthetic": 4,
                "max_files_nsynth": 1,
                "grain_size": 128,
                "hop_size": 64,
                "g": 3,
                "dz": 4,
                "rnn_hidden": 8,
                "decoder_hidden": 32,
                "duration_seconds": 0.05,
                "num_sanity_val_steps": 0,
                "limit_train_batches": 1,
                "limit_val_batches": 1,
                "enable_progress_bar": False,
                "enable_model_summary": False,
                "log_every_n_steps": 1,
            }
        )
        if experiment_name in {"C_MODELO_COMPLETO", "C_SINTETICO", "C_SYNTH_PRETRAIN", "C_NSYNTH_FINETUNE"}:
            overrides.update({"adv_start_epoch": 0, "lambda_adv_warmup": 0, "lambda_adv_max": 1e-4})
    run_full_experiment_pipeline(
        experiment_name=experiment_name,
        pretrained_ckpt_path=args.pretrained_ckpt,
        run_training=not args.no_training,
        run_synthesis=not args.no_synthesis,
        run_post_training_analysis=not args.no_analysis,
        n_examples=args.n_examples,
        overrides=overrides,
    )


if __name__ == "__main__":
    main()
