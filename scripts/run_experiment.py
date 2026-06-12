"""
Ejecuta un experimento desde terminal sin abrir el notebook.

Ejemplos:
    python scripts/run_experiment.py --experiment A_RECON_BASE
    python scripts/run_experiment.py --experiment C_SYNTH_PRETRAIN --no-synthesis
"""
from __future__ import annotations

import argparse
from tfm_granular.pipeline import run_full_experiment_pipeline

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="A_RECON_BASE")
    parser.add_argument("--pretrained-ckpt", default=None)
    parser.add_argument("--no-training", action="store_true")
    parser.add_argument("--no-synthesis", action="store_true")
    parser.add_argument("--n-examples", type=int, default=4)
    return parser.parse_args()

def main():
    args = parse_args()
    run_full_experiment_pipeline(
        experiment_name=args.experiment,
        pretrained_ckpt_path=args.pretrained_ckpt,
        run_training=not args.no_training,
        run_synthesis=not args.no_synthesis,
        n_examples=args.n_examples,
        plot_training_curves=True,
    )

if __name__ == "__main__":
    main()
