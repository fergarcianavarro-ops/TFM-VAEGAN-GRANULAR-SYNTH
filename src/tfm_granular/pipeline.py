from .common import *
from .config import make_config, setup_experiment_dirs, save_experiment_config, apply_config_globals, seed_everything
from .data.datamodule import build_datamodule_from_config
from .training.factory import (
    build_lightning_model_from_config,
    build_trainer_from_config,
    print_experiment_summary,
    load_pretrained_weights,
)
from .training.callbacks import build_callbacks_and_logger
from .evaluation.metrics import save_history_csv, plot_training_curves_from_file
from .evaluation.reconstruction import reconstruct_val
from .inference.codebook import build_codebook
from .evaluation.latent import plot_latent_pca_and_histogram
from .inference.synthesis import generate_synth_configs

# Variables globales de compatibilidad del pipeline.
CFG = {}
EXP_DIRS = {}
dm = pl_model = trainer = callbacks = csv_logger = ckpt_best = None
CKPT_DIR = LOG_DIR = AUDIO_OUT_DIR = PLOT_DIR = CONFIG_DIR = CODEBOOK_DIR = METRICS_DIR = ""
CODEBOOK_PATH = ""

def _safe_call(label: str, fn, *args, **kwargs):
    """Ejecuta una función de evaluación/síntesis sin romper el pipeline si falla."""
    try:
        return fn(*args, **kwargs)
    except Exception as ex:
        print(f"[AVISO] {label} falló: {ex}")
        import traceback; traceback.print_exc()
        return None


def run_full_experiment_pipeline(
    experiment_name: str,
    pretrained_ckpt_path: Optional[str] = None,
    strict_pretrained: bool = True,
    run_training: bool = True,
    n_examples: int = 4,
    run_synthesis: bool = True,
    run_post_training_analysis: bool = False,
    plot_training_curves: bool = True,
) -> dict:
    """
    Ejecuta el flujo completo de un experimento:

        1. Crea CFG y EXP_DIRS, actualiza variables globales.
        2. Guarda config.json.
        3. Fija semilla.
        4. Construye DataModule y hace dm.setup().
        5. Construye pl_model.
        6. Carga pesos preentrenados si pretrained_ckpt_path no es None.
        7. Crea callbacks / logger / trainer.
        8. Entrena si run_training=True.
        9. Guarda métricas en CSV.
        10. Genera curvas de entrenamiento desde el CSV guardado, si plot_training_curves=True.
        11. Si run_post_training_analysis=True, ejecuta análisis visual externo
            (reconstrucción, codebook, PCA y síntesis).

    El bucle de entrenamiento no genera plots. Las curvas se generan fuera del
    entrenamiento, leyendo el CSV con plot_training_curves_from_file(...).

    Returns:
        dict con: experiment_name, cfg, dirs, model, dm, trainer,
                  ckpt_best, best_ckpt_path, codebook
    """
    global CFG, EXP_DIRS, dm, pl_model, trainer, callbacks, csv_logger, ckpt_best
    global CKPT_DIR, LOG_DIR, AUDIO_OUT_DIR, PLOT_DIR, CONFIG_DIR, CODEBOOK_DIR
    global METRICS_DIR, CODEBOOK_PATH

    print("\n" + "═" * 80)
    print(f"  PIPELINE: {experiment_name}")
    print("═" * 80)

    # ── 1. Configuración ─────────────────────────────────────────────────────
    CFG      = make_config(experiment_name)
    EXP_DIRS = setup_experiment_dirs(CFG)
    apply_config_globals(CFG, EXP_DIRS)
    seed_everything(CFG["seed"])
    save_experiment_config(CFG, CONFIG_DIR)
    print_experiment_summary(CFG)

    # ── 2. DataModule ─────────────────────────────────────────────────────────
    dm = build_datamodule_from_config(CFG)
    dm.setup()

    # ── 3. Modelo ─────────────────────────────────────────────────────────────
    pl_model = build_lightning_model_from_config(CFG)

    if pretrained_ckpt_path is not None:
        print("─" * 60)
        print("[PRETRAINED] Cargando pesos desde:", pretrained_ckpt_path)
        print("─" * 60)
        load_pretrained_weights(pl_model, pretrained_ckpt_path, strict=strict_pretrained)

    # ── 4. Callbacks / logger / trainer ───────────────────────────────────────
    callbacks, csv_logger, ckpt_best = build_callbacks_and_logger(CFG, EXP_DIRS)
    trainer = build_trainer_from_config(CFG, callbacks=callbacks, logger=csv_logger)

    print("Checkpoints:", CKPT_DIR)
    print("Logs       :", LOG_DIR)

    # ── 5. Entrenamiento ──────────────────────────────────────────────────────
    best_ckpt_path = None
    metrics_csv_path = os.path.join(METRICS_DIR, f"history_{CFG['name']}.csv")

    if run_training:
        trainer.fit(pl_model, datamodule=dm)

        # Mensaje de parada por curriculum, impreso una sola vez fuera del callback.
        if hasattr(pl_model, "curriculum_stop_message"):
            print(pl_model.curriculum_stop_message)

        best_ckpt_path = ckpt_best.best_model_path
        print("\nEntrenamiento completado. Mejor ckpt:", best_ckpt_path)

        metrics_csv_path = os.path.join(METRICS_DIR, f"history_{CFG['name']}.csv")
        save_history_csv(pl_model.history, metrics_csv_path)

        # Curvas de entrenamiento: siempre desde el CSV guardado, nunca dentro del training loop.
        if plot_training_curves:
            plot_training_curves_from_file(
                metrics_path=metrics_csv_path,
                subdir=os.path.join(PLOT_DIR, "training_curves"),
                filename=f"training_curves_{CFG['name']}.png",
                beta_warmup=CFG.get("beta_warmup", None),
                adv_start_epoch=CFG.get("adv_start_epoch", None),
                max_epochs=CFG.get("max_epochs", None),
                save=True,
            )

        # Evaluar con pesos del mejor checkpoint
        if best_ckpt_path:
            print("Cargando best.ckpt para evaluación...")
            _safe_call(
                "cargar best.ckpt",
                load_pretrained_weights,
                pl_model, best_ckpt_path, True
            )
    else:
        best_ckpt_path = ckpt_best.best_model_path
        print("run_training=False. Modelo listo pero no entrenado.")
        print("Ruta esperada de métricas CSV:", metrics_csv_path)

        if plot_training_curves and os.path.exists(metrics_csv_path):
            plot_training_curves_from_file(
                metrics_path=metrics_csv_path,
                subdir=os.path.join(PLOT_DIR, "training_curves"),
                filename=f"training_curves_{CFG['name']}.png",
                beta_warmup=CFG.get("beta_warmup", None),
                adv_start_epoch=CFG.get("adv_start_epoch", None),
                max_epochs=CFG.get("max_epochs", None),
                save=True,
            )

    # ── 6. Análisis visual posterior opcional ─────────────────────────────────
    if not run_post_training_analysis:
        print("\nEntrenamiento finalizado sin análisis visual adicional.")
        print("CSV métricas:", metrics_csv_path)
        print("Curvas guardadas en:", os.path.join(PLOT_DIR, "training_curves"))

        return {
            "experiment_name": experiment_name,
            "cfg": CFG,
            "dirs": EXP_DIRS,
            "model": pl_model,
            "dm": dm,
            "trainer": trainer,
            "ckpt_best": ckpt_best,
            "best_ckpt_path": best_ckpt_path,
            "metrics_csv_path": metrics_csv_path,
            "codebook": None,
        }

    # ── 7. Reconstrucción de validación ───────────────────────────────────────
    print("\n── Reconstrucción de validación ──")
    _safe_call(
        "reconstruct_val",
        reconstruct_val,
        pl_model, dm,
        n_examples=n_examples,
        subdir="reconstruction",
        use_mu_for_recon=CFG.get("use_mu_for_recon", None),
    )

    # ── 8. Construir codebook ─────────────────────────────────────────────────
    print("\n── Construyendo codebook ──")
    codebook = None
    try:
        codebook_loader = DataLoader(
            dm.train_ds, batch_size=64, shuffle=False, num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
        _codebook_path = os.path.join(CODEBOOK_DIR, "codebook.pt")
        codebook = build_codebook(
            model=pl_model.model,
            dataloader=codebook_loader,
            use_mean=True,
            device=DEVICE,
            save_path=_codebook_path,
        )
        # Actualizar global CODEBOOK_PATH al del experimento activo
        globals()["CODEBOOK_PATH"] = _codebook_path
    except Exception as ex:
        print(f"[AVISO] build_codebook falló: {ex}")

    # ── 9. PCA del codebook ───────────────────────────────────────────────────
    if codebook is not None:
        print("\n── PCA del espacio latente ──")
        _safe_call(
            "plot_latent_pca_and_histogram",
            plot_latent_pca_and_histogram,
            codebook,
            subdir="latent_analysis",
        )

    # ── 10. Síntesis granular desde codebook ──────────────────────────────────
    if run_synthesis and codebook is not None:
        print("\n── Síntesis granular desde codebook ──")
        synth_subdir = os.path.join(CFG["name"], "synthesis")
        # Guardar synth_configs.json en carpeta del experimento
        try:
            synth_cfg_path = os.path.join(CONFIG_DIR, "synth_configs.json")
            with open(synth_cfg_path, "w") as f:
                json.dump(SYNTH_CONFIGS, f, indent=4)
        except Exception as ex:
            print(f"[AVISO] No se pudo guardar synth_configs.json: {ex}")

        _safe_call(
            "generate_synth_configs",
            generate_synth_configs,
            pl_model,
            codebook,
            configs=SYNTH_CONFIGS,
            seed=CFG["seed"],
            subdir=synth_subdir,
        )
    elif run_synthesis and codebook is None:
        print("[AVISO] Síntesis omitida: codebook no disponible.")

    print("\n" + "═" * 80)
    print(f"  PIPELINE COMPLETADO: {experiment_name}")
    print("═" * 80)

    return {
        "experiment_name": experiment_name,
        "cfg":             CFG,
        "dirs":            EXP_DIRS,
        "model":           pl_model,
        "dm":              dm,
        "trainer":         trainer,
        "ckpt_best":       ckpt_best,
        "best_ckpt_path":  best_ckpt_path,
        "metrics_csv_path": metrics_csv_path,
        "codebook":        codebook,
    }


print("run_full_experiment_pipeline definido.")

