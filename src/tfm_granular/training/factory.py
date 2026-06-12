from ..common import *
from .lightning_module import GranularLightningModule

# ── Instanciar modelo y trainer desde CFG ─────────────────────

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


def build_trainer_from_config(cfg: dict, callbacks, logger):
    return pl.Trainer(
        max_epochs=cfg["max_epochs"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )


def print_experiment_summary(cfg: dict):
    print("=" * 80)
    print(f"EXPERIMENTO: {cfg['name']}")
    print(cfg["description"])
    print(f"Dataset sintético: {cfg['use_synthetic_dataset']}")

    if not cfg["use_synthetic_dataset"]:
        print(f"NSynth families: {cfg.get('nsynth_families', None)}")
        print(f"NSynth sources : {cfg.get('nsynth_sources', None)}")

    print(f"Decoder: {cfg['decoder_type']}")
    print(
        f"use_rnn: {cfg['use_rnn']} | "
        f"use_postnet: {cfg['use_postnet']} | "
        f"use_adversarial: {cfg['use_adversarial']}"
    )
    print(f"use_mu_for_recon: {cfg['use_mu_for_recon']}")
    print(f"beta_max: {cfg['beta_max']} | beta_warmup: {cfg['beta_warmup']}")
    print(f"lambda_time: {cfg['lambda_time']} | lambda_rms: {cfg['lambda_rms']}")
    print(f"lambda_adv_max: {cfg['lambda_adv_max']} | adv_start_epoch: {cfg['adv_start_epoch']}")
    print(f"max_epochs: {cfg['max_epochs']}")
    print("=" * 80)


def load_pretrained_weights(pl_model, ckpt_path: str, strict: bool = True, cfg: dict | None = None):
    """
    Carga pesos desde un checkpoint previo en un LightningModule ya creado.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"No existe el checkpoint de pretraining: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=(cfg or {}).get("device", DEFAULT_DEVICE))
    state_dict = ckpt["state_dict"]

    result = pl_model.load_state_dict(state_dict, strict=strict)

    print("Checkpoint cargado desde:")
    print(ckpt_path)

    if not strict:
        print("Missing keys:", result.missing_keys)
        print("Unexpected keys:", result.unexpected_keys)

    return pl_model

