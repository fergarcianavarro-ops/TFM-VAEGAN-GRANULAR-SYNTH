from ..common import *



class StopWhenMetricBelow(pl.Callback):
    """
    Para el entrenamiento cuando una métrica baja de cierto umbral,
    pero solo a partir de una época mínima.

    Versión robusta:
    - se dispara una sola vez
    - marca `has_stopped` antes de pedir parada
    - no imprime dentro del callback para evitar bucles/RecursionError
      con Rich/Colab/PyTorch Lightning.
    """

    def __init__(
        self,
        monitor: str = "val_rec",
        threshold: float = 1.0,
        min_epoch: int = 0,
    ):
        super().__init__()
        self.monitor = monitor
        self.threshold = threshold
        self.min_epoch = min_epoch
        self.has_stopped = False

    def on_validation_epoch_end(self, trainer, pl_module):
        # Si ya se disparó, no volver a entrar.
        if self.has_stopped:
            return

        current_epoch = trainer.current_epoch

        # No permitir parada antes de la época mínima.
        if current_epoch < self.min_epoch:
            return

        metrics = trainer.callback_metrics

        if self.monitor not in metrics:
            return

        value = metrics[self.monitor]
        if hasattr(value, "detach"):
            value = value.detach().cpu().item()
        else:
            value = float(value)

        if value < self.threshold:
            # Importante: marcar antes de cualquier otro efecto.
            self.has_stopped = True
            trainer.should_stop = True

            # Guardamos el mensaje para imprimirlo una sola vez tras trainer.fit().
            pl_module.curriculum_stop_message = (
                f"[CURRICULUM] {self.monitor}={value:.4f} "
                f"< {self.threshold:.4f} y epoch={current_epoch} "
                f">= min_epoch={self.min_epoch}. Parando fase actual."
            )


def build_callbacks_and_logger(cfg: dict, dirs: dict):
    """
    Guarda únicamente:
    - checkpoints/best.ckpt: mejor modelo según val_rec
    - checkpoints/last.ckpt: último estado del entrenamiento

    No guarda top 3 ni checkpoints periódicos para ahorrar espacio.
    """

    ckpt_best = ModelCheckpoint(
        dirpath=dirs["ckpt_dir"],
        filename="best",
        monitor="val_rec",
        mode="min",
        save_top_k=1,
        save_last=True,
        verbose=True,
    )

    early_stop = EarlyStopping(
        monitor="val_total",
        patience=cfg["early_stop_patience"],
        mode="min",
        verbose=True,
    )

    csv_logger = CSVLogger(
        save_dir=dirs["log_dir"],
        name="logs",
        version=0,
    )

    callbacks = [ckpt_best, early_stop]

    # Añadir el callback de curriculum solo una vez y solo si la config lo pide.
    if cfg.get("stop_when_metric_below", False):
        callbacks.append(
            StopWhenMetricBelow(
                monitor=cfg.get("stop_monitor", "val_rec"),
                threshold=cfg.get("stop_threshold", 1.0),
                min_epoch=cfg.get("stop_min_epoch", 0),
            )
        )

        print(
            f"[CURRICULUM] StopWhenMetricBelow activado: "
            f"{cfg.get('stop_monitor', 'val_rec')} < {cfg.get('stop_threshold', 1.0)} "
            f"a partir de epoch {cfg.get('stop_min_epoch', 0)}"
        )

    return callbacks, csv_logger, ckpt_best
