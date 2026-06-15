"""Callbacks y logger de PyTorch Lightning."""
from __future__ import annotations

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger


class StopWhenMetricBelow(pl.Callback):
    def __init__(self, monitor: str = "val_rec", threshold: float = 1.0, min_epoch: int = 0) -> None:
        super().__init__()
        self.monitor = monitor
        self.threshold = threshold
        self.min_epoch = min_epoch
        self.has_stopped = False

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if self.has_stopped or trainer.current_epoch < self.min_epoch:
            return
        value = trainer.callback_metrics.get(self.monitor)
        if value is None:
            return
        scalar = float(value.detach().cpu()) if hasattr(value, "detach") else float(value)
        if scalar < self.threshold:
            self.has_stopped = True
            trainer.should_stop = True
            pl_module.curriculum_stop_message = (
                f"[CURRICULUM] {self.monitor}={scalar:.4f} < {self.threshold:.4f} "
                f"a partir de la época {trainer.current_epoch}."
            )


def build_callbacks_and_logger(cfg: dict, dirs: dict):
    checkpoint = ModelCheckpoint(
        dirpath=dirs["ckpt_dir"],
        filename="best",
        monitor="val_rec",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    early_stopping = EarlyStopping(
        monitor="val_total",
        patience=cfg["early_stop_patience"],
        mode="min",
    )
    callbacks: list[pl.Callback] = [checkpoint, early_stopping]
    if cfg.get("stop_when_metric_below", False):
        callbacks.append(
            StopWhenMetricBelow(
                cfg.get("stop_monitor", "val_rec"),
                cfg.get("stop_threshold", 1.0),
                cfg.get("stop_min_epoch", 0),
            )
        )
    logger = CSVLogger(save_dir=dirs["log_dir"], name="csv", version=0)
    return callbacks, logger, checkpoint
