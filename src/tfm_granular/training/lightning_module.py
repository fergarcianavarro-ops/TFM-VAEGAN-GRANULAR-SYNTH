"""LightningModule para los tres experimentos del TFM."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytorch_lightning as pl
import torch

from ..models.decoder import Discriminator1D
from ..models.overlap_add import overlap_add
from ..models.vae_rnn_gan import VaeRnnGan
from .losses import (
    beta_schedule,
    kl_divergence,
    lambda_adv_schedule,
    lsgan_disc_loss,
    lsgan_gen_loss,
    multiscale_stft_loss,
    rms_loss,
    temporal_l1_loss,
)


class GranularLightningModule(pl.LightningModule):
    def __init__(
        self,
        grain_size: int,
        dz: int,
        rnn_hidden: int,
        hop_size: int,
        lr_gen: float,
        lr_disc: float,
        beta_max: float,
        beta_warmup: int,
        adv_start_epoch: int,
        lambda_adv_max: float,
        lambda_adv_warmup: int,
        decoder_type: str = "temporal",
        decoder_hidden: int = 512,
        use_rnn: bool = False,
        use_postnet: bool = False,
        use_adversarial: bool = False,
        use_mu_for_recon: bool = True,
        lambda_time: float = 1.0,
        lambda_rms: float = 0.0,
        rnn_residual_scale: float = 0.1,
        grad_clip: float = 5.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False
        self.model = VaeRnnGan(
            grain_size=grain_size,
            dz=dz,
            rnn_hidden=rnn_hidden,
            hop_size=hop_size,
            decoder_type=decoder_type,
            decoder_hidden=decoder_hidden,
            rnn_residual_scale=rnn_residual_scale,
        )
        self.disc = Discriminator1D()
        self._train_buffer = defaultdict(list)
        self._val_buffer = defaultdict(list)
        self.history: dict[str, list[float]] = defaultdict(list)

    @property
    def current_beta(self) -> float:
        return beta_schedule(self.current_epoch, self.hparams.beta_max, self.hparams.beta_warmup)

    @property
    def current_lambda_adv(self) -> float:
        if not self.hparams.use_adversarial:
            return 0.0
        return lambda_adv_schedule(
            self.current_epoch,
            self.hparams.adv_start_epoch,
            self.hparams.lambda_adv_warmup,
            self.hparams.lambda_adv_max,
        )

    def configure_optimizers(self):
        generator = torch.optim.Adam(self.model.parameters(), lr=self.hparams.lr_gen, betas=(0.5, 0.9))
        discriminator = torch.optim.Adam(self.disc.parameters(), lr=self.hparams.lr_disc, betas=(0.5, 0.9))
        return [generator, discriminator]

    def _forward(self, batch: torch.Tensor):
        real = overlap_add(batch, self.hparams.hop_size)
        fake, mu, logvar = self.model(
            batch,
            use_rnn=self.hparams.use_rnn,
            apply_postnet=self.hparams.use_postnet,
            use_mu_for_recon=self.hparams.use_mu_for_recon,
        )
        length = min(real.shape[-1], fake.shape[-1])
        return real[..., :length], fake[..., :length], mu, logvar

    def _losses(self, real, fake, mu, logvar) -> dict[str, torch.Tensor]:
        rec = multiscale_stft_loss(real, fake)
        time = temporal_l1_loss(real, fake)
        rms = rms_loss(real, fake) if self.hparams.lambda_rms > 0 else real.new_zeros(())
        kl_raw = kl_divergence(mu, logvar)
        kl = kl_raw * self.current_beta
        return {"rec": rec, "time": time, "rms": rms, "kl_raw": kl_raw, "kl": kl}

    def training_step(self, batch: torch.Tensor, batch_idx: int):
        opt_g, opt_d = self.optimizers()
        real, fake, mu, logvar = self._forward(batch)
        values = self._losses(real, fake, mu, logvar)
        disc_loss = real.new_zeros(())

        if self.current_lambda_adv > 0:
            self.toggle_optimizer(opt_d)
            opt_d.zero_grad()
            disc_loss = lsgan_disc_loss(self.disc(real.detach()), self.disc(fake.detach()))
            self.manual_backward(disc_loss)
            self.clip_gradients(opt_d, gradient_clip_val=self.hparams.grad_clip, gradient_clip_algorithm="norm")
            opt_d.step()
            self.untoggle_optimizer(opt_d)

        self.toggle_optimizer(opt_g)
        opt_g.zero_grad()
        adv_raw = lsgan_gen_loss(self.disc(fake)) if self.current_lambda_adv > 0 else real.new_zeros(())
        adv = adv_raw * self.current_lambda_adv
        total = (
            values["rec"]
            + self.hparams.lambda_time * values["time"]
            + self.hparams.lambda_rms * values["rms"]
            + values["kl"]
            + adv
        )
        self.manual_backward(total)
        self.clip_gradients(opt_g, gradient_clip_val=self.hparams.grad_clip, gradient_clip_algorithm="norm")
        opt_g.step()
        self.untoggle_optimizer(opt_g)

        logged = {**values, "gen_adv_raw": adv_raw, "gen_adv": adv, "disc": disc_loss, "total": total}
        self.log_dict(
            {f"train_{key}": value.detach() for key, value in logged.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=batch.shape[0],
        )
        for key, value in logged.items():
            self._train_buffer[key].append(float(value.detach().cpu()))
        return total

    def validation_step(self, batch: torch.Tensor, batch_idx: int):
        real, fake, mu, logvar = self._forward(batch)
        values = self._losses(real, fake, mu, logvar)
        total = (
            values["rec"]
            + self.hparams.lambda_time * values["time"]
            + self.hparams.lambda_rms * values["rms"]
            + values["kl"]
        )
        logged = {**values, "total": total}
        self.log_dict(
            {f"val_{key}": value.detach() for key, value in logged.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=key_progbar(logged),
            batch_size=batch.shape[0],
        )
        for key, value in logged.items():
            self._val_buffer[key].append(float(value.detach().cpu()))
        return total

    def on_train_epoch_end(self) -> None:
        for key, values in self._train_buffer.items():
            self.history[f"train_{key}"].append(float(np.mean(values)) if values else float("nan"))
        self.history["beta"].append(float(self.current_beta))
        self.history["lambda_adv"].append(float(self.current_lambda_adv))
        self._train_buffer.clear()

    def on_validation_epoch_end(self) -> None:
        if getattr(self.trainer, "sanity_checking", False):
            self._val_buffer.clear()
            return
        for key, values in self._val_buffer.items():
            self.history[f"val_{key}"].append(float(np.mean(values)) if values else float("nan"))
        self._val_buffer.clear()


def key_progbar(values: dict[str, torch.Tensor]) -> bool:
    # Lightning aplica el mismo valor prog_bar a todo el dict. Mantenerlo False evita una barra saturada.
    return False
