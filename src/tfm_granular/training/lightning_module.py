from ..common import *
from ..models.vae_rnn_gan import VaeRnnGan
from ..models.decoder import Discriminator1D
from ..models.overlap_add import overlap_add
from .losses import (
    multiscale_stft_loss,
    kl_divergence,
    lsgan_disc_loss,
    lsgan_gen_loss,
    beta_schedule,
    lambda_adv_schedule,
    temporal_l1_loss,
    rms_loss,
)

class GranularLightningModule(pl.LightningModule):

    def __init__(
        self,
        grain_size,
        dz,
        rnn_hidden,
        hop_size,
        lr_gen,
        lr_disc,
        beta_max,
        beta_warmup,
        adv_start_epoch,
        lambda_adv_max,
        lambda_adv_warmup,
        decoder_type="temporal",
        decoder_hidden=512,
        use_rnn=False,
        use_postnet=False,
        use_adversarial=False,
        use_mu_for_recon=True,
        lambda_time=1.0,
        lambda_rms=0.0,
        rnn_residual_scale=0.1,
        grad_clip=5.0,
    ):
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

        self._tbuf = {k: [] for k in [
            "rec", "time", "rms", "kl", "kl_raw",
            "gen_adv", "gen_adv_raw", "disc", "total"
        ]}
        self._vbuf = {k: [] for k in ["rec", "time", "rms", "kl", "kl_raw", "total"]}

        self.history = {k: [] for k in [
            "train_rec", "train_time", "train_rms", "train_kl", "train_kl_raw",
            "train_gen_adv", "train_gen_adv_raw", "train_disc", "train_total",
            "val_rec", "val_time", "val_rms", "val_kl", "val_kl_raw", "val_total",
            "beta", "lambda_adv"
        ]}

    @property
    def cur_beta(self):
        return beta_schedule(self.current_epoch, self.hparams.beta_max, self.hparams.beta_warmup)

    @property
    def cur_lambda(self):
        if not self.hparams.use_adversarial:
            return 0.0
        return lambda_adv_schedule(
            self.current_epoch,
            self.hparams.adv_start_epoch,
            self.hparams.lambda_adv_warmup,
            self.hparams.lambda_adv_max
        )

    @property
    def adv_active(self):
        return self.cur_lambda > 0.0

    def configure_optimizers(self):
        opt_g = torch.optim.Adam(self.model.parameters(), lr=self.hparams.lr_gen, betas=(0.5, 0.9))
        opt_d = torch.optim.Adam(self.disc.parameters(), lr=self.hparams.lr_disc, betas=(0.5, 0.9))
        return [opt_g, opt_d]

    def _target_wav(self, batch):
        return overlap_add(batch, self.hparams.hop_size)

    def _match_lengths(self, wav_real, wav_fake):
        min_len = min(wav_real.shape[-1], wav_fake.shape[-1])
        return wav_real[:, :min_len], wav_fake[:, :min_len]

    def _forward_model(self, x):
        return self.model(
            x,
            use_rnn=self.hparams.use_rnn,
            apply_postnet=self.hparams.use_postnet,
            use_mu_for_recon=self.hparams.use_mu_for_recon,
        )

    def _reconstruction_losses(self, wav_real, wav_fake, mu, logvar):
        l_rec = multiscale_stft_loss(wav_real, wav_fake)
        l_time = temporal_l1_loss(wav_real, wav_fake)
        l_rms = rms_loss(wav_real, wav_fake) if self.hparams.lambda_rms > 0 else torch.tensor(0.0, device=self.device)
        l_kl_raw = kl_divergence(mu, logvar)
        l_kl = self.cur_beta * l_kl_raw
        return l_rec, l_time, l_rms, l_kl, l_kl_raw

    def training_step(self, batch, batch_idx):
        opt_g, opt_d = self.optimizers()
        x = batch

        wav_real = self._target_wav(x)
        wav_fake, mu, logvar = self._forward_model(x)
        wav_real, wav_fake = self._match_lengths(wav_real, wav_fake)

        l_rec, l_time, l_rms, l_kl, l_kl_raw = self._reconstruction_losses(wav_real, wav_fake, mu, logvar)

        l_disc = torch.tensor(0.0, device=self.device)
        if self.adv_active:
            opt_d.zero_grad()
            real_scores = self.disc(wav_real.detach())
            fake_scores = self.disc(wav_fake.detach())
            l_disc = lsgan_disc_loss(real_scores, fake_scores)
            self.manual_backward(l_disc)
            nn.utils.clip_grad_norm_(self.disc.parameters(), self.hparams.grad_clip)
            opt_d.step()

        opt_g.zero_grad()

        l_adv_raw = torch.tensor(0.0, device=self.device)
        l_adv = torch.tensor(0.0, device=self.device)

        if self.adv_active:
            fake_scores_for_g = self.disc(wav_fake)
            l_adv_raw = lsgan_gen_loss(fake_scores_for_g)
            l_adv = self.cur_lambda * l_adv_raw

        loss_g = (
            l_rec
            + self.hparams.lambda_time * l_time
            + self.hparams.lambda_rms * l_rms
            + l_kl
            + l_adv
        )

        self.manual_backward(loss_g)
        nn.utils.clip_grad_norm_(self.model.parameters(), self.hparams.grad_clip)
        opt_g.step()

        self.log_dict({
            "train_rec": l_rec.detach(),
            "train_time": l_time.detach(),
            "train_rms": l_rms.detach(),
            "train_kl": l_kl.detach(),
            "train_kl_raw": l_kl_raw.detach(),
            "train_gen_adv": l_adv.detach(),
            "train_gen_adv_raw": l_adv_raw.detach(),
            "train_disc": l_disc.detach(),
            "train_total": loss_g.detach(),
            "beta": self.cur_beta,
            "lambda_adv": self.cur_lambda,
        }, prog_bar=False, on_step=False, on_epoch=True)

        self._tbuf["rec"].append(l_rec.detach().item())
        self._tbuf["time"].append(l_time.detach().item())
        self._tbuf["rms"].append(l_rms.detach().item())
        self._tbuf["kl"].append(l_kl.detach().item())
        self._tbuf["kl_raw"].append(l_kl_raw.detach().item())
        self._tbuf["gen_adv"].append(l_adv.detach().item())
        self._tbuf["gen_adv_raw"].append(l_adv_raw.detach().item())
        self._tbuf["disc"].append(l_disc.detach().item())
        self._tbuf["total"].append(loss_g.detach().item())

        return loss_g

    def validation_step(self, batch, batch_idx):
        x = batch
        wav_real = self._target_wav(x)
        wav_fake, mu, logvar = self._forward_model(x)
        wav_real, wav_fake = self._match_lengths(wav_real, wav_fake)

        l_rec, l_time, l_rms, l_kl, l_kl_raw = self._reconstruction_losses(wav_real, wav_fake, mu, logvar)

        l_total = (
            l_rec
            + self.hparams.lambda_time * l_time
            + self.hparams.lambda_rms * l_rms
            + l_kl
        )

        self.log_dict({
            "val_rec": l_rec.detach(),
            "val_time": l_time.detach(),
            "val_rms": l_rms.detach(),
            "val_kl": l_kl.detach(),
            "val_kl_raw": l_kl_raw.detach(),
            "val_total": l_total.detach(),
        }, prog_bar=True, on_step=False, on_epoch=True)

        self._vbuf["rec"].append(l_rec.detach().item())
        self._vbuf["time"].append(l_time.detach().item())
        self._vbuf["rms"].append(l_rms.detach().item())
        self._vbuf["kl"].append(l_kl.detach().item())
        self._vbuf["kl_raw"].append(l_kl_raw.detach().item())
        self._vbuf["total"].append(l_total.detach().item())

        return {"val_total": l_total.detach(), "wav_real": wav_real.detach(), "wav_fake": wav_fake.detach()}

    def on_train_epoch_end(self):
        tr = {k: np.mean(v) if v else 0.0 for k, v in self._tbuf.items()}

        self.history["train_rec"].append(tr["rec"])
        self.history["train_time"].append(tr["time"])
        self.history["train_rms"].append(tr["rms"])
        self.history["train_kl"].append(tr["kl"])
        self.history["train_kl_raw"].append(tr["kl_raw"])
        self.history["train_gen_adv"].append(tr["gen_adv"])
        self.history["train_gen_adv_raw"].append(tr["gen_adv_raw"])
        self.history["train_disc"].append(tr["disc"])
        self.history["train_total"].append(tr["total"])
        self.history["beta"].append(self.cur_beta)
        self.history["lambda_adv"].append(self.cur_lambda)

        adv_str = f" | gen_adv={tr['gen_adv']:.5f} disc={tr['disc']:.5f}" if self.adv_active else " | adv=OFF"
        print(
            f"E{self.current_epoch:03d} | rec={tr['rec']:.4f} | time={tr['time']:.4f} | rms={tr['rms']:.4f} "
            f"| kl={tr['kl']:.5f}{adv_str} | total={tr['total']:.4f} "
            f"| β={self.cur_beta:.5f} | λ={self.cur_lambda:.5f}"
        )

        for k in self._tbuf:
            self._tbuf[k].clear()

    def on_validation_epoch_end(self):
        if getattr(self.trainer, "sanity_checking", False):
            for k in self._vbuf:
                self._vbuf[k].clear()
            return

        vr = {k: np.mean(v) if v else 0.0 for k, v in self._vbuf.items()}

        self.history["val_rec"].append(vr["rec"])
        self.history["val_time"].append(vr["time"])
        self.history["val_rms"].append(vr["rms"])
        self.history["val_kl"].append(vr["kl"])
        self.history["val_kl_raw"].append(vr["kl_raw"])
        self.history["val_total"].append(vr["total"])

        print(
            f"     [VAL] rec={vr['rec']:.4f} time={vr['time']:.4f} rms={vr['rms']:.4f} "
            f"kl={vr['kl']:.5f} total={vr['total']:.4f}"
        )

        for k in self._vbuf:
            self._vbuf[k].clear()