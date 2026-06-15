"""Modelo granular VAE/RNN/GAN configurable."""
from __future__ import annotations

import torch
from torch import nn

from .decoder import PostNet, SpectralDecoder, TemporalGrainDecoder
from .encoder import GrainEncoder, LatentRNN, reparameterize
from .overlap_add import overlap_add


class VaeRnnGan(nn.Module):
    def __init__(
        self,
        grain_size: int,
        dz: int,
        rnn_hidden: int,
        hop_size: int,
        decoder_type: str = "temporal",
        decoder_hidden: int = 512,
        rnn_residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.hop_size = hop_size
        self.encoder = GrainEncoder(grain_size, dz)
        self.rnn = LatentRNN(dz, rnn_hidden, residual_scale=rnn_residual_scale)
        if decoder_type == "temporal":
            self.decoder = TemporalGrainDecoder(dz, grain_size, decoder_hidden)
        elif decoder_type == "spectral":
            self.decoder = SpectralDecoder(dz, grain_size)
        else:
            raise ValueError("decoder_type debe ser 'temporal' o 'spectral'.")
        self.postnet = PostNet()

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)

    def decode(
        self,
        z: torch.Tensor,
        use_rnn: bool = True,
        apply_postnet: bool = True,
        return_grains: bool = False,
    ):
        latent = self.rnn(z) if use_rnn else z
        grains = self.decoder(latent)
        wav = overlap_add(grains, self.hop_size)
        if apply_postnet:
            wav = self.postnet(wav)
        return (wav, grains) if return_grains else wav

    def forward(
        self,
        x: torch.Tensor,
        use_rnn: bool = True,
        apply_postnet: bool = True,
        use_mu_for_recon: bool = False,
        return_grains: bool = False,
    ):
        mu, logvar = self.encode(x)
        z = mu if use_mu_for_recon else reparameterize(mu, logvar)
        decoded = self.decode(z, use_rnn, apply_postnet, return_grains)
        if return_grains:
            wav, grains = decoded
            return wav, mu, logvar, grains
        return decoded, mu, logvar
