from ..common import *
from .encoder import GrainEncoder, LatentRNN, reparameterize
from .decoder import TemporalGrainDecoder, SpectralDecoder, PostNet
from .overlap_add import overlap_add

class VaeRnnGan(nn.Module):
    """
    Modelo granular configurable.
    """

    def __init__(
        self,
        grain_size: int,
        dz: int,
        rnn_hidden: int,
        hop_size: int,
        decoder_type: str = "spectral",
        decoder_hidden: int = 512,
        rnn_residual_scale: float = 0.1
    ):
        super().__init__()
        self.grain_size = grain_size
        self.dz = dz
        self.rnn_hidden = rnn_hidden
        self.hop_size = hop_size
        self.decoder_type = decoder_type

        self.encoder = GrainEncoder(grain_size=grain_size, dz=dz)
        self.rnn = LatentRNN(dz=dz, hidden=rnn_hidden, residual_scale=rnn_residual_scale)

        if decoder_type == "spectral":
            self.decoder = SpectralDecoder(dz=dz, grain_size=grain_size)
        elif decoder_type == "temporal":
            self.decoder = TemporalGrainDecoder(dz=dz, grain_size=grain_size, hidden_dim=decoder_hidden)
        else:
            raise ValueError(f"decoder_type desconocido: {decoder_type}")

        self.postnet = PostNet()

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z, use_rnn: bool = True, apply_postnet: bool = True, return_grains: bool = False):
        if use_rnn:
            z = self.rnn(z)

        grains = self.decoder(z)
        wav = overlap_add(grains, self.hop_size)

        if apply_postnet:
            wav = self.postnet(wav)

        if return_grains:
            return wav, grains

        return wav

    def forward(
        self,
        x,
        use_rnn: bool = True,
        apply_postnet: bool = True,
        use_mu_for_recon: bool = False,
        return_grains: bool = False
    ):
        mu, logvar = self.encode(x)
        z = mu if use_mu_for_recon else reparameterize(mu, logvar)

        if return_grains:
            wav, grains = self.decode(z, use_rnn=use_rnn, apply_postnet=apply_postnet, return_grains=True)
            return wav, mu, logvar, grains

        wav = self.decode(z, use_rnn=use_rnn, apply_postnet=apply_postnet)
        return wav, mu, logvar


