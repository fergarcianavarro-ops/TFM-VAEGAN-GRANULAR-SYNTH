from ..common import *
from ..models.encoder import reparameterize
from ..models.vae_rnn_gan import VaeRnnGan

CODEBOOK_PATH = os.path.join(os.environ.get("TFM_CODEBOOK_DIR", "checkpoints"), "codebook.pt")


@torch.no_grad()
def build_codebook(model: VaeRnnGan, dataloader: DataLoader, use_mean: bool = True, device: str = "cpu", save_path: Optional[str] = None) -> torch.Tensor:
    model = model.to(device).eval()
    all_z = []

    for batch in dataloader:
        batch = batch.to(device)
        mu, logvar = model.encode(batch)
        z = mu if use_mean else reparameterize(mu, logvar)
        all_z.append(z.reshape(-1, z.shape[-1]).detach().cpu())

    codebook = torch.cat(all_z, dim=0)

    print(f"Codebook construido: {codebook.shape}")
    print(f"  N latentes: {codebook.shape[0]:,}")
    print(f"  dz: {codebook.shape[1]}")

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(codebook, save_path)
        print(f"Codebook guardado en: {save_path}")

    return codebook


def load_codebook(path: str = CODEBOOK_PATH) -> torch.Tensor:
    codebook = torch.load(path, map_location="cpu")
    print(f"Codebook cargado desde: {path}")
    print(f"Forma: {codebook.shape}")
    return codebook