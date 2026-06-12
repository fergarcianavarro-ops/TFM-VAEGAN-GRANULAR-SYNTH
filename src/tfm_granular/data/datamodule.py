from ..common import *
from .dataset import SyntheticGrainDataset, AudioFileGrainDataset

class GranularDataModule(pl.LightningDataModule):
    """
    DataModule configurable para dataset sintético o audio real/NSynth.

    Si use_synthetic=False, permite filtrar NSynth por:
        families: lista de familias instrumentales
        sources : lista de fuentes sonoras

    Ejemplos:
        families=["keyboard"], sources=["acoustic"]
        families=["synth_lead"], sources=["synthetic"]
        families=None, sources=None  -> usa todo NSynth
    """

    def __init__(
        self,
        grain_size: int,
        hop_size: int,
        g: int,
        sample_rate: int,
        batch_size: int,
        val_fraction: float,
        use_synthetic: bool = True,
        num_samples: int = 2000,
        audio_dir: Optional[str] = None,
        max_files: Optional[int] = None,
        stride_seqs: Optional[int] = None,
        num_workers: int = 0,
        seed: int = 42,
        families: Optional[list] = None,
        sources: Optional[list] = None,
    ):
        super().__init__()

        self.grain_size = grain_size
        self.hop_size = hop_size
        self.g = g
        self.sample_rate = sample_rate
        self.batch_size = batch_size
        self.val_fraction = val_fraction

        self.use_synthetic = use_synthetic
        self.num_samples = num_samples

        self.audio_dir = audio_dir
        self.max_files = max_files
        self.stride_seqs = stride_seqs

        self.num_workers = num_workers
        self.seed = seed

        # Filtros NSynth
        self.families = families
        self.sources = sources

    def setup(self, stage=None):
        if self.use_synthetic:
            full = SyntheticGrainDataset(
                num_samples=self.num_samples,
                sample_rate=self.sample_rate,
                grain_size=self.grain_size,
                hop_size=self.hop_size,
                g=self.g,
                seed=self.seed
            )

        else:
            if self.audio_dir is None:
                raise ValueError("Si use_synthetic=False, debes pasar audio_dir.")

            full = AudioFileGrainDataset(
                audio_dir=self.audio_dir,
                grain_size=self.grain_size,
                hop_size=self.hop_size,
                g=self.g,
                sample_rate=self.sample_rate,
                max_files=self.max_files,
                stride_seqs=self.stride_seqs,
                families=self.families,
                sources=self.sources,
            )

        n_val = max(1, int(len(full) * self.val_fraction))
        n_train = len(full) - n_val

        self.train_ds, self.val_ds = random_split(
            full,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(self.seed)
        )

        print("─" * 60)
        print(f"Dataset total: {len(full)} secuencias")
        print(f"Train: {n_train} | Val: {n_val}")

        if not self.use_synthetic:
            print("Filtro NSynth:")
            print("  Familias:", self.families if self.families is not None else "todas")
            print("  Fuentes :", self.sources if self.sources is not None else "todas")

        print("─" * 60)

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available()
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available()
        )

# ── Crear DataModule y sanity check OLA ───────────────────────
def build_datamodule_from_config(cfg: dict) -> GranularDataModule:
    return GranularDataModule(
        grain_size=cfg["grain_size"],
        hop_size=cfg["hop_size"],
        g=cfg["g"],
        sample_rate=cfg["sample_rate"],
        batch_size=cfg["batch_size"],
        val_fraction=cfg["val_fraction"],

        use_synthetic=cfg["use_synthetic_dataset"],
        num_samples=cfg["num_synthetic"],

        audio_dir=cfg["nsynth_audio_dir"],
        max_files=cfg["max_files_nsynth"],
        stride_seqs=cfg["stride_seqs"],

        num_workers=cfg["num_workers"],
        seed=cfg["seed"],

        families=cfg.get("nsynth_families", None),
        sources=cfg.get("nsynth_sources", None),
    )


dm = build_datamodule_from_config(CFG)
dm.setup()

batch = next(iter(dm.val_dataloader()))
print("Batch:", batch.shape)

wav_ola = overlap_add(batch[:4], HOP_SIZE)

sanity_dir = os.path.join(AUDIO_OUT_DIR, "sanity_ola")
for i in range(min(4, wav_ola.shape[0])):
    path = os.path.join(sanity_dir, f"ola_target_{i:02d}.wav")
    save_wav(wav_ola[i], path, SAMPLE_RATE)

print_audio_stats("OLA example", wav_ola[0])
display(Audio(to_numpy_1d(wav_ola[0]), rate=SAMPLE_RATE))