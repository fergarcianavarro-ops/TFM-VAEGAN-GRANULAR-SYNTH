from ..common import *

class SyntheticGrainDataset(Dataset):
    """
    Dataset sintético autocontenido: fundamental + armónicos + ruido.
    Devuelve tensores (g, grain_size), sin ventana Hann.
    """

    def __init__(
        self,
        num_samples: int,
        sample_rate: int,
        grain_size: int,
        hop_size: int,
        g: int,
        seed: int = 42,
        f0_min: float = 80.0,
        f0_max: float = 900.0,
        noise_amp: float = 0.05
    ):
        self.num_samples = num_samples
        self.sample_rate = sample_rate
        self.grain_size = grain_size
        self.hop_size = hop_size
        self.g = g
        self.seed = seed
        self.f0_min = f0_min
        self.f0_max = f0_max
        self.noise_amp = noise_amp
        self.sig_len = hop_size * (g - 1) + grain_size

        self.grains_list = []
        rng = np.random.default_rng(seed)

        print(f"Generando {num_samples} señales sintéticas...")
        print(f"Longitud de señal: {self.sig_len} muestras ({self.sig_len / sample_rate:.3f} s)")

        for _ in range(num_samples):
            sig = self._generate_signal(rng)
            grains = self._extract_grains(sig)
            self.grains_list.append(grains)

        print("Dataset sintético listo.")
        print("Ejemplo shape:", self.grains_list[0].shape)

    def __len__(self):
        return len(self.grains_list)

    def __getitem__(self, idx):
        return torch.from_numpy(self.grains_list[idx]).float()

    def _generate_signal(self, rng: np.random.Generator) -> np.ndarray:
        t = np.linspace(
            0,
            self.sig_len / self.sample_rate,
            self.sig_len,
            endpoint=False,
            dtype=np.float32
        )

        f0 = rng.uniform(self.f0_min, self.f0_max)
        a1 = rng.uniform(0.8, 1.0)
        a2 = rng.uniform(0.3, 0.6)
        a3 = rng.uniform(0.1, 0.35)

        p1 = rng.uniform(0, 2 * np.pi)
        p2 = rng.uniform(0, 2 * np.pi)
        p3 = rng.uniform(0, 2 * np.pi)

        sig = (
            a1 * np.sin(2 * np.pi * f0 * t + p1)
            + a2 * np.cos(2 * np.pi * 2 * f0 * t + p2)
            + a3 * np.sin(2 * np.pi * 3 * f0 * t + p3)
        )

        sig += self.noise_amp * rng.standard_normal(self.sig_len)
        sig = sig / (np.abs(sig).max() + 1e-8)

        return sig.astype(np.float32)

    def _extract_grains(self, sig: np.ndarray) -> np.ndarray:
        grains = []
        for i in range(self.g):
            start = i * self.hop_size
            end = start + self.grain_size
            grains.append(sig[start:end])
        return np.stack(grains).astype(np.float32)


class AudioFileGrainDataset(Dataset):
    """
    Dataset de .wav reales, pensado para NSynth.

    Extrae varias secuencias de g granos por archivo, sin ventana Hann.

    Permite filtrar NSynth por:
        families = ["keyboard"], ["guitar"], etc.
        sources  = ["acoustic"], ["electronic"], ["synthetic"], etc.

    Ejemplo de nombre NSynth:
        bass_electronic_027-052-025.wav
    """

    @staticmethod
    def parse_nsynth_filename(fname: str):
        """
        Parsea nombres tipo NSynth.

        Ejemplos:
            bass_electronic_027-052-025.wav
                -> family='bass'
                -> source='electronic'
                -> note_info='027-052-025'

                    -> family='synth_lead'
                -> source='synthetic'
                -> note_info='027-052-025'
        """
        stem = os.path.splitext(os.path.basename(fname))[0]
        parts = stem.split("_")

        if len(parts) < 3:
            raise ValueError(f"Nombre NSynth no válido: {fname}")

        note_info = parts[-1]
        source = parts[-2]
        family = "_".join(parts[:-2])

        return family, source, note_info

    def __init__(
        self,
        audio_dir: str,
        grain_size: int,
        hop_size: int,
        g: int,
        sample_rate: int,
        max_files: Optional[int] = None,
        stride_seqs: Optional[int] = None,
        families: Optional[list] = None,
        sources: Optional[list] = None,
    ):
        self.audio_dir = audio_dir
        self.grain_size = grain_size
        self.hop_size = hop_size
        self.g = g
        self.sample_rate = sample_rate
        self.stride_seqs = stride_seqs
        self.families = families
        self.sources = sources

        # ======================================================
        # 1. Listar archivos wav
        # ======================================================
        all_files = sorted([
            os.path.join(audio_dir, f)
            for f in os.listdir(audio_dir)
            if f.lower().endswith(".wav")
        ])

        # ======================================================
        # 2. Filtrar por familia / fuente si se pide
        # ======================================================
        files = []

        for fpath in all_files:
            fname = os.path.basename(fpath)

            try:
                family, source, note_info = self.parse_nsynth_filename(fname)
            except Exception:
                # Si no sigue formato NSynth, lo dejamos pasar solo si no hay filtros.
                if families is None and sources is None:
                    files.append(fpath)
                continue

            if families is not None and family not in families:
                continue

            if sources is not None and source not in sources:
                continue

            files.append(fpath)

        # ======================================================
        # 3. Limitar número de archivos tras el filtrado
        # ======================================================
        if max_files is not None:
            files = files[:max_files]

        print("─" * 60)
        print("Dataset de audio real / NSynth")
        print("Audio dir:", audio_dir)
        print("Familias:", families if families is not None else "todas")
        print("Fuentes:", sources if sources is not None else "todas")
        print(f"Archivos .wav totales en carpeta: {len(all_files)}")
        print(f"Archivos tras filtro: {len(files)}")

        if len(files) > 0:
            print("Ejemplos:")
            for f in files[:5]:
                print(" ", os.path.basename(f))
        print("─" * 60)

        if len(files) == 0:
            raise ValueError(
                "No se encontró ningún archivo tras aplicar el filtro. "
                "Revisa audio_dir, families y sources."
            )

        # ======================================================
        # 4. Cargar audio y extraer secuencias
        # ======================================================
        self.data = []
        self.file_paths = []
        self.sequence_starts = []
        self.metadata = []

        failed = 0

        for fpath in files:
            try:
                sig, sr = sf.read(fpath, dtype="float32")

                if sig.ndim > 1:
                    sig = sig.mean(axis=1)

                if sr != sample_rate:
                    sig = librosa.resample(
                        sig,
                        orig_sr=sr,
                        target_sr=sample_rate
                    )

                sig = sig.astype(np.float32)
                sig = sig / (np.abs(sig).max() + 1e-8)

                seqs = self._extract_all_sequences(sig)

                try:
                    family, source, note_info = self.parse_nsynth_filename(fpath)
                except Exception:
                    family, source, note_info = None, None, None

                for grains, start in seqs:
                    self.data.append(torch.from_numpy(grains).float())
                    self.file_paths.append(fpath)
                    self.sequence_starts.append(start)
                    self.metadata.append({
                        "file": os.path.basename(fpath),
                        "family": family,
                        "source": source,
                        "note_info": note_info,
                        "sequence_start": start,
                    })

            except Exception as ex:
                failed += 1
                print(f"Archivo omitido: {fpath}")
                print("Error:", ex)

        print(f"Dataset cargado: {len(self.data)} secuencias de {g} granos.")
        print(f"Archivos fallidos: {failed}")

        if len(self.data) == 0:
            raise ValueError(
                "El dataset no contiene ninguna secuencia válida. "
                "Puede que los audios sean demasiado cortos para "
                "grain_size, hop_size y g."
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]

    def _extract_all_sequences(self, signal: np.ndarray):
        """
        Extrae varias secuencias de g granos desde una señal larga.

        Devuelve:
            lista de tuplas:
                (grains, start)

        Donde:
            grains: (g, grain_size)
            start : índice de inicio de la secuencia en la señal original
        """
        if self.stride_seqs is None:
            stride_seqs = max(1, self.g // 2)
        else:
            stride_seqs = self.stride_seqs

        seq_len = self.hop_size * (self.g - 1) + self.grain_size
        step = self.hop_size * stride_seqs

        seqs = []
        start = 0

        while start + seq_len <= len(signal):
            grains = []

            for i in range(self.g):
                grain_start = start + i * self.hop_size
                grain_end = grain_start + self.grain_size
                grains.append(signal[grain_start:grain_end])

            grains = np.stack(grains).astype(np.float32)
            seqs.append((grains, start))

            start += step

        return seqs