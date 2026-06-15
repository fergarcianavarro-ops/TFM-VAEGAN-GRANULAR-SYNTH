"""Descarga y extracción opcional del subconjunto NSynth test."""
from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

from ..config import DATA_DIR

NSYNTH_TEST_URL = "https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz"


def download_nsynth_test(
    target_dir: str | Path = DATA_DIR / "nsynth",
    extract: bool = True,
    force: bool = False,
) -> Path:
    target = Path(target_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "nsynth-test.jsonwav.tar.gz"
    extracted_audio = target / "nsynth-test" / "audio"

    if extracted_audio.exists() and not force:
        print(f"NSynth ya está disponible en: {extracted_audio}")
        return extracted_audio

    if force or not archive.exists():
        print(f"Descargando NSynth test en: {archive}")
        urllib.request.urlretrieve(NSYNTH_TEST_URL, archive)
    else:
        print(f"Archivo ya descargado: {archive}")

    if extract:
        print("Extrayendo NSynth...")
        with tarfile.open(archive, "r:gz") as tar:
            try:
                tar.extractall(target, filter="data")
            except TypeError:  # Python 3.10/3.11
                tar.extractall(target)
        if not extracted_audio.exists():
            raise RuntimeError(f"La extracción terminó, pero no se encontró: {extracted_audio}")
        print(f"NSynth listo en: {extracted_audio}")
        return extracted_audio

    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga el subconjunto NSynth test.")
    parser.add_argument("--target-dir", default=str(DATA_DIR / "nsynth"))
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_nsynth_test(args.target_dir, extract=not args.no_extract, force=args.force)


if __name__ == "__main__":
    main()
