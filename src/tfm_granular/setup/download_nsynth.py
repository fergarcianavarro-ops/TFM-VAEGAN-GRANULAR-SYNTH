"""
Descarga opcional de NSynth test.

Separado del notebook para que las descargas no ensucien el flujo principal.
"""
from __future__ import annotations

import os
import zipfile
import urllib.request
from pathlib import Path

NSYNTH_TEST_URL = "http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz"

def download_file(url: str, output_path: str | Path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, output_path)
    return output_path

def download_nsynth_test(target_dir: str | Path = "data/raw/nsynth"):
    """
    Descarga el paquete de NSynth test en target_dir.
    Nota: el archivo oficial es .tar.gz; para extracción robusta se recomienda
    hacerlo desde terminal con tar si el entorno lo permite.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    archive_path = target_dir / "nsynth-test.jsonwav.tar.gz"
    if archive_path.exists():
        print("Archivo ya descargado:", archive_path)
        return archive_path
    print("Descargando NSynth test...")
    return download_file(NSYNTH_TEST_URL, archive_path)

if __name__ == "__main__":
    download_nsynth_test()
