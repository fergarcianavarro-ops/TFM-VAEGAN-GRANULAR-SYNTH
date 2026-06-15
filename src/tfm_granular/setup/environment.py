"""Instala dependencias mínimas en entornos interactivos como Colab."""
from __future__ import annotations

import importlib.util
import subprocess
import sys

PACKAGES = {
    "torch": "torch",
    "pytorch-lightning": "pytorch_lightning",
    "librosa": "librosa",
    "soundfile": "soundfile",
    "scikit-learn": "sklearn",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "pyyaml": "yaml",
}


def install_if_missing(package_name: str, import_name: str) -> None:
    if importlib.util.find_spec(import_name) is None:
        print(f"Instalando {package_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
    else:
        print(f"{package_name}: disponible")


def main() -> None:
    for package, import_name in PACKAGES.items():
        install_if_missing(package, import_name)


if __name__ == "__main__":
    main()
