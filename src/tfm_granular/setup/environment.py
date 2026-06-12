"""
Instalación de dependencias para Colab.

Uso recomendado en Colab:
    !python -m tfm_granular.setup.environment

En local o VS Code se recomienda usar:
    pip install -r requirements.txt
"""
import importlib.util
import subprocess
import sys

PACKAGES = {
    "torch": "torch",
    "torchaudio": "torchaudio",
    "pytorch-lightning": "pytorch_lightning",
    "librosa": "librosa",
    "soundfile": "soundfile",
    "seaborn": "seaborn",
    "scikit-learn": "sklearn",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
}

def install_if_missing(package_name: str, import_name: str | None = None):
    import_name = import_name or package_name
    if importlib.util.find_spec(import_name) is None:
        print(f"Instalando {package_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package_name])
    else:
        print(f"{package_name} ya instalado.")

def main():
    for package, import_name in PACKAGES.items():
        install_if_missing(package, import_name)

if __name__ == "__main__":
    main()
