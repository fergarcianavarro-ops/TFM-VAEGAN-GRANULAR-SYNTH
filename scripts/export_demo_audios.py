"""
Utilidad para preparar la carpeta audios/ con nombres claros.

Este script presupone que ya has generado reconstrucciones desde el pipeline.
Si los archivos origen están en otras rutas, modifica SOURCES o pásalos a mano.
"""
from __future__ import annotations

from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]

TARGETS = {
    "exp1_artificial": ROOT / "audios" / "exp1_artificial",
    "exp2_nsynth": ROOT / "audios" / "exp2_nsynth",
    "exp3_artificial_pretrain": ROOT / "audios" / "exp3_artificial_pretrain",
    "exp3_nsynth_finetune": ROOT / "audios" / "exp3_nsynth_finetune",
}

def copy_pair(original: str, reconstruction: str, target_dir: Path, sample_id: int = 1):
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(original, target_dir / f"sample_{sample_id:02d}_original.wav")
    shutil.copy(reconstruction, target_dir / f"sample_{sample_id:02d}_reconstruction.wav")

if __name__ == "__main__":
    print("Edita este script con las rutas reales de tus audios generados y ejecútalo.")
    for name, path in TARGETS.items():
        print(name, "->", path)
