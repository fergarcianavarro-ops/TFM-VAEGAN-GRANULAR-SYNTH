"""Copia pares original/reconstrucción a una carpeta de entrega clara."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def copy_pairs(source_dir: Path, target_dir: Path, limit: int = 2) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    originals = sorted(source_dir.glob("sample_*_original.wav"))[:limit]
    if not originals:
        raise FileNotFoundError(f"No hay audios originales en: {source_dir}")
    for original in originals:
        reconstruction = original.with_name(original.name.replace("_original.wav", "_reconstruction.wav"))
        if not reconstruction.exists():
            raise FileNotFoundError(f"Falta la reconstrucción asociada: {reconstruction}")
        shutil.copy2(original, target_dir / original.name)
        shutil.copy2(reconstruction, target_dir / reconstruction.name)
        print(f"Copiados: {original.name} y {reconstruction.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara audios de demo para GitHub/defensa.")
    parser.add_argument("--source", required=True, help="Carpeta reconstruction generada por el pipeline.")
    parser.add_argument("--target", required=True, help="Carpeta destino.")
    parser.add_argument("--limit", type=int, default=2)
    args = parser.parse_args()
    copy_pairs(Path(args.source), Path(args.target), args.limit)


if __name__ == "__main__":
    main()
