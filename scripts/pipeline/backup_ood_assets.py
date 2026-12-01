"""Empaqueta y restaura lo que el detector necesita y no esta en git.

Cubre las imagenes ajenas al maiz, el maiz de otro origen y los modelos del detector.
`config/ood_assets_manifest.csv` fija el SHA-256 de cada archivo.

Uso:
    python scripts/pipeline/backup_ood_assets.py manifest
    python scripts/pipeline/backup_ood_assets.py pack --dir <carpeta del respaldo>
    python scripts/pipeline/backup_ood_assets.py restore --dir <carpeta del respaldo>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT_ROOT / "config" / "ood_assets_manifest.csv"
RUN = "outputs/gate/20260921_204608"
SEEDS = "entrega-final/04_modelos_entrenados/baseline_lite0"
GROUPS = {
    "negativos": ["data/gate_negatives"],
    "maiz_externo": ["data/ood_external", "Imagenes"],
    "modelos": [
        f"{RUN}/best.pth",
        f"{RUN}/summary.json",
        f"{RUN}/export/model_int8.tflite",
        f"{RUN}/export/labels.json",
        f"{RUN}/export/ood_stats.json",
        f"{RUN}/export/leaf_gate.json",
        f"{RUN}/export/export_summary_int8.json",
        f"{SEEDS}/seed_123/best.pth",
        f"{SEEDS}/seed_2026/best.pth",
    ],
}


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _files(root: Path, entries: list[str]) -> list[Path]:
    found = []
    for entry in entries:
        path = root / entry
        if path.is_dir():
            found += sorted(p for p in path.rglob("*") if p.is_file())
        elif path.is_file():
            found.append(path)
        else:
            raise FileNotFoundError(path)
    return found


def write_manifest(root: Path, groups: dict[str, list[str]], manifest: Path) -> Path:
    """
    Registra el SHA-256 de cada archivo del respaldo.

    @param {Path} root Raiz del proyecto.
    @param {dict[str, list[str]]} groups Rutas relativas por archivo comprimido.
    @param {Path} manifest CSV de salida.
    @returns {Path} `manifest`.
    """
    with open(manifest, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["path", "sha256"])
        for entries in groups.values():
            for path in _files(root, entries):
                writer.writerow([path.relative_to(root).as_posix(), _digest(path)])
    return manifest


def pack(root: Path, groups: dict[str, list[str]], destination: Path) -> list[Path]:
    """
    Crea un zip por grupo.

    @param {Path} root Raiz del proyecto.
    @param {dict[str, list[str]]} groups Rutas relativas por archivo comprimido.
    @param {Path} destination Carpeta de salida.
    @returns {list[Path]} Archivos creados.
    @throws {FileNotFoundError} Si falta alguna ruta listada.
    """
    selected = {name: _files(root, entries) for name, entries in groups.items()}
    destination.mkdir(parents=True, exist_ok=True)
    created = []
    for name, files in selected.items():
        target = destination / f"{name}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
            for path in files:
                archive.write(path, path.relative_to(root).as_posix())
        created.append(target)
    return created


def restore(source: Path, root: Path, manifest: Path) -> list[str]:
    """
    Extrae los zip y compara el resultado con el manifiesto.

    @param {Path} source Carpeta con los zip.
    @param {Path} root Raiz donde se restauran los archivos.
    @param {Path} manifest CSV escrito por `write_manifest`.
    @returns {list[str]} Rutas ausentes o con contenido distinto.
    @throws {ValueError} Si un zip intenta escribir fuera de `root`.
    """
    root.mkdir(parents=True, exist_ok=True)
    base = root.resolve()
    for archive_path in sorted(source.glob("*.zip")):
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                target = (base / info.filename).resolve()
                if not target.is_relative_to(base):
                    raise ValueError(f"{info.filename} queda fuera del destino")
                if info.is_dir():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as incoming, open(target, "wb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
    problems = []
    with open(manifest, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = root / row["path"]
            if not path.is_file() or _digest(path) != row["sha256"]:
                problems.append(row["path"])
    return sorted(problems)


def main() -> None:
    """Genera el manifiesto, empaqueta o restaura."""
    parser = argparse.ArgumentParser(description="Respaldo de los activos del detector OOD.")
    parser.add_argument("action", choices=["manifest", "pack", "restore"])
    parser.add_argument("--dir", type=Path, help="Carpeta de los archivos comprimidos.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    if args.action == "manifest":
        print(write_manifest(args.root, GROUPS, MANIFEST))
        return
    if args.dir is None:
        parser.error("--dir es obligatorio")
    if args.action == "pack":
        for path in pack(args.root, GROUPS, args.dir):
            print(f"{_digest(path)}  {path.name}  {path.stat().st_size}")
        return
    problems = restore(args.dir, args.root, MANIFEST)
    if problems:
        raise SystemExit("No coinciden:\n" + "\n".join(problems[:20]))
    print("restaurado y verificado")


if __name__ == "__main__":
    main()
