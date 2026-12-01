"""Descarga las imagenes ajenas al maiz con las que se entrena el filtro de hoja.

`config/gate_negatives_manifest.csv` fija que archivos componen cada categoria y su
SHA-256. Los archivos descargados se guardan en `--cache-dir` y las imagenes en
`--output-dir`, una carpeta por categoria. Las hojas de maiz de PlantDoc listadas en
`config/ood_assets_manifest.csv` se guardan en `--external-dir` y no entran al ajuste.

Uso:
    pip install -e ".[gate]"
    python scripts/pipeline/download_gate_negatives.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import subprocess
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT_ROOT / "config" / "gate_negatives_manifest.csv"
ASSETS_MANIFEST = PROJECT_ROOT / "config" / "ood_assets_manifest.csv"
EXTERNAL_PREFIX = "data/ood_external/"
HEADERS = {"User-Agent": "dataset-fetch/1.0"}
HF = "https://huggingface.co"
ARCHIVES = {
    "imagenette2-320.tgz": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
    "oxford-102-flowers.tgz": "https://s3.amazonaws.com/fast-ai-imageclas/oxford-102-flowers.tgz",
    "test.zip": f"{HF}/datasets/AI-Lab-Makerere/beans/resolve/main/data/test.zip",
    "validation.zip": f"{HF}/datasets/AI-Lab-Makerere/beans/resolve/main/data/validation.zip",
    "annotations_trainval2017.zip": (
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    ),
    "soil.zip": "https://data.mendeley.com/public-api/zip/6mx34nshm4/download/1",
    "sorghum.parquet": (
        f"{HF}/datasets/Project-AgML/sorghum_weed_classification/resolve/539677cb6a/"
        "data/train-00000-of-00001.parquet"
    ),
}
PLANTDOC_REPO = "https://github.com/pratikkayal/PlantDoc-Dataset.git"
PLANTDOC_COMMIT = "5467f6012d78d1c446145d5f582da6096f852ae8"
HANDS_REPO = "s17660101713/hagrid-subset"
HANDS_REVISION = "87f6d981c1701bcbfb5c7d4963677009fb560ec3"
GRASS_ROWS = {
    "cana": "Project-AgML/sugarcane_leaf_disease_classification",
    "arroz": "Project-AgML/rice_leaf_disease_classification",
}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def _get(url: str, attempts: int = 5) -> bytes:
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=900) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError):
            if attempt == attempts - 1:
                raise
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("sin intentos")


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    """
    Lee el manifiesto de imagenes.

    @param {Path} path CSV con columnas `category`, `file` y `sha256`.
    @returns {dict[str, dict[str, str]]} Por categoria, SHA-256 de cada archivo.
    """
    manifest: dict[str, dict[str, str]] = defaultdict(dict)
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            manifest[row["category"]][row["file"]] = row["sha256"]
    return dict(manifest)


class _Writer:
    def __init__(self, output: Path, manifest: dict[str, dict[str, str]]) -> None:
        self.output = output
        self.manifest = manifest

    def wants(self, category: str, name: str) -> bool:
        return (
            name in self.manifest.get(category, {})
            and not (self.output / category / name).is_file()
        )

    def save(self, category: str, name: str, content: bytes) -> None:
        if self.wants(category, name):
            (self.output / category).mkdir(parents=True, exist_ok=True)
            (self.output / category / name).write_bytes(content)


def _archive(cache: Path, name: str) -> Path:
    path = cache / name
    if not path.is_file():
        print(f"descargando {name}", flush=True)
        path.write_bytes(_get(ARCHIVES[name]))
    return path


def _from_tar(path: Path, keep, category: str, count: int, rng: random.Random, writer) -> None:
    with tarfile.open(path) as archive:
        members = sorted(
            (
                m
                for m in archive.getmembers()
                if m.isfile() and keep(m.name) and m.name.lower().endswith(IMAGE_SUFFIXES)
            ),
            key=lambda m: m.name,
        )
        for i, member in enumerate(rng.sample(members, min(count, len(members)))):
            name = f"{i:04d}{Path(member.name).suffix.lower()}"
            if writer.wants(category, name):
                writer.save(category, name, archive.extractfile(member).read())


def _coco_annotations(cache: Path, split: str) -> dict:
    with zipfile.ZipFile(_archive(cache, "annotations_trainval2017.zip")) as archive:
        return json.loads(archive.read(f"annotations/instances_{split}.json"))


def _coco_download(jobs: list[tuple[str, str, str]], writer: _Writer) -> None:
    def fetch(job: tuple[str, str, str]) -> None:
        category, name, split = job
        writer.save(category, name, _get(f"http://images.cocodataset.org/{split}/{name}"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, [j for j in jobs if writer.wants(j[0], j[1])]))


def objects_flowers_pots(cache: Path, writer: _Writer) -> None:
    """
    Genera `objetos` (Imagenette), `flores` (Oxford 102) y `macetas` (COCO).

    @param {Path} cache Carpeta de archivos descargados.
    @param {_Writer} writer Destino de las imagenes.
    """
    rng = random.Random(0)
    _from_tar(
        _archive(cache, "imagenette2-320.tgz"), lambda p: "/val/" in p, "objetos", 500, rng, writer
    )
    _from_tar(_archive(cache, "oxford-102-flowers.tgz"), lambda p: True, "flores", 500, rng, writer)
    candidates = []
    for split in ("val", "train"):
        data = _coco_annotations(cache, f"{split}2017")
        area = {im["id"]: im["width"] * im["height"] for im in data["images"]}
        largest: dict[int, float] = {}
        for annotation in data["annotations"]:
            if annotation["category_id"] in (64, 86) and not annotation["iscrowd"]:
                image = annotation["image_id"]
                fraction = annotation["area"] / area[image]
                largest[image] = max(largest.get(image, 0), fraction)
        candidates += [(f, f"{split}2017", i) for i, f in largest.items() if f >= 0.25]
    chosen = rng.sample(sorted(candidates), min(500, len(candidates)))
    _coco_download([("macetas", f"{i:012d}.jpg", split) for _, split, i in chosen], writer)


def beans(cache: Path, writer: _Writer) -> None:
    """
    Genera `frijol` (iBeans).

    @param {Path} cache Carpeta de archivos descargados.
    @param {_Writer} writer Destino de las imagenes.
    """
    index = 0
    for name in ("test.zip", "validation.zip"):
        with zipfile.ZipFile(_archive(cache, name)) as archive:
            for member in archive.namelist():
                if member.lower().endswith(".jpg") and "__MACOSX" not in member:
                    writer.save("frijol", f"{index:04d}.jpg", archive.read(member))
                    index += 1


def _plantdoc_groups(cache: Path) -> tuple[dict[str, list[str]], list[str]]:
    repo = cache / "plantdoc.git"
    if not repo.is_dir():
        subprocess.run(["git", "clone", "--bare", "-q", PLANTDOC_REPO, str(repo)], check=True)
    git = ["git", "--git-dir", str(repo)]
    tree = subprocess.run(
        [*git, "ls-tree", "-r", "-z", PLANTDOC_COMMIT], capture_output=True, check=True
    ).stdout
    groups: dict[str, list[str]] = defaultdict(list)
    for entry in filter(None, tree.split(b"\0")):
        meta, path = entry.split(b"\t", 1)
        parts = path.decode("utf-8", "replace").split("/")
        if len(parts) == 3 and parts[0] in ("train", "test"):
            groups[parts[1]].append(meta.split()[2].decode())
    return groups, git


def leaves_people_animals_rooms(cache: Path, writer: _Writer) -> None:
    """
    Genera `otras_hojas` (PlantDoc sin maiz), `personas`, `animales` e `interiores` (COCO).

    @param {Path} cache Carpeta de archivos descargados.
    @param {_Writer} writer Destino de las imagenes.
    """
    groups, git = _plantdoc_groups(cache)
    rng = random.Random(0)
    index = 0
    for group, blobs in sorted(groups.items()):
        if group.lower().startswith("corn"):
            continue
        for blob in rng.sample(blobs, min(30, len(blobs))):
            name = f"{index:04d}.jpg"
            if writer.wants("otras_hojas", name):
                content = subprocess.run(
                    [*git, "cat-file", "blob", blob], capture_output=True, check=True
                ).stdout
                writer.save("otras_hojas", name, content)
            index += 1

    data = _coco_annotations(cache, "val2017")
    names = {c["id"]: c["name"] for c in data["categories"]}
    area = {im["id"]: im["width"] * im["height"] for im in data["images"]}
    large: dict[str, set[int]] = defaultdict(set)
    for annotation in data["annotations"]:
        if annotation["area"] >= 0.25 * area[annotation["image_id"]]:
            large[names[annotation["category_id"]]].add(annotation["image_id"])
    wanted = {
        "personas": ["person"],
        "animales": ["dog", "cat", "cow", "horse", "sheep", "bird"],
        "interiores": [
            "chair",
            "couch",
            "bed",
            "dining table",
            "tv",
            "laptop",
            "bottle",
            "cup",
            "keyboard",
            "book",
            "toilet",
            "sink",
        ],
    }
    used: set[int] = set()
    jobs = []
    for category, classes in wanted.items():
        ids = sorted(set().union(*(large[c] for c in classes)) - used)
        picked = rng.sample(ids, min(300, len(ids)))
        used.update(picked)
        jobs += [(category, f"{int(i):012d}.jpg", "val2017") for i in picked]
    _coco_download(jobs, writer)


def read_external_manifest(path: Path) -> dict[str, dict[str, str]]:
    """
    Extrae del manifiesto de activos las imagenes de maiz de otro origen.

    @param {Path} path CSV con columnas `path` y `sha256`.
    @returns {dict[str, dict[str, str]]} Por categoria, SHA-256 de cada archivo.
    """
    manifest: dict[str, dict[str, str]] = defaultdict(dict)
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["path"].startswith(EXTERNAL_PREFIX):
                category, name = row["path"][len(EXTERNAL_PREFIX) :].split("/", 1)
                manifest[category][name] = row["sha256"]
    return dict(manifest)


def plantdoc_maize(cache: Path, writer: _Writer) -> None:
    """
    Genera `maiz_plantdoc` desde el mismo repositorio de PlantDoc.

    @param {Path} cache Carpeta de archivos descargados.
    @param {_Writer} writer Destino de las imagenes.
    """
    groups, git = _plantdoc_groups(cache)
    for group, blobs in sorted(groups.items()):
        if not group.lower().startswith("corn"):
            continue
        tag = "".join(c if c.isalnum() else "_" for c in group)
        for index, blob in enumerate(blobs):
            name = f"{tag}__{index}.jpg"
            if writer.wants("maiz_plantdoc", name):
                content = subprocess.run(
                    [*git, "cat-file", "blob", blob], capture_output=True, check=True
                ).stdout
                writer.save("maiz_plantdoc", name, content)


def sugarcane_and_rice(cache: Path, writer: _Writer) -> None:
    """
    Genera `cana` y `arroz` desde la API de filas de Hugging Face.

    @param {Path} cache Carpeta de archivos descargados.
    @param {_Writer} writer Destino de las imagenes.
    """
    api = "https://datasets-server.huggingface.co/"
    for category, dataset in GRASS_ROWS.items():
        if all((writer.output / category / n).is_file() for n in writer.manifest.get(category, {})):
            continue
        quoted = urllib.parse.quote(dataset, safe="")
        split = json.loads(_get(f"{api}splits?dataset={quoted}"))["splits"][0]
        base = f"{api}rows?dataset={quoted}&config={split['config']}&split={split['split']}"
        total = json.loads(_get(f"{base}&offset=0&length=1"))["num_rows_total"]
        offsets = random.Random(0).sample(
            range(0, max(total - 25, 1), 25), min(12, max((total - 25) // 25, 1))
        )
        urls = []
        for offset in offsets:
            for row in json.loads(_get(f"{base}&offset={offset}&length=25"))["rows"]:
                image = next(v for v in row["row"].values() if isinstance(v, dict) and "src" in v)
                urls.append(image["src"])
        for index, url in enumerate(urls):
            name = f"{index:04d}.jpg"
            if writer.wants(category, name):
                writer.save(category, name, _get(url))


def hands(cache: Path, writer: _Writer) -> None:
    """
    Genera `manos` (HaGRID).

    @param {Path} cache Carpeta de archivos descargados.
    @param {_Writer} writer Destino de las imagenes.
    """
    info = json.loads(_get(f"{HF}/api/datasets/{HANDS_REPO}/revision/{HANDS_REVISION}"))
    files = sorted(f["rfilename"] for f in info["siblings"] if f["rfilename"].endswith(".jpg"))
    for index, file in enumerate(random.Random(0).sample(files, 300)):
        name = f"{index:04d}.jpg"
        if writer.wants("manos", name):
            quoted = urllib.parse.quote(file)
            writer.save(
                "manos", name, _get(f"{HF}/datasets/{HANDS_REPO}/resolve/{HANDS_REVISION}/{quoted}")
            )


def sorghum_and_weeds(cache: Path, writer: _Writer) -> None:
    """
    Genera `sorgo_maleza`. Requiere `pyarrow`.

    @param {Path} cache Carpeta de archivos descargados.
    @param {_Writer} writer Destino de las imagenes.
    """
    import pyarrow.parquet as pq

    table = pq.ParquetFile(_archive(cache, "sorghum.parquet"))
    column = next(n for n in table.schema_arrow.names if n.lower() in ("image", "img"))
    total = table.metadata.num_rows
    wanted = set(random.Random(0).sample(range(total), min(300, total)))
    index = 0
    for batch in table.iter_batches(batch_size=64, columns=[column]):
        for value in batch.column(0).to_pylist():
            if index in wanted:
                writer.save("sorgo_maleza", f"{index:05d}.jpg", value["bytes"])
            index += 1


def soil(cache: Path, writer: _Writer) -> None:
    """
    Genera `suelo` (SoilClass).

    @param {Path} cache Carpeta de archivos descargados.
    @param {_Writer} writer Destino de las imagenes.
    """
    with zipfile.ZipFile(_archive(cache, "soil.zip")) as outer:
        pool = [(outer, n) for n in sorted(outer.namelist()) if n.lower().endswith(IMAGE_SUFFIXES)]
        for nested in outer.namelist():
            if nested.lower().endswith(".zip"):
                inner = zipfile.ZipFile(io.BytesIO(outer.read(nested)))
                pool += [
                    (inner, n)
                    for n in sorted(inner.namelist())
                    if n.lower().endswith(IMAGE_SUFFIXES)
                ]
        for index, (archive, member) in enumerate(
            random.Random(0).sample(pool, min(300, len(pool)))
        ):
            name = f"{index:04d}{Path(member).suffix.lower()}"
            if writer.wants("suelo", name):
                writer.save("suelo", name, archive.read(member))


def verify(output: Path, manifest: dict[str, dict[str, str]]) -> list[str]:
    """
    Compara las imagenes en disco con el manifiesto.

    @param {Path} output Carpeta con una subcarpeta por categoria.
    @param {dict[str, dict[str, str]]} manifest SHA-256 esperado por categoria y archivo.
    @returns {list[str]} Rutas relativas ausentes o con contenido distinto.
    """
    problems = []
    for category, files in manifest.items():
        for name, digest in files.items():
            path = output / category / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                problems.append(f"{category}/{name}")
    return sorted(problems)


def main() -> None:
    """Descarga lo que falte y verifica el resultado contra el manifiesto."""
    parser = argparse.ArgumentParser(description="Descarga las imagenes ajenas al maiz.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "gate_negatives")
    parser.add_argument("--external-dir", type=Path, default=PROJECT_ROOT / "data" / "ood_external")
    parser.add_argument(
        "--cache-dir", type=Path, default=PROJECT_ROOT / "data" / "gate_negatives_cache"
    )
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(MANIFEST)
    writer = _Writer(args.output_dir, manifest)
    steps = (
        objects_flowers_pots,
        beans,
        leaves_people_animals_rooms,
        sugarcane_and_rice,
        hands,
        sorghum_and_weeds,
        soil,
    )
    for step in steps:
        try:
            step(args.cache_dir, writer)
            print(f"listo {step.__name__}", flush=True)
        except Exception as error:
            print(f"fallo {step.__name__}: {type(error).__name__}: {error}", flush=True)
    external = read_external_manifest(ASSETS_MANIFEST)
    try:
        plantdoc_maize(args.cache_dir, _Writer(args.external_dir, external))
        print("listo plantdoc_maize", flush=True)
    except Exception as error:
        print(f"fallo plantdoc_maize: {type(error).__name__}: {error}", flush=True)
    problems = verify(args.output_dir, manifest) + verify(args.external_dir, external)
    total = sum(len(files) for files in [*manifest.values(), *external.values()])
    print(f"{total - len(problems)} de {total} imagenes coinciden con el manifiesto")
    if problems:
        raise SystemExit("\n".join(problems[:20]))


if __name__ == "__main__":
    main()
