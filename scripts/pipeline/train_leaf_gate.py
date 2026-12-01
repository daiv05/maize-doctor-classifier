"""Entrena el filtro de hoja de maiz sobre la tercera salida del modelo TFLite exportado.

Las caracteristicas se extraen con el mismo artefacto que ejecuta la app. Cada subcarpeta
de `--negatives-dir` es una categoria ajena al maiz; una fraccion fija de cada una se
reserva y no participa en el ajuste.

Uso:
    python scripts/pipeline/train_leaf_gate.py \
        --run-dir outputs/gate/20260921_204608 \
        --splits-dir outputs/gate/splits/seed_42 \
        --negatives-dir data/gate_negatives
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.export.leaf_gate import LeafGate, fit_leaf_gate, leaf_gate_scores, write_leaf_gate

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

_WORKER: dict = {}


def split_reserved(paths: list[Path], fraction: float, seed: int) -> tuple[list[Path], list[Path]]:
    """
    Separa de forma determinista una fraccion que no participa en el ajuste.

    @param {list[Path]} paths Archivos de una categoria.
    @param {float} fraction Fraccion reservada.
    @param {int} seed Semilla de la particion.
    @returns {tuple[list[Path], list[Path]]} Archivos de ajuste y reservados, ordenados.
    """
    ordered = sorted(paths)
    indices = np.random.default_rng(seed).permutation(len(ordered))
    reserved = set(indices[: int(round(len(ordered) * fraction))].tolist())
    return (
        [p for i, p in enumerate(ordered) if i not in reserved],
        [p for i, p in enumerate(ordered) if i in reserved],
    )


def list_negative_categories(root: Path) -> dict[str, list[Path]]:
    """
    Lee las categorias ajenas al maiz, una por subcarpeta.

    @param {Path} root Directorio con una carpeta por categoria.
    @returns {dict[str, list[Path]]} Imagenes por categoria, en orden alfabetico.
    @throws {ValueError} Si hay menos de dos categorias con imagenes.
    """
    categories = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if images:
            categories[folder.name] = images
    if len(categories) < 2:
        raise ValueError(f"Se requieren al menos dos categorias con imagenes en {root}")
    return categories


def unseen_category_rejection(
    maize_train: np.ndarray,
    categories: dict[str, np.ndarray],
    maize_val: np.ndarray,
    percentile: float,
) -> dict[str, float]:
    """
    Mide el rechazo de cada categoria con un filtro que no la vio al ajustarse.

    @param {np.ndarray} maize_train Vectores de maiz para ajustar.
    @param {dict[str, np.ndarray]} categories Vectores por categoria ajena.
    @param {np.ndarray} maize_val Vectores de maiz que fijan el umbral.
    @param {float} percentile Percentil del umbral.
    @returns {dict[str, float]} Fraccion rechazada por categoria.
    """
    rates = {}
    for held_out, features in categories.items():
        others = np.concatenate([v for k, v in categories.items() if k != held_out])
        gate = fit_leaf_gate(maize_train, others, maize_val, percentile)
        rates[held_out] = float((leaf_gate_scores(features, gate) > gate.threshold).mean())
    return rates


def init_worker(model_path: str, run_dir: str, config_path: str) -> None:
    """
    Prepara el interprete y el preprocesado de un proceso de extraccion.

    @param {str} model_path Modelo TFLite de tres salidas.
    @param {str} run_dir Run cuyo contrato fija el preprocesado.
    @param {str} config_path Ruta de `dataset.yaml`.
    """
    from ai_edge_litert.interpreter import Interpreter

    from src.data.transforms import CornTransformFactory
    from src.training.runs import read_run_contract

    interpreter = Interpreter(model_path=model_path, num_threads=1)
    interpreter.allocate_tensors()
    contract = read_run_contract(Path(run_dir))["preprocessing"]
    _WORKER["interpreter"] = interpreter
    _WORKER["input"] = interpreter.get_input_details()[0]["index"]
    _WORKER["transform"] = CornTransformFactory.from_contract(
        contract, config_path=config_path
    ).get_pipeline("test")


def _extract_one(path: str) -> list[np.ndarray]:
    from src.data.loader import load_and_normalize_image

    interpreter = _WORKER["interpreter"]
    tensor = _WORKER["transform"](load_and_normalize_image(path)).unsqueeze(0).numpy()
    interpreter.set_tensor(_WORKER["input"], tensor.astype(np.float32))
    interpreter.invoke()
    return [interpreter.get_tensor(o["index"])[0].copy() for o in interpreter.get_output_details()]


def extract_outputs(pool: Pool, paths: list[Path], cache: Path) -> list[np.ndarray]:
    """
    Devuelve las tres salidas del modelo para cada imagen y reutiliza la cache si coincide.

    @param {Pool} pool Procesos iniciados con `init_worker`.
    @param {list[Path]} paths Imagenes.
    @param {Path} cache Archivo `.npz` de cache.
    @returns {list[np.ndarray]} Logits, features y bloque, en ese orden.
    """
    listing = hashlib.sha256("\n".join(map(str, paths)).encode()).hexdigest()
    if cache.exists():
        stored = np.load(cache)
        if str(stored["listing"]) == listing:
            return [stored[f"o{i}"] for i in range(3)]
    rows = pool.map(_extract_one, [str(p) for p in paths], chunksize=8)
    outputs = [np.stack([row[i] for row in rows]) for i in range(3)]
    np.savez(cache, listing=listing, **{f"o{i}": v for i, v in enumerate(outputs)})
    return outputs


def split_paths(splits_dir: Path, name: str, data_root: Path) -> list[Path]:
    """
    Rutas de las imagenes de una particion.

    @param {Path} splits_dir Directorio con los CSV.
    @param {str} name `train`, `val` o `test`.
    @param {Path} data_root Raiz del dataset.
    @returns {list[Path]} Rutas en el orden del CSV.
    """
    with open(splits_dir / f"{name}.csv", encoding="utf-8") as handle:
        return [data_root / row["image_path"] for row in csv.DictReader(handle)]


def _rejection(features: np.ndarray, gate: LeafGate) -> float:
    return float((leaf_gate_scores(features, gate) > gate.threshold).mean())


def _parse_args() -> argparse.Namespace:
    from src.config import PROJECT_ROOT, get_dataset_root

    parser = argparse.ArgumentParser(description="Entrena el filtro de hoja de maiz.")
    parser.add_argument("--run-dir", required=True, type=Path, dest="run_dir")
    parser.add_argument("--splits-dir", required=True, type=Path, dest="splits_dir")
    parser.add_argument("--negatives-dir", required=True, type=Path, dest="negatives_dir")
    parser.add_argument("--data-root", type=Path, default=get_dataset_root(), dest="data_root")
    parser.add_argument("--maize-train", type=int, default=6000, dest="maize_train")
    parser.add_argument("--reserved-fraction", type=float, default=0.2, dest="reserved")
    parser.add_argument("--percentile", type=float, default=99.0)
    parser.add_argument("--block", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "dataset.yaml"))
    return parser.parse_args()


def main() -> None:
    """Extrae caracteristicas, ajusta el filtro y escribe `leaf_gate.json` con sus metricas."""
    args = _parse_args()
    model_path = args.run_dir / "export" / "model_int8.tflite"
    cache_dir = args.run_dir / "gate_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    categories = list_negative_categories(args.negatives_dir)
    maize = {
        name: split_paths(args.splits_dir, name, args.data_root)
        for name in ("train", "val", "test")
    }
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(maize["train"]), min(args.maize_train, len(maize["train"])), False)
    maize["train"] = [maize["train"][i] for i in sorted(chosen)]

    with Pool(args.workers, init_worker, (str(model_path), str(args.run_dir), args.config)) as pool:
        outputs = {
            n: extract_outputs(pool, p, cache_dir / f"maize_{n}.npz") for n, p in maize.items()
        }
        splits = {n: split_reserved(p, args.reserved, args.seed) for n, p in categories.items()}
        fit_outputs, reserved_outputs = {}, {}
        for name, (fit, reserved) in splits.items():
            fit_outputs[name] = extract_outputs(pool, fit, cache_dir / f"{name}_fit.npz")
            reserved_outputs[name] = extract_outputs(
                pool, reserved, cache_dir / f"{name}_reserved.npz"
            )
            print(f"extraido {name}", flush=True)

    block = {n: v[2] for n, v in outputs.items()}
    negative_fit = {n: v[2] for n, v in fit_outputs.items()}
    gate = fit_leaf_gate(
        block["train"], np.concatenate(list(negative_fit.values())), block["val"], args.percentile
    )
    unseen = unseen_category_rejection(block["train"], negative_fit, block["val"], args.percentile)
    metrics = {
        "maize_test_rejected": _rejection(block["test"], gate),
        "reserved_rejected": {n: _rejection(v[2], gate) for n, v in reserved_outputs.items()},
        "unseen_category_rejected": unseen,
    }
    metadata = {
        "block": args.block,
        "percentile": args.percentile,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "split_manifest_sha256": hashlib.sha256(
            (args.splits_dir / "manifest.lock.json").read_bytes()
        ).hexdigest(),
        "maize_train_samples": len(maize["train"]),
        "negative_samples": {
            n: {"fit": len(f), "reserved": len(r)} for n, (f, r) in splits.items()
        },
        "metrics": metrics,
    }
    path = write_leaf_gate(args.run_dir / "export" / "leaf_gate.json", gate, metadata)
    print(json.dumps(metrics, indent=2))
    print(f"Filtro guardado en {path}")


if __name__ == "__main__":
    main()
