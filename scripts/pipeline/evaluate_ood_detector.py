"""Evalua el detector completo de la app: confianza, distancia y filtro de hoja.

Regenera las cifras de `docs/es/experimentos/ood-evaluacion.md`: rechazo por categoria
ajena al maiz (reservada y no vista), por clase en la prueba del corpus y sobre fotos de
campo externas.

Uso:
    python scripts/pipeline/evaluate_ood_detector.py \
        --run-dir outputs/gate/20260921_204608 \
        --splits-dir outputs/gate/splits/seed_42 \
        --field-dir Imagenes
"""

from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from scripts.pipeline.train_leaf_gate import (
    IMAGE_SUFFIXES,
    extract_outputs,
    init_worker,
    list_negative_categories,
    split_paths,
    split_reserved,
)
from src.config import PROJECT_ROOT, get_dataset_root
from src.export.leaf_gate import LeafGate, fit_leaf_gate, leaf_gate_scores, read_leaf_gate
from src.export.ood_rules import confidence_rejects, distance_scores, load_ood_stats

FIELD_LABELS = {
    "Common rust": "common_rust",
    "Fosforo": "phosphorus_deficiency",
    "Mancha gris": "gray_leaf_spot",
    "Nitrogeno": "nitrogen_deficiency",
    "Potacio": "potassium_deficiency",
    "Tison foliar": "northern_corn_leaf_blight",
    "gusano cogoyero": "fall_armyworm",
    "letal necrosis": "lethal_necrosis",
    "sana": "healthy",
}


def summarize_field(predicted: np.ndarray, truth: np.ndarray, rejected: np.ndarray) -> dict:
    """
    Resume aciertos y abstenciones sobre fotos etiquetadas.

    @param {np.ndarray} predicted Clase predicha (N,).
    @param {np.ndarray} truth Clase real (N,).
    @param {np.ndarray} rejected Imagenes no reconocidas (N,).
    @returns {dict} Conteos.
    """
    correct = predicted == truth
    return {
        "photos": int(len(truth)),
        "correct": int(correct.sum()),
        "rejected": int(rejected.sum()),
        "errors": int((~correct).sum()),
        "errors_rejected": int((~correct & rejected).sum()),
        "correct_rejected": int((correct & rejected).sum()),
        "accepted": int((~rejected).sum()),
        "accepted_correct": int((correct & ~rejected).sum()),
        "accepted_errors": int((~correct & ~rejected).sum()),
    }


class Detector:
    """
    Reglas de rechazo de la app sobre las tres salidas del modelo.

    @param {dict} stats Resultado de `load_ood_stats`.
    @param {LeafGate} gate Filtro de hoja.
    """

    def __init__(self, stats: dict, gate: LeafGate) -> None:
        self.stats = stats
        self.gate = gate

    def without_filter(self, outputs: list[np.ndarray]) -> np.ndarray:
        """
        Aplica las reglas de confianza y distancia.

        @param {list[np.ndarray]} outputs Logits, features y bloque.
        @returns {np.ndarray} Imagenes rechazadas (N,).
        """
        logits, features, _ = outputs
        return confidence_rejects(logits) | (
            distance_scores(features, self.stats) > self.stats["threshold"]
        )

    def with_filter(self, outputs: list[np.ndarray], gate: LeafGate | None = None) -> np.ndarray:
        """
        Aplica las tres reglas.

        @param {list[np.ndarray]} outputs Logits, features y bloque.
        @param {LeafGate|None} gate Filtro alternativo; por defecto, el publicado.
        @returns {np.ndarray} Imagenes rechazadas (N,).
        """
        gate = gate or self.gate
        return self.without_filter(outputs) | (leaf_gate_scores(outputs[2], gate) > gate.threshold)


def _percent(rejected: np.ndarray) -> float:
    return round(100 * float(rejected.mean()), 4)


def _field_images(field_dir: Path) -> list[Path]:
    return sorted(
        p for p in field_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def _fp32_outputs(run_dir: Path, paths: list[Path], config_path: str) -> list[np.ndarray]:
    import torch

    from src.data.loader import load_and_normalize_image
    from src.data.transforms import CornTransformFactory
    from src.export.common import load_checkpoint_for_export, resolve_export_inputs
    from src.models.feature_exposed import GateFeatureModel
    from src.training.runs import read_run_contract

    class_to_idx, _, size = resolve_export_inputs(run_dir, "efficientnet_lite0", Path(config_path))
    transform = CornTransformFactory.from_contract(
        read_run_contract(run_dir)["preprocessing"], config_path=config_path
    ).get_pipeline("test")
    base = load_checkpoint_for_export(
        run_dir / "best.pth",
        "efficientnet_lite0",
        class_to_idx,
        torch.device("cpu"),
        image_size=size,
        splits_dir=None,
    )
    model = GateFeatureModel(base, "efficientnet_lite0").eval()
    collected: list[list[np.ndarray]] = [[], [], []]
    with torch.no_grad():
        for path in paths:
            outputs = model(transform(load_and_normalize_image(str(path))).unsqueeze(0))
            for bucket, value in zip(collected, outputs):
                bucket.append(value.numpy()[0])
    return [np.stack(bucket) for bucket in collected]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evalua el detector OOD completo.")
    parser.add_argument("--run-dir", required=True, type=Path, dest="run_dir")
    parser.add_argument("--splits-dir", required=True, type=Path, dest="splits_dir")
    parser.add_argument(
        "--negatives-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "gate_negatives",
        dest="negatives_dir",
    )
    parser.add_argument("--field-dir", type=Path, default=None, dest="field_dir")
    parser.add_argument("--data-root", type=Path, default=get_dataset_root(), dest="data_root")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "dataset.yaml"))
    return parser.parse_args()


def main() -> None:
    """Extrae las salidas, aplica las reglas y escribe el JSON de resultados."""
    args = _parse_args()
    export = args.run_dir / "export"
    cache = args.run_dir / "gate_cache"
    cache.mkdir(parents=True, exist_ok=True)
    stats = load_ood_stats(export / "ood_stats.json")
    gate, metadata = read_leaf_gate(export / "leaf_gate.json")
    detector = Detector(stats, gate)
    labels = stats["labels"]
    percentile = metadata["percentile"]
    categories = list_negative_categories(args.negatives_dir)
    test_paths = split_paths(args.splits_dir, "test", args.data_root)
    maize = {n: split_paths(args.splits_dir, n, args.data_root) for n in ("train", "val")}
    chosen = np.random.default_rng(args.seed).choice(
        len(maize["train"]), metadata["maize_train_samples"], False
    )
    maize["train"] = [maize["train"][i] for i in sorted(chosen)]
    fraction = round(
        sum(c["reserved"] for c in metadata["negative_samples"].values())
        / sum(c["reserved"] + c["fit"] for c in metadata["negative_samples"].values()),
        1,
    )

    field = _field_images(args.field_dir) if args.field_dir else []
    init = (str(export / "model_int8.tflite"), str(args.run_dir), args.config)
    with Pool(args.workers, init_worker, init) as pool:
        train = extract_outputs(pool, maize["train"], cache / "maize_train.npz")
        val = extract_outputs(pool, maize["val"], cache / "maize_val.npz")
        test = extract_outputs(pool, test_paths, cache / "maize_test.npz")
        fit, reserved = {}, {}
        for name, paths in categories.items():
            fit_paths, reserved_paths = split_reserved(paths, fraction, args.seed)
            fit[name] = extract_outputs(pool, fit_paths, cache / f"{name}_fit.npz")
            reserved[name] = extract_outputs(pool, reserved_paths, cache / f"{name}_reserved.npz")
        field_int8 = extract_outputs(pool, field, cache / "field.npz") if field else None

    report: dict = {"model_sha256": metadata["model_sha256"], "categories": {}}
    for name in categories:
        others = np.concatenate([v[2] for k, v in fit.items() if k != name])
        blind = fit_leaf_gate(train[2], others, val[2], percentile)
        report["categories"][name] = {
            "reserved_images": int(len(reserved[name][0])),
            "reserved_without_filter": _percent(detector.without_filter(reserved[name])),
            "reserved_with_filter": _percent(detector.with_filter(reserved[name])),
            "unseen_without_filter": _percent(detector.without_filter(fit[name])),
            "unseen_with_filter": _percent(detector.with_filter(fit[name], blind)),
        }
    report["average"] = {
        key: round(float(np.mean([c[key] for c in report["categories"].values()])), 4)
        for key in next(iter(report["categories"].values()))
        if key != "reserved_images"
    }

    with open(args.splits_dir / "test.csv", encoding="utf-8") as handle:
        truth = np.array([labels.index(row["label"]) for row in csv.DictReader(handle)])
    before, after = detector.without_filter(test), detector.with_filter(test)
    report["corpus_test"] = {
        "images": int(len(truth)),
        "without_filter": _percent(before),
        "with_filter": _percent(after),
        "per_class": {
            label: {
                "without_filter": _percent(before[truth == i]),
                "with_filter": _percent(after[truth == i]),
            }
            for i, label in enumerate(labels)
        },
    }

    if field:
        truth = np.array([labels.index(FIELD_LABELS[p.parent.name]) for p in field])
        precisions = {
            "int8": field_int8,
            "fp32": _fp32_outputs(args.run_dir, field, args.config),
        }
        report["field"] = {
            precision: {
                "without_filter": summarize_field(
                    outputs[0].argmax(1), truth, detector.without_filter(outputs)
                ),
                "with_filter": summarize_field(
                    outputs[0].argmax(1), truth, detector.with_filter(outputs)
                ),
            }
            for precision, outputs in precisions.items()
        }

    output = args.output or export / "ood_evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("average",)}, indent=2))
    print(f"Resultados guardados en {output}")


if __name__ == "__main__":
    main()
