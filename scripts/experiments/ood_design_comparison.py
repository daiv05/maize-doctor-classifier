"""Regenera las comparaciones de diseno del detector OOD.

Produce las cifras de las secciones comparativas de
`docs/es/experimentos/ood-evaluacion.md`: causas, puntuaciones, variantes de la distancia,
ubicacion del filtro y deteccion de diagnosticos erroneos. Todo se mide en FP32.

Uso:
    python scripts/experiments/ood_design_comparison.py \
        --run-dir outputs/gate/20260921_204608 \
        --splits-dir outputs/gate/splits/seed_42
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from scripts.pipeline.evaluate_ood_detector import FIELD_LABELS
from src.config import PROJECT_ROOT, get_dataset_root
from src.data.loader import load_and_normalize_image
from src.export.ood_rules import confidence_rejects, load_ood_stats, softmax

CORE = (
    "macetas",
    "flores",
    "frijol",
    "objetos",
    "otras_hojas",
    "personas",
    "animales",
    "interiores",
)
SCORE_NEGATIVES = CORE[:4]
GRASSES = ("cana", "arroz")
BACKBONES = {
    "mobilenet": ("mobilenetv3_small_100.lamb_in1k", {}),
    "lite0": ("efficientnet_lite0.ra_in1k", {}),
    "dinov2": ("vit_small_patch14_dinov2.lvd142m", {"img_size": 224}),
}
FIELD_DUPLICATES = {
    "Common rust": {3, 7, 8, 18},
    "Fosforo": {2, 6, 9},
    "Mancha gris": {6},
    "Nitrogeno": {3, 5, 6},
    "Potacio": {3, 4, 7},
    "gusano cogoyero": {8},
    "letal necrosis": {4, 7},
}
PLANTDOC_LABELS = {
    "Corn_Gray_leaf_spot": "gray_leaf_spot",
    "Corn_leaf_blight": "northern_corn_leaf_blight",
    "Corn_rust_leaf": "common_rust",
}
SEEDS = PROJECT_ROOT / "entrega-final" / "04_modelos_entrenados" / "baseline_lite0"


def unit(features: np.ndarray) -> np.ndarray:
    """
    Normaliza cada fila a norma L2.

    @param {np.ndarray} features Vectores (N, dim).
    @returns {np.ndarray} Vectores normalizados.
    """
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)


def threshold_for_budget(scores: np.ndarray, already: np.ndarray, budget: float) -> float:
    """
    Umbral con el que la regla combinada rechaza como maximo la fraccion pedida.

    @param {np.ndarray} scores Puntuaciones de validacion.
    @param {np.ndarray} already Imagenes de validacion ya rechazadas por otra regla.
    @param {float} budget Fraccion de rechazo permitida.
    @returns {float} Menor puntuacion observada que respeta el presupuesto.
    """
    candidates = np.unique(scores)
    low, high = 0, len(candidates) - 1
    while low < high:
        middle = (low + high) // 2
        if (already | (scores > candidates[middle])).mean() > budget:
            low = middle + 1
        else:
            high = middle
    return float(candidates[low])


def errors_at_coverage(scores: np.ndarray, correct: np.ndarray, coverage: float) -> dict:
    """
    Desempeno de una puntuacion aceptando una fraccion fija de imagenes.

    @param {np.ndarray} scores Mayor significa mas sospechosa.
    @param {np.ndarray} correct Aciertos del diagnostico (N,).
    @param {float} coverage Fraccion aceptada.
    @returns {dict} AUROC de deteccion de errores y errores aceptados.
    """
    accepted = np.argsort(scores, kind="stable")[: int(round(coverage * len(scores)))]
    return {
        "auroc": round(float(roc_auc_score(~correct, scores)), 3),
        "accepted_errors": int((~correct[accepted]).sum()),
    }


class _Images(Dataset):
    def __init__(self, paths: list[Path], transform) -> None:
        self.paths, self.transform = paths, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        return self.transform(load_and_normalize_image(str(self.paths[index])))


def _batches(paths: list[Path], transform, workers: int):
    return DataLoader(_Images(paths, transform), batch_size=64, num_workers=workers)


def _views(batch: torch.Tensor) -> list[torch.Tensor]:
    crop = functional.interpolate(
        batch[:, :, 22:202, 22:202], size=(224, 224), mode="bilinear", align_corners=False
    )
    return [
        batch,
        batch.flip(3),
        batch.flip(2),
        batch.rot90(1, (2, 3)),
        batch.rot90(2, (2, 3)),
        batch.rot90(3, (2, 3)),
        crop,
        crop.flip(3),
    ]


class _Models:
    def __init__(self, run_dir: Path, config_path: str) -> None:
        from src.data.transforms import CornTransformFactory
        from src.export.common import load_checkpoint_for_export, resolve_export_inputs
        from src.models.feature_exposed import FeatureExposedModel
        from src.training.runs import read_run_contract

        classes, _, size = resolve_export_inputs(run_dir, "efficientnet_lite0", Path(config_path))
        self.transform = CornTransformFactory.from_contract(
            read_run_contract(run_dir)["preprocessing"], config_path=config_path
        ).get_pipeline("test")
        self.base = load_checkpoint_for_export(
            run_dir / "best.pth",
            "efficientnet_lite0",
            classes,
            torch.device("cpu"),
            image_size=size,
            splits_dir=None,
        ).eval()
        self.wrapped = FeatureExposedModel(self.base, "efficientnet_lite0").eval()
        self.blocks: dict[int, np.ndarray] = {}
        for index, stage in enumerate(self.base.blocks):
            stage.register_forward_hook(
                lambda module, inputs, output, i=index: self.blocks.__setitem__(
                    i, output.mean((2, 3)).numpy()
                )
            )

    def own(self, paths: list[Path], workers: int) -> dict[str, np.ndarray]:
        collected: dict[str, list] = {}
        with torch.no_grad():
            for batch in _batches(paths, self.transform, workers):
                logits, features = self.wrapped(batch)
                values = {"l": logits.numpy(), "f": features.numpy()}
                values.update({f"b{i}": v for i, v in self.blocks.items()})
                for key, value in values.items():
                    collected.setdefault(key, []).append(value)
        return {k: np.concatenate(v) for k, v in collected.items()}

    def seeds(self) -> list[torch.nn.Module]:
        models = []
        for seed in (123, 2026):
            checkpoint = torch.load(
                SEEDS / f"seed_{seed}" / "best.pth", map_location="cpu", weights_only=False
            )
            state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
            model = copy.deepcopy(self.base)
            model.load_state_dict(state)
            models.append(model.eval())
        return models

    def robustness(self, paths: list[Path], seeds: list, workers: int) -> dict[str, np.ndarray]:
        views, others = [], [[], []]
        with torch.no_grad():
            for batch in _batches(paths, self.transform, workers):
                views.append(
                    np.stack(
                        [self.wrapped(v.contiguous())[0].numpy() for v in _views(batch)], axis=1
                    )
                )
                for bucket, model in zip(others, seeds):
                    bucket.append(model(batch).numpy())
        return {
            "views": np.concatenate(views),
            "seed_a": np.concatenate(others[0]),
            "seed_b": np.concatenate(others[1]),
        }


def _generic(name: str, options: dict, paths: list[Path], workers: int) -> np.ndarray:
    import timm
    from torchvision import transforms

    model = timm.create_model(name, pretrained=True, num_classes=0, **options).eval()
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(model.pretrained_cfg["mean"], model.pretrained_cfg["std"]),
        ]
    )
    with torch.no_grad():
        return np.concatenate([model(b).numpy() for b in _batches(paths, transform, workers)])


def _cached(path: Path, produce) -> dict[str, np.ndarray]:
    if not path.exists():
        np.savez(path, **produce())
        print(f"extraido {path.stem}", flush=True)
    return dict(np.load(path))


def _mahalanobis(reduced: np.ndarray, means: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.einsum("ij,jk,ik->i", reduced - m, inverse, reduced - m) for m in means], axis=1
    ).min(axis=1)


def _fit_gaussian(train, labels, classes, variance=0.99, normalize=True, ridge=1e-3):
    prepare = unit if normalize else (lambda f: f)
    samples = prepare(train).astype(np.float64)
    mean = samples.mean(0)
    _, singular, rows = np.linalg.svd(samples - mean, full_matrices=False)
    energy = np.cumsum(singular**2) / np.sum(singular**2)
    components = rows[: int(np.searchsorted(energy, variance) + 1)]
    reduced = (samples - mean) @ components.T
    means = np.stack([reduced[labels == i].mean(0) for i in range(classes)])
    size = len(components)
    covariance = np.cov((reduced - means[labels]).T, bias=True).reshape(size, size)
    covariance += ridge * np.trace(covariance) / size * np.eye(size)
    inverse = np.linalg.pinv(covariance)
    return lambda f: _mahalanobis((prepare(f) - mean) @ components.T, means, inverse)


def _fit_filter(maize: np.ndarray, negatives: list[np.ndarray], val: np.ndarray):
    samples = np.concatenate([maize, *negatives])
    targets = np.concatenate([np.zeros(len(maize)), np.ones(len(samples) - len(maize))])
    model = LogisticRegression(C=10, max_iter=3000, class_weight="balanced")
    model.fit(samples, targets)
    threshold = np.percentile(model.decision_function(val), 99)
    return lambda f: model.decision_function(f) > threshold


def _percent(values: np.ndarray) -> float:
    return round(100 * float(values.mean()), 1)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comparaciones de diseno del detector OOD.")
    parser.add_argument("--run-dir", required=True, type=Path, dest="run_dir")
    parser.add_argument("--splits-dir", required=True, type=Path, dest="splits_dir")
    parser.add_argument("--data-root", type=Path, default=get_dataset_root(), dest="data_root")
    parser.add_argument(
        "--negatives-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "gate_negatives",
        dest="negatives_dir",
    )
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "ood_external",
        dest="external_dir",
    )
    parser.add_argument("--field-dir", type=Path, default=PROJECT_ROOT / "Imagenes", dest="field")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "dataset.yaml"))
    return parser.parse_args()


def main() -> None:
    """Extrae caracteristicas, calcula las comparaciones y escribe el JSON."""
    args = _parse_args()
    cache = args.run_dir / "design_cache"
    cache.mkdir(parents=True, exist_ok=True)
    stats = load_ood_stats(args.run_dir / "export" / "ood_stats.json")
    labels = stats["labels"]
    models = _Models(args.run_dir, args.config)

    rows = {}
    for split in ("train", "val", "test"):
        with open(args.splits_dir / f"{split}.csv", encoding="utf-8") as handle:
            rows[split] = list(csv.DictReader(handle))
    sets = {s: [args.data_root / r["image_path"] for r in rows[s]] for s in rows}
    truth = {s: np.array([labels.index(r["label"]) for r in rows[s]]) for s in rows}
    for name in CORE + GRASSES:
        sets[name] = sorted(p for p in (args.negatives_dir / name).iterdir() if p.is_file())

    own = {
        n: _cached(cache / f"own_{n}.npz", lambda: models.own(p, args.workers))
        for n, p in sets.items()
    }
    sample = np.sort(np.random.default_rng(0).choice(len(sets["train"]), 8000, replace=False))
    train_y = truth["train"][sample]
    evaluated = ("val", "test") + CORE + GRASSES

    def reduced(name):
        return (unit(own[name]["f"]) - stats["pca_mean"]) @ stats["pca_components"].T

    nearest, relative = {}, {}
    for name in evaluated:
        r = reduced(name)
        nearest[name] = _mahalanobis(r, stats["means"], stats["inv_covariance"])
        relative[name] = nearest[name] - _mahalanobis(
            r, stats["background_mean"][None], stats["background_inv_covariance"]
        )
    soft = {n: confidence_rejects(own[n]["l"]) for n in evaluated}
    base = {n: soft[n] | (relative[n] > stats["threshold"]) for n in evaluated}
    predicted = {n: own[n]["l"].argmax(1) for n in evaluated}
    report: dict = {}

    faw = labels.index("fall_armyworm")
    accepted = np.concatenate([predicted[n][~base[n]] for n in CORE])
    train_unit = unit(own["train"]["f"]).astype(np.float32)

    def similarities(name):
        features = unit(own[name]["f"]).astype(np.float32)
        for start in range(0, len(features), 256):
            yield features[start : start + 256] @ train_unit.T

    neighbours = np.concatenate(
        [
            truth["train"][s.argmax(1)]
            for n in ("macetas", "flores", "objetos")
            for s in similarities(n)
        ]
    )
    medians = [float(np.median(nearest[n])) for n in CORE]
    report["causes"] = {
        "accepted_non_maize": int(len(accepted)),
        "accepted_as_fall_armyworm": _percent(accepted == faw),
        "nearest_neighbour_fall_armyworm": _percent(neighbours == faw),
        "val_nearest_distance_p50": round(float(np.median(nearest["val"])), 1),
        "val_nearest_distance_p95": round(float(np.percentile(nearest["val"], 95)), 1),
        "val_relative_distance_p95": round(float(np.percentile(relative["val"], 95)), 2),
        "non_maize_median_range": [round(min(medians)), round(max(medians))],
    }

    centre = own["train"]["f"].mean(0)
    _, _, axes = np.linalg.svd(own["train"]["f"][::4] - centre, full_matrices=False)
    axes = axes[:256]

    def scores(name):
        logits = own[name]["l"]
        peak = logits.max(1)
        centred = own[name]["f"] - centre
        return {
            "distancia_relativa": relative[name],
            "mahalanobis_sin_fondo": nearest[name],
            "diez_vecinos": np.concatenate(
                [1 - np.partition(s, -10, axis=1)[:, -10] for s in similarities(name)]
            ),
            "residual_pca": np.linalg.norm(centred - (centred @ axes.T) @ axes, axis=1),
            "energia": -(peak + np.log(np.exp(logits - peak[:, None]).sum(1))),
            "probabilidad_maxima": -softmax(logits).max(1),
        }

    table = {n: scores(n) for n in ("val", "test") + SCORE_NEGATIVES}
    report["scores"] = {}
    for key in table["val"]:
        limit = np.percentile(table["val"][key], 95)
        negatives = np.concatenate([table[n][key] for n in SCORE_NEGATIVES])
        report["scores"][key] = {
            "test": _percent(table["test"][key] > limit),
            **{n: _percent(table[n][key] > limit) for n in SCORE_NEGATIVES},
            "auroc": round(
                float(
                    roc_auc_score(
                        np.r_[np.zeros(len(table["test"][key])), np.ones(len(negatives))],
                        np.r_[table["test"][key], negatives],
                    )
                ),
                3,
            ),
        }

    budget = base["val"].mean()

    def gaussian(key, **options):
        fitted = _fit_gaussian(own["train"][key][sample], train_y, len(labels), **options)
        return {n: fitted(own[n][key]) for n in evaluated}

    def per_class(values):
        reference = {c: np.sort(values["val"][predicted["val"] == c]) for c in range(len(labels))}
        return {
            n: np.array(
                [
                    np.searchsorted(reference[c], v) / (len(reference[c]) + 1)
                    for v, c in zip(values[n], predicted[n])
                ]
            )
            for n in evaluated
        }

    blocks = {i: gaussian(f"b{i}") for i in range(len(models.base.blocks))}

    def standardized(values):
        middle = np.median(values["val"])
        spread = np.percentile(values["val"], 95) - middle
        return {n: (v - middle) / spread for n, v in values.items()}

    stacked = [standardized(v) for v in [relative, *blocks.values()]]
    variants = {
        "distancia_relativa": relative,
        "umbral_por_clase": per_class(relative),
        "pca_999": gaussian("f", variance=0.999),
        "covarianza_regularizada": gaussian("f", ridge=0.1),
        "pca_95": gaussian("f", variance=0.95),
        "sin_l2": gaussian("f", normalize=False),
        "bloque_5": blocks[5],
        "media_con_bloques": {n: np.mean([s[n] for s in stacked], axis=0) for n in evaluated},
    }
    report["distance_variants"] = {"validation_budget": _percent(base["val"])}
    for key, values in variants.items():
        limit = threshold_for_budget(values["val"], soft["val"], budget)
        rejected = {n: soft[n] | (values[n] > limit) for n in evaluated}
        report["distance_variants"][key] = {
            "non_maize": round(float(np.mean([_percent(rejected[n]) for n in CORE])), 1),
            **{n: _percent(rejected[n]) for n in GRASSES + ("test",)},
        }

    maize_sample = np.random.default_rng(0).choice(8000, 6000, replace=False)
    features = {
        "penultima": {n: unit(own[n]["f"]) for n in evaluated},
        "bloque_5": {n: unit(own[n]["b5"]) for n in evaluated},
    }
    training = {
        "penultima": unit(own["train"]["f"][sample]),
        "bloque_5": unit(own["train"]["b5"][sample]),
    }
    for key, (name, options) in BACKBONES.items():
        extract = {
            n: _cached(
                cache / f"{key}_{n}.npz",
                lambda: {"f": _generic(name, options, p, args.workers)},
            )["f"]
            for n, p in {
                **{n: sets[n] for n in evaluated},
                "train_sample": [sets["train"][i] for i in sample],
            }.items()
        }
        training[key] = unit(extract.pop("train_sample"))
        features[key] = {n: unit(v) for n, v in extract.items()}

    def placement_row(rejected):
        return {
            "non_maize": round(float(np.mean([_percent(rejected[n]) for n in CORE])), 1),
            **{n: _percent(rejected[n]) for n in GRASSES + ("test",)},
        }

    report["filter_placement"] = {"sin_filtro": placement_row(base)}
    for key, values in features.items():
        maize = training[key][maize_sample]
        rejected = {}
        for held_out in CORE:
            blind = _fit_filter(maize, [values[n] for n in CORE if n != held_out], values["val"])
            rejected[held_out] = base[held_out] | blind(values[held_out])
        everything = _fit_filter(maize, [values[n] for n in CORE], values["val"])
        rejected["test"] = base["test"] | everything(values["test"])
        folds = {n: np.random.default_rng(1).integers(0, 5, len(values[n])) for n in GRASSES}
        for name in GRASSES:
            rejected[name] = base[name].copy()
        for fold in range(5):
            gate = _fit_filter(
                maize,
                [values[n] for n in CORE] + [values[n][folds[n] != fold] for n in GRASSES],
                values["val"],
            )
            for name in GRASSES:
                part = folds[name] == fold
                rejected[name][part] |= gate(values[name][part])
        report["filter_placement"][key] = placement_row(rejected)

    chosen = np.random.default_rng(0).choice(len(sets["test"]), 1500, replace=False)
    plantdoc = sorted((args.external_dir / "maiz_plantdoc").iterdir())
    field = sorted(
        p
        for p in args.field.rglob("*")
        if p.is_file()
        and not (p.stem.isdigit() and int(p.stem) in FIELD_DUPLICATES.get(p.parent.name, ()))
    )
    external = {
        "prueba": ([sets["test"][i] for i in chosen], truth["test"][chosen], 0.96),
        "plantdoc": (
            plantdoc,
            np.array([labels.index(PLANTDOC_LABELS[p.name.split("__")[0]]) for p in plantdoc]),
            0.45,
        ),
        "externas": (
            field,
            np.array([labels.index(FIELD_LABELS[p.parent.name]) for p in field]),
            0.45,
        ),
    }
    seeds = models.seeds()
    report["error_detection"] = {}
    for key, (paths, target, coverage) in external.items():
        main_run = _cached(cache / f"err_{key}.npz", lambda: models.own(paths, args.workers))
        extra = _cached(
            cache / f"robust_{key}.npz", lambda: models.robustness(paths, seeds, args.workers)
        )
        single = softmax(main_run["l"])
        flat = extra["views"].reshape(-1, len(labels))
        views = softmax(flat).reshape(extra["views"].shape).mean(1)
        ensemble = (single + softmax(extra["seed_a"]) + softmax(extra["seed_b"])) / 3
        both = (views + softmax(extra["seed_a"]) + softmax(extra["seed_b"])) / 3
        r = (unit(main_run["f"]) - stats["pca_mean"]) @ stats["pca_components"].T
        closest = _mahalanobis(r, stats["means"], stats["inv_covariance"])
        background = _mahalanobis(
            r, stats["background_mean"][None], stats["background_inv_covariance"]
        )
        candidates = {
            "distancia_relativa": (closest - background, single),
            "mahalanobis_sin_fondo": (closest, single),
            "probabilidad_maxima": (1 - single.max(1), single),
            "ocho_vistas": (1 - views.max(1), views),
            "tres_semillas": (1 - ensemble.max(1), ensemble),
            "semillas_y_vistas": (1 - both.max(1), both),
        }
        report["error_detection"][key] = {
            "images": len(paths),
            "coverage": coverage,
            **{
                name: {
                    "accuracy": _percent(probabilities.argmax(1) == target),
                    **errors_at_coverage(score, probabilities.argmax(1) == target, coverage),
                }
                for name, (score, probabilities) in candidates.items()
            },
        }

    output = args.output or args.run_dir / "export" / "ood_design_comparison.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
