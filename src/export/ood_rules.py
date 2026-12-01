from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

MIN_CONFIDENCE = 0.6
MIN_MARGIN = 0.15

_VECTORS = ("background_mean", "pca_mean")


def load_ood_stats(path: Path) -> dict:
    """
    Decodifica `ood_stats.json`.

    @param {Path} path Archivo escrito por `compute_ood_stats.py`.
    @returns {dict} Matrices, vectores, `threshold` y `labels`.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    classes, features, reduced = data["num_classes"], data["feature_dim"], data["pca_dim"]
    shapes = {
        "means": ("mean_per_class_b64", (classes, reduced)),
        "inv_covariance": ("inv_covariance_b64", (reduced, reduced)),
        "background_inv_covariance": ("background_inv_covariance_b64", (reduced, reduced)),
        "pca_components": ("pca_components_b64", (reduced, features)),
    }
    shapes.update({name: (f"{name}_b64", (-1,)) for name in _VECTORS})
    stats = {
        name: np.frombuffer(base64.b64decode(data[key]), dtype=np.float32).reshape(shape)
        for name, (key, shape) in shapes.items()
    }
    return {**stats, "threshold": data["threshold"], "labels": data["labels"]}


def softmax(logits: np.ndarray) -> np.ndarray:
    """
    Softmax por fila.

    @param {np.ndarray} logits Salidas (N, clases).
    @returns {np.ndarray} Probabilidades (N, clases).
    """
    exponent = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exponent / exponent.sum(axis=1, keepdims=True)


def confidence_rejects(logits: np.ndarray) -> np.ndarray:
    """
    Regla de confianza de la app: probabilidad maxima o margen insuficientes.

    @param {np.ndarray} logits Salidas (N, clases).
    @returns {np.ndarray} Booleanos (N,).
    """
    ordered = np.sort(softmax(logits), axis=1)
    top, second = ordered[:, -1], ordered[:, -2]
    return (top < MIN_CONFIDENCE) | (top - second < MIN_MARGIN)


def distance_scores(features: np.ndarray, stats: dict) -> np.ndarray:
    """
    Distancia de Mahalanobis relativa a la clase mas cercana.

    @param {np.ndarray} features Vectores de la penultima capa (N, dim).
    @param {dict} stats Resultado de `load_ood_stats`.
    @returns {np.ndarray} Puntuaciones (N,).
    """
    normalized = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    reduced = (normalized - stats["pca_mean"]) @ stats["pca_components"].T

    def mahalanobis(mean: np.ndarray, inverse: np.ndarray) -> np.ndarray:
        difference = reduced - mean
        return np.einsum("ij,jk,ik->i", difference, inverse, difference)

    nearest = np.stack(
        [mahalanobis(mean, stats["inv_covariance"]) for mean in stats["means"]], axis=1
    ).min(axis=1)
    return nearest - mahalanobis(stats["background_mean"], stats["background_inv_covariance"])
