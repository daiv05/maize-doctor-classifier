from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class LeafGate:
    """
    Filtro lineal que puntua cuanto se aleja una imagen de una hoja de maiz.

    @property {np.ndarray} weights Pesos sobre el vector normalizado con L2.
    @property {float} bias Termino independiente.
    @property {float} threshold Puntuaciones mayores se consideran ajenas al maiz.
    """

    weights: np.ndarray
    bias: float
    threshold: float


def _normalize(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-12)


def leaf_gate_scores(features: np.ndarray, gate: LeafGate) -> np.ndarray:
    """
    Puntua cada vector de caracteristicas.

    @param {np.ndarray} features Vectores (N, dim) sin normalizar.
    @param {LeafGate} gate Filtro ajustado.
    @returns {np.ndarray} Puntuaciones (N,).
    """
    return _normalize(features) @ gate.weights.astype(np.float64) + gate.bias


def fit_leaf_gate(
    maize_train: np.ndarray,
    non_maize_train: np.ndarray,
    maize_val: np.ndarray,
    percentile: float = 99.0,
    regularization: float = 10.0,
) -> LeafGate:
    """
    Ajusta una regresion logistica maiz contra no maiz y calibra su umbral.

    @param {np.ndarray} maize_train Vectores de hojas de maiz para entrenar.
    @param {np.ndarray} non_maize_train Vectores de imagenes ajenas al maiz.
    @param {np.ndarray} maize_val Vectores de maiz que fijan el umbral.
    @param {float} percentile Percentil de `maize_val` usado como umbral.
    @param {float} regularization Inverso de la fuerza de regularizacion.
    @returns {LeafGate} Filtro ajustado.
    """
    samples = _normalize(np.concatenate([maize_train, non_maize_train]))
    targets = np.concatenate([np.zeros(len(maize_train)), np.ones(len(non_maize_train))])
    classifier = LogisticRegression(C=regularization, max_iter=3000, class_weight="balanced")
    classifier.fit(samples, targets)
    gate = LeafGate(
        weights=classifier.coef_[0].astype(np.float32),
        bias=float(classifier.intercept_[0]),
        threshold=0.0,
    )
    threshold = float(np.percentile(leaf_gate_scores(maize_val, gate), percentile))
    return LeafGate(weights=gate.weights, bias=gate.bias, threshold=threshold)


def write_leaf_gate(path: Path, gate: LeafGate, metadata: dict) -> Path:
    """
    Serializa el filtro en el JSON que consume la app.

    @param {Path} path Destino.
    @param {LeafGate} gate Filtro ajustado.
    @param {dict} metadata Procedencia y metricas que acompanan al filtro.
    @returns {Path} `path`.
    """
    payload = {
        **metadata,
        "schema_version": SCHEMA_VERSION,
        "feature_dim": int(gate.weights.shape[0]),
        "weights_b64": base64.b64encode(gate.weights.astype(np.float32).tobytes()).decode("ascii"),
        "bias": gate.bias,
        "threshold": gate.threshold,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def read_leaf_gate(path: Path) -> tuple[LeafGate, dict]:
    """
    Lee un filtro serializado.

    @param {Path} path Archivo escrito por `write_leaf_gate`.
    @returns {tuple[LeafGate, dict]} Filtro y contenido completo del JSON.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    weights = np.frombuffer(base64.b64decode(payload["weights_b64"]), dtype=np.float32)
    return LeafGate(weights, float(payload["bias"]), float(payload["threshold"])), payload
