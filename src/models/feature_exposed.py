from __future__ import annotations

import torch
import torch.nn as nn

# Nombres de modelos del registry construidos con torchvision (no exponen
# forward_features/forward_head como timm), junto con la dimensión de su
# vector de features pooled antes del head de clasificación.
_TORCHVISION_FEATURE_DIMS = {
    "efficientnet_b0": 1280,
    "shufflenet_v2_x1_0": 1024,
}


class FeatureExposedModel(nn.Module):
    """
    Envuelve un modelo del registry para que su forward retorne
    `(logits, pooled_features)` en vez de solo `logits`.

    `pooled_features` es el vector de la penúltima capa (antes del head de
    clasificación), usado para calcular distancia de Mahalanobis en el
    detector de imágenes fuera de dominio (OOD).
    """

    def __init__(self, model: nn.Module, model_name: str) -> None:
        super().__init__()
        self.model = model
        self.model_name = model_name
        # `num_features` de timm describe el canal del backbone, no siempre la
        # dimensión real de `forward_head(..., pre_logits=True)` (ej. ghostnetv2,
        # mobilenet_v3: tienen una conv-head intermedia que cambia el ancho). Se
        # deriva del propio forward con un tensor dummy para no adivinar mal.
        self.feature_dim = self._probe_feature_dim(model_name)

    def _probe_feature_dim(self, model_name: str) -> int:
        if model_name in _TORCHVISION_FEATURE_DIMS:
            return _TORCHVISION_FEATURE_DIMS[model_name]
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                device = next(self.model.parameters()).device
                dummy = torch.zeros(1, 3, 224, 224, device=device)
                _, features = self._forward_timm(dummy)
            return int(features.shape[1])
        finally:
            self.model.train(was_training)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.model_name == "efficientnet_b0":
            return self._forward_torchvision_efficientnet(x)
        if self.model_name == "shufflenet_v2_x1_0":
            return self._forward_torchvision_shufflenet(x)
        return self._forward_timm(x)

    def _forward_timm(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_features = self.model.forward_features(x)
        pooled_features = self.model.forward_head(raw_features, pre_logits=True)
        logits = self.model.forward_head(raw_features)
        return logits, pooled_features

    def _forward_torchvision_efficientnet(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.model.features(x)
        pooled = self.model.avgpool(features)
        pooled = torch.flatten(pooled, 1)
        logits = self.model.classifier(pooled)
        return logits, pooled

    def _forward_torchvision_shufflenet(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.model.conv1(x)
        x = self.model.maxpool(x)
        x = self.model.stage2(x)
        x = self.model.stage3(x)
        x = self.model.stage4(x)
        x = self.model.conv5(x)
        pooled = x.mean([2, 3])
        logits = self.model.fc(pooled)
        return logits, pooled


class GateFeatureModel(nn.Module):
    """
    Envuelve un EfficientNet de timm para que su forward retorne
    `(logits, pooled_features, block_features)`.

    `block_features` es la salida de la etapa `block_index` promediada en las dimensiones
    espaciales. Alimenta el filtro de hoja de maiz: las etapas intermedias conservan
    informacion que distingue imagenes ajenas al cultivo y que la penultima capa pierde.

    @param {nn.Module} model EfficientNet de timm en el que existe `blocks`.
    @param {str} model_name Nombre del modelo en el registry.
    @param {int} block_index Etapa de `blocks` que se expone.
    @throws {ValueError} Si el modelo no es un EfficientNet de timm o no tiene esa etapa.
    """

    def __init__(self, model: nn.Module, model_name: str, block_index: int = 5) -> None:
        super().__init__()
        required = ("conv_stem", "bn1", "blocks", "conv_head", "bn2")
        if not all(hasattr(model, name) for name in required):
            raise ValueError(f"{model_name} no expone las etapas de un EfficientNet de timm")
        if not 0 <= block_index < len(model.blocks):
            raise ValueError(f"{model_name} no tiene la etapa {block_index}")
        self.model = model
        self.model_name = model_name
        self.block_index = block_index

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.model.bn1(self.model.conv_stem(x))
        block_features = None
        for index, stage in enumerate(self.model.blocks):
            x = stage(x)
            if index == self.block_index:
                block_features = x.mean(dim=(2, 3))
        x = self.model.bn2(self.model.conv_head(x))
        pooled_features = self.model.forward_head(x, pre_logits=True)
        logits = self.model.forward_head(x)
        return logits, pooled_features, block_features
