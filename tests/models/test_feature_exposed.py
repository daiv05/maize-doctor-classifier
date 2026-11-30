import pytest
import torch

from src.models import build_model, list_models
from src.models.feature_exposed import FeatureExposedModel, GateFeatureModel

NUM_CLASSES = 9


@pytest.mark.parametrize("model_name", list_models())
def test_forward_returns_logits_and_pooled_features(model_name):
    model = build_model(model_name, num_classes=NUM_CLASSES, pretrained=False)
    model.eval()
    wrapped = FeatureExposedModel(model, model_name)

    with torch.no_grad():
        logits, features = wrapped(torch.randn(1, 3, 224, 224))

    assert logits.shape == (1, NUM_CLASSES)
    assert features.shape == (1, wrapped.feature_dim)


def test_unknown_torchvision_model_falls_back_to_probed_dim():
    model = build_model("shufflenet_v2_x1_0", num_classes=NUM_CLASSES, pretrained=False)
    wrapped = FeatureExposedModel(model, "shufflenet_v2_x1_0")

    assert wrapped.feature_dim == 1024


def test_gate_model_keeps_logits_and_features_and_adds_pooled_block():
    torch.manual_seed(0)
    model = build_model("efficientnet_lite0", num_classes=NUM_CLASSES, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    captured = {}
    handle = model.blocks[5].register_forward_hook(
        lambda module, args, output: captured.__setitem__("block", output)
    )

    with torch.no_grad():
        logits, features = FeatureExposedModel(model, "efficientnet_lite0")(x)
        handle.remove()
        gate_logits, gate_features, block = GateFeatureModel(model, "efficientnet_lite0")(x)

    torch.testing.assert_close(gate_logits, logits)
    torch.testing.assert_close(gate_features, features)
    torch.testing.assert_close(block, captured["block"].mean(dim=(2, 3)))
    assert block.shape == (2, 192)


def test_gate_model_rejects_architectures_without_timm_blocks():
    model = build_model("shufflenet_v2_x1_0", num_classes=NUM_CLASSES, pretrained=False)

    with pytest.raises(ValueError, match="shufflenet_v2_x1_0"):
        GateFeatureModel(model, "shufflenet_v2_x1_0")
