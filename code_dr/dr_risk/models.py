from __future__ import annotations

from torch import nn
from torchvision import models


def _replace_classifier(model: nn.Module, name: str, num_classes: int) -> nn.Module:
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "convnext_tiny":
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "swin_t":
        model.head = nn.Linear(model.head.in_features, num_classes)
    return model


def build_model(name: str, num_classes: int = 5, pretrained: bool = False) -> nn.Module:
    base = name
    for prefix in ("cora_dr_", "order_dr_dg_", "lors_"):
        if base.startswith(prefix):
            base = base[len(prefix):]
    weights = None
    if pretrained:
        if base == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT
        elif base == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT
        elif base == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT
        elif base == "swin_t":
            weights = models.Swin_T_Weights.DEFAULT
    if base == "resnet18":
        model = models.resnet18(weights=weights)
    elif base == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
    elif base == "convnext_tiny":
        model = models.convnext_tiny(weights=weights)
    elif base == "swin_t":
        model = models.swin_t(weights=weights)
    else:
        raise ValueError(f"Unsupported model: {name}")
    return _replace_classifier(model, base, num_classes)
