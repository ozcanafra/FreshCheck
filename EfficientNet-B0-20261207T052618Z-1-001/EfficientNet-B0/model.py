"""EfficientNet-B0 (ImageNet ağırlıkları): yalnızca 7x7 son aşama + classifier eğitilir.

ResNet-18'deki "layer4 + fc" tarifinin karşılığı:
    features[6]  MBConv, 192 kanal, 14->7 px   (2.03 M)
    features[7]  MBConv, 320 kanal, 7x7        (0.72 M)
    features[8]  1x1 conv, 1280 kanal, 7x7     (0.41 M)
    classifier   Dropout(0.2) + Linear(1280 -> 12)
Eğitilen pay ~%79 (ResNet-18 layer4: ~%75).

Mimarinin kendi düzenlileştirmesi korunur: classifier Dropout 0.2 ve stochastic depth
(donmuş bloklar eval modunda kaldığı için yalnızca features[6-7]'de etkin).
"""
import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

import config

TRAINABLE_STAGES = (6, 7, 8)                       # features indeksleri
FROZEN_STAGES = tuple(i for i in range(9) if i not in TRAINABLE_STAGES)


def _backbone_params(model: nn.Module):
    for i in TRAINABLE_STAGES:
        yield from model.features[i].parameters()


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    for p in model.parameters():
        p.requires_grad = False
    for p in _backbone_params(model):
        p.requires_grad = True

    # classifier = [Dropout(0.2), Linear]; yalnızca Linear yenilenir
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def set_train_mode(model: nn.Module) -> None:
    """model.train() + donmuş aşamalardaki BatchNorm istatistiklerini (ve stochastic depth'i) sabit tut."""
    model.train()
    for i in FROZEN_STAGES:
        model.features[i].eval()


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    param_groups = [
        {"params": list(_backbone_params(model)), "lr": config.LR_BACKBONE},
        {"params": model.classifier.parameters(), "lr": config.LR_HEAD},
    ]
    return torch.optim.AdamW(param_groups, weight_decay=config.WEIGHT_DECAY)


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Son 7x7 evrişim katmanı (1280 kanal)."""
    return model.features[8]


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
