"""ResNet-18 (ImageNet ağırlıkları): yalnızca layer4 + fc eğitilir."""
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

import config

FROZEN_BLOCKS = ("conv1", "bn1", "layer1", "layer2", "layer3")


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)

    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, num_classes)  # yeni katman, requires_grad=True
    return model


def set_train_mode(model: nn.Module) -> None:
    """model.train() + donmuş bloklardaki BatchNorm istatistiklerini sabit tut.

    requires_grad=False ağırlıkları dondurur ama BN'in running_mean/var değerleri
    train modunda yine güncellenir. Donmuş kısmı eval moduna alarak ImageNet
    istatistiklerini koruyoruz.
    """
    model.train()
    for name in FROZEN_BLOCKS:
        getattr(model, name).eval()


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    param_groups = [
        {"params": model.layer4.parameters(), "lr": config.LR_BACKBONE},
        {"params": model.fc.parameters(), "lr": config.LR_HEAD},
    ]
    return torch.optim.AdamW(param_groups, weight_decay=config.WEIGHT_DECAY)


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
