"""Bir epoch eğitim ve değerlendirme döngüleri."""
import numpy as np
import torch

import config
from model import set_train_mode


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    set_train_mode(model)
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.USE_AMP):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == labels).sum().item()
        n += bs
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Ortalama loss, gerçek etiketler, tahminler ve softmax olasılıkları döner."""
    model.eval()
    total_loss, n = 0.0, 0
    y_true, y_pred, probs = [], [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.USE_AMP):
            logits = model(images)
            loss = criterion(logits, labels)
        bs = labels.size(0)
        total_loss += loss.item() * bs
        n += bs
        p = torch.softmax(logits.float(), dim=1)
        y_true.append(labels.cpu().numpy())
        y_pred.append(p.argmax(1).cpu().numpy())
        probs.append(p.cpu().numpy())
    return (
        total_loss / n,
        np.concatenate(y_true),
        np.concatenate(y_pred),
        np.concatenate(probs),
    )
