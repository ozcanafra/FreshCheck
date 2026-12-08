"""Dönüşümler, veri setleri ve DataLoader'lar."""
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms as T

import config
from utils import seed_worker

# Döndürmede oluşan köşeleri siyah yerine ImageNet ortalama rengiyle doldur
# (normalize sonrası ~0'a denk gelir, modele yapay kenar sinyali vermez).
_FILL = tuple(int(round(m * 255)) for m in config.IMAGENET_MEAN)


def build_transforms():
    train_tf = T.Compose([
        T.Resize(config.RESIZE_SHORT_SIDE),
        T.RandomRotation(config.AUG_ROTATION_DEG, fill=_FILL),   # kırpmadan önce: köşe boşlukları büyük ölçüde dışarıda kalır
        T.RandomCrop(config.IMG_SIZE),                            # hafif kaydırma etkisi
        T.RandomHorizontalFlip(p=config.AUG_HFLIP_P),
        T.ColorJitter(brightness=config.AUG_BRIGHTNESS, contrast=config.AUG_CONTRAST),
        T.ToTensor(),
        T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])
    eval_tf = T.Compose([
        T.Resize(config.RESIZE_SHORT_SIDE),
        T.CenterCrop(config.IMG_SIZE),
        T.ToTensor(),
        T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])
    return train_tf, eval_tf


def build_datasets(data_dir=config.DATA_DIR):
    if not (data_dir / "train").exists():
        raise FileNotFoundError(f"{data_dir} bulunamadı. Önce `python preprocess.py` çalıştırın.")
    train_tf, eval_tf = build_transforms()
    ds = {
        "train": datasets.ImageFolder(data_dir / "train", transform=train_tf),
        "val": datasets.ImageFolder(data_dir / "val", transform=eval_tf),
        "test": datasets.ImageFolder(data_dir / "test", transform=eval_tf),
    }
    classes = ds["train"].classes
    for split in ("val", "test"):
        if ds[split].classes != classes:
            raise ValueError(f"{split} sınıfları train ile aynı değil: {ds[split].classes}")
    return ds, classes


def build_loader(dataset, shuffle: bool) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(config.SEED)
    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=config.NUM_WORKERS > 0,
        worker_init_fn=seed_worker,
        generator=g,
    )
