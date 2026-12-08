"""Seed, cihaz ve dosya yardımcıları."""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # benchmark=True hız kazandırır; sonuçlar birebir değil "neredeyse" tekrarlanabilir olur.
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    """DataLoader işçilerinin her birine tekrarlanabilir seed verir."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA bulunamadı. Eğitim GPU (RTX 4060) üzerinde yapılmalı.")
    device = torch.device("cuda")
    print(f"Cihaz: {torch.cuda.get_device_name(0)}")
    return device


def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
