"""Eğitimi tekrarlamadan history.csv'den loss / başarı / lr eğrilerini yeniden çizer.

Kullanım:  python plot_curves.py
"""
import pandas as pd
import torch

import config
import plots


def main():
    hist = pd.read_csv(config.HISTORY_PATH)
    best_epoch = torch.load(config.BEST_MODEL_PATH, map_location="cpu", weights_only=True)["epoch"]
    plots.plot_history(hist, best_epoch, config.FIGURE_DIR)
    print(f"Eğriler yeniden çizildi -> {config.FIGURE_DIR} (en iyi epoch {best_epoch})")


if __name__ == "__main__":
    main()
