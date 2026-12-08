"""Eğitim eğrileri, confusion matrix'ler, sınıf bazında metrikler ve hatalı örnek ızgarası."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ekransız kayıt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

import config

# ------------------------------------------------------------- stil
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
C_TRAIN = "#2a78d6"   # mavi
C_VAL = "#eb6834"     # turuncu
C_THIRD = "#1baf7a"   # aqua
BEST = "#52514e"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2,
    "font.family": "DejaVu Sans",
})


LEGEND_TOP = dict(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.3)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _mark_best(ax, best_epoch):
    ax.axvline(best_epoch, color=BEST, lw=1, ls="--")
    ax.annotate(f"en iyi: epoch {best_epoch}", xy=(best_epoch, 1), xycoords=("data", "axes fraction"),
                xytext=(4, -12), textcoords="offset points", color=INK_2, fontsize=8)


# ------------------------------------------------------------- eğriler
def plot_loss(history: pd.DataFrame, best_epoch: int, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history["epoch"], history["train_loss"], color=C_TRAIN, label="Train")
    ax.plot(history["epoch"], history["val_loss"], color=C_VAL, label="Validation")
    _mark_best(ax, best_epoch)
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss")
    ax.set_title("Train – Validation Loss", pad=26)
    ax.set_ylim(bottom=0)
    ax.legend(**LEGEND_TOP)
    _save(fig, path)


def plot_accuracy(history: pd.DataFrame, best_epoch: int, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history["epoch"], history["train_acc"], color=C_TRAIN, label="Train accuracy")
    ax.plot(history["epoch"], history["val_acc"], color=C_VAL, label="Validation accuracy")
    ax.plot(history["epoch"], history["val_macro_f1"], color=C_THIRD, ls=":", label="Validation Macro-F1")
    _mark_best(ax, best_epoch)
    ax.set(xlabel="Epoch", ylabel="Skor")
    ax.set_title("Başarı Eğrileri", pad=26)
    lo = min(history[["train_acc", "val_acc", "val_macro_f1"]].min().min(), 0.9)
    ax.set_ylim(max(0, lo - 0.02), 1.005)
    ax.legend(**LEGEND_TOP)
    _save(fig, path)


def plot_lr(history: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(history["epoch"], history["lr_backbone"], color=C_TRAIN, label=config.BACKBONE_LABEL)
    ax.plot(history["epoch"], history["lr_head"], color=C_VAL, label=config.HEAD_LABEL)
    ax.set_yscale("log")
    ax.set(xlabel="Epoch", ylabel="LR (log)")
    ax.set_title("Öğrenme Oranı (Cosine)", pad=26)
    ax.legend(**LEGEND_TOP)
    _save(fig, path)


# ------------------------------------------------------------- confusion matrix
def plot_confusion(cm: np.ndarray, labels, path: Path, title: str, normalize: bool):
    data = cm.astype(float)
    if normalize:
        data = data / data.sum(axis=1, keepdims=True).clip(min=1)
    n = len(labels)
    size = max(4.5, 0.62 * n + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    ax.grid(False)
    im = ax.imshow(data, cmap=SEQ_BLUE, vmin=0, vmax=1 if normalize else data.max())
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels)
    ax.set(xlabel="Tahmin", ylabel="Gerçek", title=title)
    thresh = (1 if normalize else data.max()) * 0.55
    for i in range(n):
        for j in range(n):
            v = data[i, j]
            if v == 0:
                continue
            txt = f"{v:.2f}" if normalize else f"{int(v)}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8 if n > 6 else 11,
                    color="#ffffff" if v > thresh else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, path)


# ------------------------------------------------------------- sınıf bazında metrikler
def plot_per_class(report: pd.DataFrame, class_names, path: Path, title: str):
    df = report.loc[class_names, ["precision", "recall", "f1-score"]]
    x = np.arange(len(class_names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(8, 0.85 * len(class_names)), 4.8))
    for k, (col, color, name) in enumerate(
        [("precision", C_TRAIN, "Precision"), ("recall", C_VAL, "Recall"), ("f1-score", C_THIRD, "F1-score")]
    ):
        ax.bar(x + (k - 1) * w, df[col], width=w * 0.92, color=color, label=name)
    ax.set_xticks(x, class_names, rotation=45, ha="right")
    lo = float(df.min().min())
    ax.set_ylim(max(0, min(lo, 0.9) - 0.05), 1.01)
    ax.grid(axis="x", visible=False)
    ax.set(title=title, ylabel="Skor")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=3)
    _save(fig, path)


# ------------------------------------------------------------- hatalı örnekler
def _center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def plot_misclassified(records, path: Path, title: str, max_n: int = 36):
    """records: [(dosya_yolu, gerçek, tahmin, güven), ...]"""
    records = sorted(records, key=lambda r: -r[3])[:max_n]   # en emin olunan hatalar önce
    if not records:
        return
    cols = 6
    rows = int(np.ceil(len(records) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 3.0), layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (fp, true, pred, conf) in zip(axes, records):
        with Image.open(fp) as im:
            ax.imshow(_center_crop_square(im.convert("RGB")))
        ax.set_title(f"Gerçek: {true}\nTahmin: {pred}\n({conf:.0%})", fontsize=7.5,
                     color=INK, fontweight="normal")
    fig.suptitle(title, color=INK, fontweight="bold")
    _save(fig, path)


def plot_history(history: pd.DataFrame, best_epoch: int, fig_dir: Path):
    plot_loss(history, best_epoch, fig_dir / "loss_curve.png")
    plot_accuracy(history, best_epoch, fig_dir / "accuracy_curve.png")
    plot_lr(history, fig_dir / "lr_schedule.png")
