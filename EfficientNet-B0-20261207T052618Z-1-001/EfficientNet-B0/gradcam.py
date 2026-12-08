"""Grad-CAM: model karar verirken görselin neresine bakıyor?

Hedef katman: features[8] — son 1x1 evrişim (7x7, 1280 kanal; 224'e büyütülür).
Gösterim: "spotlight" — modelin baktığı bölge parlak, ilgisiz bölge karartılmış;
renkler bozulmadığı için çürük lekesini doğrudan görebilirsiniz. Mavi çizgi = CAM'in %50 eşiği.

Kullanım:
    python gradcam.py                         # test: tüm hatalar + her sınıftan 3 doğru örnek
    python gradcam.py --split val --per-class 4
    python gradcam.py --images a.jpg b.png    # istediğiniz görseller
"""
import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

import config
import plots  # stil ayarları + _save
from data import build_datasets, build_loader
from engine import evaluate
from evaluate import load_checkpoint
from model import gradcam_target_layer
from preprocess import to_rgb
from utils import ensure_dirs, get_device, set_seed

CONTOUR = "#3987e5"
DISPLAY_TF = T.Compose([T.Resize(config.RESIZE_SHORT_SIDE), T.CenterCrop(config.IMG_SIZE)])
TENSOR_TF = T.Compose([T.ToTensor(), T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)])


# ------------------------------------------------------------- Grad-CAM
class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self.acts = None
        self.grads = None
        layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.acts = out
        if out.requires_grad:  # no_grad altındaki normal tahminlerde hook kurulmaz
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """x: (1,3,H,W). Döner: cam (H,W) [0,1], olasılıklar (C,)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = logits.softmax(1)[0]
        if class_idx is None:
            class_idx = int(probs.argmax())
        logits[0, class_idx].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)          # kanal önem ağırlıkları
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max().clamp(min=1e-8)
        return cam.detach().cpu().numpy(), probs.detach().cpu().numpy()


def load_image(path):
    with Image.open(path) as im:
        img = DISPLAY_TF(to_rgb(im))
    return np.asarray(img) / 255.0, TENSOR_TF(img).unsqueeze(0)


# ------------------------------------------------------------- çizim
def _draw(ax, panel):
    img, cam = panel["img"], panel.get("cam")
    if cam is None:
        ax.imshow(img)
    else:
        ax.imshow(np.clip(img * (0.15 + 0.85 * cam[..., None]), 0, 1))
        ax.contour(cam, levels=[0.5], colors=[CONTOUR], linewidths=1.3)
    ax.set_title(panel["title"], fontsize=7.5, fontweight="normal", color=plots.INK)
    ax.axis("off")


def draw_grid(items, items_per_row: int, title: str, path: Path):
    """items: her biri panel listesi olan örnekler. Aynı örneğin panelleri yan yana gruplanır."""
    k = len(items[0])
    rows = int(np.ceil(len(items) / items_per_row))
    fig = plt.figure(figsize=(items_per_row * k * 2.0 + 0.4, rows * 2.45 + 0.6), layout="constrained")
    subfigs = np.atleast_2d(fig.subfigures(rows, items_per_row, wspace=0.06, hspace=0.02))
    for sf in subfigs.ravel():
        sf.set_facecolor(plots.SURFACE)
    for i, item in enumerate(items):
        axes = np.atleast_1d(subfigs.ravel()[i].subplots(1, k))
        for ax, panel in zip(axes, item):
            _draw(ax, panel)
    for sf in subfigs.ravel()[len(items):]:
        sf.subplots(1, 1).axis("off")
    fig.suptitle(title, color=plots.INK, fontweight="bold")
    plots._save(fig, path)


# ------------------------------------------------------------- iş akışları
def explain_error(gc, path, true_idx, class_names, device):
    img, x = load_image(path)
    x = x.to(device)
    cam_pred, probs = gc(x)
    pred_idx = int(probs.argmax())
    cam_true, _ = gc(x, true_idx)
    return [
        {"img": img, "title": f"Gerçek: {class_names[true_idx]}"},
        {"img": img, "cam": cam_pred, "title": f"Tahmin: {class_names[pred_idx]}\n%{probs[pred_idx]*100:.0f}"},
        {"img": img, "cam": cam_true, "title": f"Gerçek sınıf için CAM\n%{probs[true_idx]*100:.0f}"},
    ], probs[pred_idx]


def explain_one(gc, path, class_names, device, label=None):
    img, x = load_image(path)
    cam, probs = gc(x.to(device))
    pred = int(probs.argmax())
    head = label if label is not None else Path(path).name[:22]
    return [
        {"img": img, "title": head},
        {"img": img, "cam": cam, "title": f"{class_names[pred]}  %{probs[pred]*100:.0f}"},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--per-class", type=int, default=3, help="her sınıftan gösterilecek doğru örnek sayısı")
    ap.add_argument("--images", nargs="*", type=Path, help="kendi görselleriniz")
    ap.add_argument("--checkpoint", type=Path, default=config.BEST_MODEL_PATH)
    ap.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR / "gradcam")
    args = ap.parse_args()

    set_seed(config.SEED)
    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    class_names = ckpt["class_names"]
    model.float().eval()
    gc = GradCAM(model, gradcam_target_layer(model))
    ensure_dirs(args.output_dir)

    # --- serbest görseller
    if args.images:
        items = [explain_one(gc, p, class_names, device) for p in args.images]
        out = args.output_dir / "custom.png"
        draw_grid(items, items_per_row=min(3, len(items)), title="Grad-CAM – Seçilen Görseller", path=out)
        print(f"Kaydedildi: {out}")
        return

    # --- split üzerinde tahminler
    ds, _ = build_datasets()
    dataset = ds[args.split]
    if args.split == "train":
        dataset.transform = ds["val"].transform
    _, y_true, y_pred, _ = evaluate(model, build_loader(dataset, shuffle=False), nn.CrossEntropyLoss(), device)
    paths = [p for p, _ in dataset.samples]
    name = {"train": "Train", "val": "Validation", "test": "Test"}[args.split]
    out_dir = args.output_dir / args.split
    ensure_dirs(out_dir)

    # 1) Hatalı örnekler: tahmin edilen sınıf ve gerçek sınıf için ayrı CAM
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong):
        res = [explain_error(gc, paths[i], int(y_true[i]), class_names, device) for i in wrong]
        res.sort(key=lambda r: -r[1])  # en emin olunan hatalar önce
        draw_grid([r[0] for r in res], items_per_row=2,
                  title=f"{name} – Hatalı Örneklerde Grad-CAM ({len(wrong)} / {len(paths)})",
                  path=out_dir / "gradcam_errors.png")

    # 2) Doğru örnekler: her sınıftan rastgele (seed'li) örnek
    rng = random.Random(config.SEED)
    items = []
    for c, cname in enumerate(class_names):
        idx = [i for i in np.where((y_true == c) & (y_pred == c))[0]]
        for i in sorted(rng.sample(idx, min(args.per_class, len(idx)))):
            items.append(explain_one(gc, paths[i], class_names, device, label=cname))
    draw_grid(items, items_per_row=args.per_class,
              title=f"{name} – Doğru Sınıflanan Örneklerde Grad-CAM (sınıf başına {args.per_class})",
              path=out_dir / "gradcam_correct.png")

    print(f"Hatalı: {len(wrong)}  |  doğru örnek: {len(items)}  ->  {out_dir}")


if __name__ == "__main__":
    main()
