"""EfficientNet-B0 (features[6-8] + classifier) eğitimi: 50 epoch, erken durdurma yok, en iyi model kaydedilir.

Eğitim bitince en iyi model otomatik olarak val ve TEST üzerinde değerlendirilir.
Nihai sonuçlar: outputs/results/test/

Kullanım:
    python train.py
    python train.py --epochs 1 --output-dir <klasör>    # hızlı deneme
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

import config
import plots
from data import build_datasets, build_loader
from engine import evaluate, train_one_epoch
from evaluate import evaluate_split, load_checkpoint, print_summary
from metrics import summary_metrics
from model import build_model, build_optimizer, count_params
from utils import ensure_dirs, get_device, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    args = ap.parse_args()

    out = args.output_dir
    ckpt_dir, fig_dir, res_dir = out / "checkpoints", out / "figures", out / "results"
    best_path, last_path, hist_path = ckpt_dir / "best_model.pth", ckpt_dir / "last_model.pth", out / "history.csv"
    ensure_dirs(ckpt_dir, fig_dir, res_dir)

    set_seed(config.SEED)
    device = get_device()
    print(f"Model: {config.MODEL_NAME}")

    # ---------------------------------------------------------------- veri
    ds, class_names = build_datasets()
    train_loader = build_loader(ds["train"], shuffle=True)
    val_loader = build_loader(ds["val"], shuffle=False)
    print(f"Sınıflar ({len(class_names)}): {class_names}")
    print(f"Görsel sayısı -> train {len(ds['train'])} | val {len(ds['val'])} | test {len(ds['test'])}")

    # ---------------------------------------------------------------- model
    model = build_model(len(class_names)).to(device)
    total, trainable = count_params(model)
    print(f"Parametre: toplam {total:,} | eğitilen ({config.BACKBONE_LABEL} + {config.HEAD_LABEL}) {trainable:,} (%{100*trainable/total:.0f})")

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=config.MIN_LR)
    scaler = torch.amp.GradScaler("cuda", enabled=config.USE_AMP)

    # ---------------------------------------------------------------- eğitim
    history = []
    best = {"macro_f1": -1.0, "loss": float("inf"), "epoch": 0}
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr_bb, lr_head = (g["lr"] for g in optimizer.param_groups)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, y_true, y_pred, _ = evaluate(model, val_loader, criterion, device)
        vm = summary_metrics(y_true, y_pred)
        scheduler.step()

        is_best = vm["macro_f1"] > best["macro_f1"] or (
            vm["macro_f1"] == best["macro_f1"] and val_loss < best["loss"])
        state = {
            "model_state": model.state_dict(),
            "class_names": class_names,
            "epoch": epoch,
            "val_macro_f1": vm["macro_f1"],
            "val_accuracy": vm["accuracy"],
            "val_loss": val_loss,
            "config": config.as_dict(),
        }
        if is_best:
            best = {"macro_f1": vm["macro_f1"], "loss": val_loss, "epoch": epoch}
            torch.save(state, best_path)
        torch.save(state, last_path)

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": vm["accuracy"], "val_macro_f1": vm["macro_f1"],
            "val_macro_precision": vm["macro_precision"], "val_macro_recall": vm["macro_recall"],
            "lr_backbone": lr_bb, "lr_head": lr_head, "time_s": time.time() - t0,
        })
        pd.DataFrame(history).to_csv(hist_path, index=False, float_format="%.6f")

        print(f"Epoch {epoch:02d}/{args.epochs} | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {vm['accuracy']:.4f} macroF1 {vm['macro_f1']:.4f} | "
              f"lr {lr_bb:.1e}/{lr_head:.1e} | {time.time() - t0:.1f}s"
              + ("  * en iyi" if is_best else ""), flush=True)

    print(f"\nEğitim bitti: {(time.time() - t_start) / 60:.1f} dk. "
          f"En iyi epoch {best['epoch']} (val Macro-F1 {best['macro_f1']:.4f}, val loss {best['loss']:.4f})")

    # ---------------------------------------------------------------- eğriler
    hist = pd.DataFrame(history)
    plots.plot_history(hist, best["epoch"], fig_dir)

    # ---------------------------------------------------------------- en iyi model ile val + TEST
    model, _ = load_checkpoint(best_path, device)
    summaries = [evaluate_split(model, ds[s], class_names, s, device, res_dir) for s in ("val", "test")]
    print("\nEn iyi model sonuçları (val iyimserdir; NİHAİ sonuç = test):")
    print_summary(summaries)


if __name__ == "__main__":
    main()
