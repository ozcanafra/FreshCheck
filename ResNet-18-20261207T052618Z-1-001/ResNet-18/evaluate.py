"""Kaydedilmiş en iyi modeli bir split üzerinde değerlendirir ve tüm çıktıları üretir.

Kullanım:
    python evaluate.py                 # test (nihai sonuçlar)
    python evaluate.py --split val     # val (model seçiminde kullanıldığı için iyimser)
    python evaluate.py --split val test
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

import config
import metrics as M
import plots
from data import build_datasets, build_loader
from engine import evaluate
from model import build_model
from utils import ensure_dirs, get_device, save_json

SPLIT_TR = {"train": "Train", "val": "Validation", "test": "Test"}


def load_checkpoint(path: Path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


def evaluate_split(model, dataset, class_names, split: str, device, out_root: Path) -> dict:
    out_dir = out_root / split
    ensure_dirs(out_dir)
    name = SPLIT_TR[split]
    loader = build_loader(dataset, shuffle=False)
    loss, y_true, y_pred, probs = evaluate(model, loader, nn.CrossEntropyLoss(), device)

    # --- tablo metrikleri
    summary = {"split": split, "n_samples": int(len(y_true)), "loss": float(loss),
               **M.summary_metrics(y_true, y_pred)}
    report = M.report_table(y_true, y_pred, class_names)
    report.to_csv(out_dir / "classification_report.csv", float_format="%.4f")
    (out_dir / "classification_report.txt").write_text(
        M.report_text(y_true, y_pred, class_names), encoding="utf-8")

    # --- confusion matrix (12x12)
    cm = M.confusion(y_true, y_pred, len(class_names))
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(out_dir / "confusion_matrix.csv")
    plots.plot_confusion(cm, class_names, out_dir / "confusion_matrix_counts.png",
                         f"{name} Confusion Matrix (adet)", normalize=False)
    plots.plot_confusion(cm, class_names, out_dir / "confusion_matrix_normalized.png",
                         f"{name} Confusion Matrix (satır oranı = recall)", normalize=True)

    # --- taze / çürük (2x2) + hata türleri
    binary = M.binary_analysis(y_true, y_pred, class_names)
    bcm = binary.pop("binary_cm")
    plots.plot_confusion(bcm, ["taze", "curuk"], out_dir / "confusion_matrix_binary.png",
                         f"{name} Taze / Çürük", normalize=False)
    summary.update(binary)

    # --- sınıf bazında grafik
    plots.plot_per_class(report, class_names, out_dir / "per_class_metrics.png",
                         f"{name} – Sınıf Bazında Precision / Recall / F1")

    # --- tahmin listesi ve hatalı örnekler
    paths = [p for p, _ in dataset.samples]
    conf = probs.max(1)
    pred_df = pd.DataFrame({
        "path": paths,
        "true": [class_names[i] for i in y_true],
        "pred": [class_names[i] for i in y_pred],
        "confidence": conf,
        "correct": y_true == y_pred,
    })
    pred_df.to_csv(out_dir / "predictions.csv", index=False, float_format="%.4f")
    wrong = pred_df[~pred_df["correct"]]
    plots.plot_misclassified(
        list(wrong[["path", "true", "pred", "confidence"]].itertuples(index=False, name=None)),
        out_dir / "misclassified.png",
        f"{name} – Yanlış Sınıflanan Örnekler ({len(wrong)} / {len(pred_df)})",
    )

    save_json(summary, out_dir / "metrics.json")
    return summary


def print_summary(summaries: list[dict]) -> None:
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "loss",
            "binary_accuracy", "errors_total", "errors_freshness_only", "errors_fruit_only", "errors_both"]
    df = pd.DataFrame({s["split"]: [s[k] for k in keys] for s in summaries}, index=keys)
    print("\n" + df.to_string(float_format=lambda v: f"{v:.4f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", default=["test"], choices=["train", "val", "test"])
    ap.add_argument("--checkpoint", type=Path, default=config.BEST_MODEL_PATH)
    ap.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR)
    args = ap.parse_args()

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    print(f"Checkpoint: epoch {ckpt['epoch']}  val Macro-F1 {ckpt['val_macro_f1']:.4f}")
    ds, class_names = build_datasets()
    if class_names != ckpt["class_names"]:
        raise ValueError("Veri setindeki sınıflar checkpoint ile uyuşmuyor.")
    # train'i değerlendirirken veri artırma olmadan ölç
    if "train" in args.split:
        ds["train"].transform = ds["val"].transform
    summaries = [evaluate_split(model, ds[s], class_names, s, device, args.output_dir) for s in args.split]
    print_summary(summaries)


if __name__ == "__main__":
    main()
