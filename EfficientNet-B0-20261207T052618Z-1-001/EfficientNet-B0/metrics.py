"""Accuracy, Precision, Recall, F1, Macro-F1, Support ve confusion matrix hesapları."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def summary_metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def report_table(y_true, y_pred, class_names) -> pd.DataFrame:
    """Sınıf bazında precision/recall/f1/support + accuracy, macro avg, weighted avg."""
    rep = classification_report(
        y_true, y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    acc = rep.pop("accuracy")
    df = pd.DataFrame(rep).T[["precision", "recall", "f1-score", "support"]]
    df["support"] = df["support"].astype(int)
    df.loc["accuracy"] = [np.nan, np.nan, acc, int(df.loc["macro avg", "support"])]
    return df


def report_text(y_true, y_pred, class_names) -> str:
    return classification_report(
        y_true, y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )


def confusion(y_true, y_pred, n_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


# ------------------------------------------------------------- taze / çürük özet
def freshness_of(class_names) -> np.ndarray:
    """Her sınıf için 0 = taze, 1 = çürük."""
    out = []
    for c in class_names:
        if c.startswith("taze"):
            out.append(0)
        elif c.startswith("curuk"):
            out.append(1)
        else:
            raise ValueError(f"Sınıf adı taze_/curuk_ ile başlamıyor: {c}")
    return np.array(out)


def fruit_of(class_names) -> list[str]:
    return [c.split("_", 1)[1] for c in class_names]


def binary_analysis(y_true, y_pred, class_names) -> dict:
    """12 sınıflı tahminleri taze/çürük ikilisine indirger ve hata türlerini ayırır."""
    fresh = freshness_of(class_names)
    fruit = np.array(fruit_of(class_names))
    bt, bp = fresh[y_true], fresh[y_pred]
    wrong = y_true != y_pred
    same_fruit = fruit[y_true] == fruit[y_pred]
    p, r, f1, _ = precision_recall_fscore_support(bt, bp, average="binary", pos_label=1, zero_division=0)
    return {
        "binary_cm": confusion_matrix(bt, bp, labels=[0, 1]),
        "binary_accuracy": float(accuracy_score(bt, bp)),
        "binary_precision_curuk": float(p),
        "binary_recall_curuk": float(r),
        "binary_f1_curuk": float(f1),
        "errors_total": int(wrong.sum()),
        "errors_freshness_only": int((wrong & same_fruit).sum()),   # meyve doğru, tazelik yanlış
        "errors_fruit_only": int((wrong & ~same_fruit & (bt == bp)).sum()),  # tazelik doğru, meyve yanlış
        "errors_both": int((wrong & ~same_fruit & (bt != bp)).sum()),
    }
