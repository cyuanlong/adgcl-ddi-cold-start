"""Imbalance-appropriate metrics: accuracy, macro-F1, macro-AUPRC.

AUPRC (average precision) is reported instead of leaning on AUC-ROC, which is
optimistic under heavy imbalance. Macro averages are taken over classes present
in the evaluated split to avoid undefined values.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score)
from sklearn.preprocessing import label_binarize


def compute_metrics(y_true, y_pred, probs, num_classes: int) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=list(range(num_classes)),
                        average="macro", zero_division=0)

    Y = label_binarize(y_true, classes=list(range(num_classes)))
    aps = []
    for c in range(num_classes):
        if Y[:, c].sum() > 0:
            aps.append(average_precision_score(Y[:, c], probs[:, c]))
    macro_auprc = float(np.mean(aps)) if aps else float("nan")

    return {
        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "macro_auprc": macro_auprc,
        "n": int(len(y_true)),
        "n_classes_present": int((Y.sum(0) > 0).sum()),
    }
