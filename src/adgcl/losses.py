"""Imbalance-aware losses + class-weight helper.

The real DrugBank imbalance ratio is ~8,500:1 (measured, not the draft's 1:150),
so reweighting matters. ``compute_class_weights`` uses normalised inverse
frequency with clipping for stability.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(labels, num_classes: int, clip=(0.1, 20.0)):
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0                      # avoid div-by-zero
    w = counts.sum() / (num_classes * counts)      # inverse frequency
    w = w / w.mean()                               # normalise to mean 1
    w = np.clip(w, clip[0], clip[1])
    return torch.tensor(w, dtype=torch.float)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=-1)
        ce = F.nll_loss(logp, target, weight=self.weight, reduction="none")
        pt = logp.gather(1, target.unsqueeze(1)).squeeze(1).exp()
        return (((1 - pt) ** self.gamma) * ce).mean()


def build_loss(name: str, class_weights: torch.Tensor, gamma: float = 2.0):
    name = name.lower()
    if name in ("wce", "ce"):
        return nn.CrossEntropyLoss(weight=class_weights)
    if name == "focal":
        return FocalLoss(gamma=gamma, weight=class_weights)
    raise ValueError(f"unknown loss: {name}")
