# -*- coding: utf-8 -*-
"""多标签损失"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def pos_weight_from(y_train):
    pos = y_train.sum(axis=0)
    neg = len(y_train) - pos
    w = neg / (pos + 1e-6)
    return (w / w.mean()).astype(np.float32)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - p_t) ** self.gamma * ce).mean()


def build_loss(cfg, y_train):
    lcfg = cfg.get("loss", {})
    name = lcfg.get("name", "bce")
    if name == "wbce":
        w = torch.tensor(pos_weight_from(y_train)).view(1, -1)
        return nn.BCEWithLogitsLoss(pos_weight=w), "wbce"
    if name == "focal":
        return FocalLoss(lcfg.get("gamma", 2.0), lcfg.get("alpha", 0.25)), "focal"
    return nn.BCEWithLogitsLoss(), "bce"
