# -*- coding: utf-8 -*-
"""指标、阈值扫描与 PR 曲线"""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def macro_auprc(probs, y):
    vals = [average_precision_score(y[:, c], probs[:, c])
            for c in range(probs.shape[1]) if y[:, c].sum() > 0]
    return float(np.mean(vals)) if vals else float("nan")


def mean_auc(probs, y):
    vals = [roc_auc_score(y[:, c], probs[:, c])
            for c in range(probs.shape[1]) if 0 < y[:, c].sum() < len(y)]
    return float(np.mean(vals)) if vals else float("nan")


def f1_at(score, target, t):
    pred = score >= t
    tp = float(np.sum(pred & (target == 1)))
    fp = float(np.sum(pred & (target == 0)))
    fn = float(np.sum(~pred & (target == 1)))
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp + 1e-12)
    rec = tp / (tp + fn + 1e-12)
    return 2 * prec * rec / (prec + rec + 1e-12)


def per_class_scores(probs, y, thresholds):
    rows = []
    for c in range(probs.shape[1]):
        s, t = probs[:, c], y[:, c]
        pred = s >= thresholds[c]
        tp = float(np.sum(pred & (t == 1)))
        fp = float(np.sum(pred & (t == 0)))
        fn = float(np.sum(~pred & (t == 1)))
        prec = tp / (tp + fp + 1e-12)
        rec = tp / (tp + fn + 1e-12)
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        rows.append(dict(cls=int(c), support=int(t.sum()), threshold=float(thresholds[c]),
                         f1=f1, precision=prec, recall=rec))
    return rows


def macro_f1(probs, y, thresholds):
    rows = per_class_scores(probs, y, thresholds)
    return float(np.mean([r["f1"] for r in rows])), rows


def ece(probs, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    vals = []
    for c in range(probs.shape[1]):
        p, t = probs[:, c], y[:, c]
        e = 0.0
        for i in range(bins):
            m = (p > edges[i]) & (p <= edges[i + 1])
            if m.sum() == 0:
                continue
            e += m.mean() * abs(p[m].mean() - t[m].mean())
        vals.append(e)
    return float(np.mean(vals))


def threshold_scan(probs, y, grid):
    """验证集上逐类扫描，取 F1 最大的阈值"""
    rows = []
    for c in range(probs.shape[1]):
        scores = np.array([f1_at(probs[:, c], y[:, c], t) for t in grid])
        rows.append(dict(cls=int(c), support=int(y[:, c].sum()),
                         best_t=float(grid[int(np.argmax(scores))]),
                         best_f1=float(scores.max())))
    return rows


def pr_points(probs, y, n=60):
    """返回逐类 PR 曲线点，用于演示页"""
    out = {}
    for c in range(probs.shape[1]):
        if y[:, c].sum() == 0:
            out[int(c)] = [[0.0, 0.0]]
            continue
        prec, rec, _ = precision_recall_curve(y[:, c], probs[:, c])
        idx = np.linspace(0, len(rec) - 1, min(n, len(rec))).astype(int)
        out[int(c)] = [[float(round(rec[i], 4)), float(round(prec[i], 4))] for i in idx]
    return out
