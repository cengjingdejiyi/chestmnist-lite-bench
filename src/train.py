# -*- coding: utf-8 -*-
"""配置驱动的训练与评估（对齐选题表：frozen / last_stage × 固定阈值 / 逐类阈值）"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from . import metrics as M
from .data import MultiLabelDataset, load_arrays
from .losses import build_loss
from .models import build_model


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def trainable_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = int(args.seed if args.seed is not None else cfg["train"].get("seed", 0))
    set_seed(seed)
    device = torch.device(cfg["train"].get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    print("[info] run=%s seed=%d device=%s mode=%s" % (cfg["run_name"], seed, device,
                                                      cfg["model"].get("mode", "last_stage")))

    splits, mean, std = load_arrays(cfg)
    xtr, ytr = splits["train"]
    bs = int(cfg["train"].get("batch_size", 128))
    nw = int(cfg["data"].get("num_workers", 0))
    train_dl = DataLoader(MultiLabelDataset(xtr, ytr, mean, std, train=True), batch_size=bs,
                          shuffle=True, num_workers=nw)
    val_dl = DataLoader(MultiLabelDataset(*splits["val"], mean, std), batch_size=bs, num_workers=nw)
    test_dl = DataLoader(MultiLabelDataset(*splits["test"], mean, std), batch_size=bs, num_workers=nw)
    print("[info] n_classes=%d sizes train/val/test = %d/%d/%d"
          % (ytr.shape[1], len(train_dl.dataset), len(val_dl.dataset), len(test_dl.dataset)))

    model = build_model(cfg).to(device)
    print("[info] trainable params = %d" % trainable_params(model))
    criterion, loss_tag = build_loss(cfg, ytr)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=float(cfg["train"].get("lr", 1e-3)),
                            weight_decay=float(cfg["train"].get("weight_decay", 0.01)))
    epochs, patience = int(cfg["train"].get("epochs", 12)), int(cfg["train"].get("patience", 5))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_val, best_state, wait, history = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        vp, vy = predict(model, val_dl, device)
        val_auprc = M.macro_auprc(vp, vy)
        history.append(dict(epoch=ep, loss=float(np.mean(losses)), val_macro_auprc=val_auprc))
        print("[info] ep %02d loss %.4f val_macro_auprc %.4f" % (ep, np.mean(losses), val_auprc))
        if val_auprc > best_val:
            best_val, wait = val_auprc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print("[info] early stop at epoch %d" % ep)
                break
    seconds = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    vp, vy = predict(model, val_dl, device)
    tp, ty = predict(model, test_dl, device)
    grid = np.arange(float(cfg["eval"].get("grid_lo", 0.05)),
                     float(cfg["eval"].get("grid_hi", 0.95)) + 1e-9,
                     float(cfg["eval"].get("grid_step", 0.05)))
    # 阈值只在验证集拟合
    scan = M.threshold_scan(vp, vy, grid)
    thr = np.array([r["best_t"] for r in scan])

    f1_t0, rows_t0 = M.macro_f1(tp, ty, np.full(tp.shape[1], 0.5))
    f1_t1, rows_t1 = M.macro_f1(tp, ty, thr)
    result = dict(
        run_name=cfg["run_name"], seed=seed, mode=cfg["model"].get("mode", "last_stage"),
        loss=loss_tag, size=int(cfg["data"].get("size", 28)),
        n_classes=int(tp.shape[1]), trainable_params=trainable_params(model),
        train_seconds=round(seconds, 2),
        val_macro_auprc=float(best_val), test_macro_auprc=M.macro_auprc(tp, ty),
        test_macro_auc=M.mean_auc(tp, ty),
        test_macro_f1_t0=float(f1_t0), test_macro_f1_t1=float(f1_t1),
        test_ece=M.ece(tp, ty),
        gain_f1_t1_over_t0=float(f1_t1 - f1_t0),
        per_class_t0=rows_t0, per_class_t1=rows_t1, history=history,
    )

    out_dir = Path(args.out) / ("%s_s%d" % (cfg["run_name"], seed))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(out_dir / "probs_val.npz", probs=vp, labels=vy)
    np.savez(out_dir / "probs_test.npz", probs=tp, labels=ty)
    with open(out_dir / "thresholds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scan[0].keys()))
        w.writeheader()
        w.writerows(scan)

    summary = Path(args.out) / "summary.csv"
    fields = ["run_name", "seed", "mode", "loss", "size", "n_classes", "trainable_params",
              "train_seconds", "val_macro_auprc", "test_macro_auprc", "test_macro_auc",
              "test_macro_f1_t0", "test_macro_f1_t1", "gain_f1_t1_over_t0", "test_ece"]
    row = {k: result[k] for k in fields}
    header = not summary.exists()
    with open(summary, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if header:
            w.writeheader()
        w.writerow(row)

    print("[done] AUPRC %.4f | F1@0.5 %.4f | F1@per-class %.4f | gain %+.4f"
          % (result["test_macro_auprc"], f1_t0, f1_t1, result["gain_f1_t1_over_t0"]))
    print("[done] artifacts -> %s" % out_dir)


if __name__ == "__main__":
    main()
