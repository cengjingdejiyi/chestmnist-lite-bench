# -*- coding: utf-8 -*-
"""生成静态演示页：逐标签 PR 曲线 + 阈值滑块（阈值取自验证集拟合值）"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import metrics as M
from .data import CHEST_LABELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="结果目录，如 results/m1_laststage_s0")
    ap.add_argument("--max-points", type=int, default=2000)
    ap.add_argument("--out", default="demo/index.html")
    args = ap.parse_args()

    run = Path(args.run)
    z = np.load(run / "probs_val.npz")
    probs, labels = z["probs"], z["labels"]
    if len(probs) > args.max_points:
        idx = np.linspace(0, len(probs) - 1, args.max_points).astype(int)
        probs, labels = probs[idx], labels[idx]

    import csv
    with open(run / "thresholds.csv", "r", encoding="utf-8") as f:
        thr = {int(r["cls"]): float(r["best_t"]) for r in csv.DictReader(f)}

    payload = dict(
        labels=[CHEST_LABELS[i] for i in range(probs.shape[1])],
        curves=M.pr_points(probs, labels, n=60),
        thresholds=thr,
        probs=[[round(float(v), 4) for v in row] for row in probs],
        targets=[[int(v) for v in row] for row in labels],
    )

    html = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print("[done] demo -> %s（直接用浏览器打开）" % out)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>胸片多标签：逐标签 PR 曲线与阈值</title>
<style>
body{font-family:"Microsoft YaHei",sans-serif;margin:24px;color:#222}
h1{font-size:19px} .grid{display:flex;flex-wrap:wrap;gap:18px}
.card{border:1px solid #ddd;border-radius:8px;padding:12px;width:300px}
canvas{width:276px;height:200px;background:#fff}
input[type=range]{width:276px}
.small{font-size:12px;color:#666}
</style></head><body>
<h1>逐标签 PR 曲线与阈值交互（验证集）</h1>
<p class="small">曲线为验证集上的完整 PR 曲线；圆点为当前阈值下的工作点。默认阈值来自验证集逐类扫描。</p>
<div class="grid" id="grid"></div>
<script>
const D = __DATA__;
const grid = document.getElementById('grid');
D.labels.forEach((name, c) => {
  const card = document.createElement('div'); card.className = 'card';
  card.innerHTML = `<div><b>${name}</b> <span class="small" id="f1-${c}"></span></div>
    <canvas id="cv-${c}" width="552" height="400"></canvas>
    <input type="range" id="r-${c}" min="0.01" max="0.99" step="0.01" value="${D.thresholds[c] ?? 0.5}">
    <div class="small" id="t-${c}"></div>`;
  grid.appendChild(card);
  const cv = card.querySelector('canvas'), ctx = cv.getContext('2d');
  const draw = () => {
    const t = parseFloat(document.getElementById(`r-${c}`).value);
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.strokeStyle = '#bbb'; ctx.strokeRect(40, 20, cv.width - 70, cv.height - 60);
    ctx.beginPath();
    D.curves[c].forEach(([r, p], i) => {
      const x = 40 + r * (cv.width - 70), y = 20 + (1 - p) * (cv.height - 60);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.strokeStyle = '#1f4e79'; ctx.lineWidth = 2; ctx.stroke();
    let tp = 0, fp = 0, fn = 0;
    D.probs.forEach((row, i) => {
      const pred = row[c] >= t, y = D.targets[i][c];
      if (pred && y) tp++; else if (pred && !y) fp++; else if (!pred && y) fn++;
    });
    const prec = tp / (tp + fp || 1), rec = tp / (tp + fn || 1);
    const f1 = 2 * prec * rec / (prec + rec || 1);
    ctx.fillStyle = '#c00000'; ctx.beginPath();
    ctx.arc(40 + rec * (cv.width - 70), 20 + (1 - prec) * (cv.height - 60), 6, 0, 2 * Math.PI); ctx.fill();
    document.getElementById(`f1-${c}`).textContent = `F1 ${f1.toFixed(3)}`;
    document.getElementById(`t-${c}`).textContent = `阈值 ${t.toFixed(2)} ｜ 召回 ${rec.toFixed(3)} ｜ 精度 ${prec.toFixed(3)} ｜ 阳性数 ${tp + fn}`;
  };
  document.getElementById(`r-${c}`).addEventListener('input', draw);
  draw();
});
</script></body></html>
"""

if __name__ == "__main__":
    main()
