# -*- coding: utf-8 -*-
"""汇总 summary.csv，输出表格与图"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    root = Path("results")
    summary = root / "summary.csv"
    if not summary.exists():
        print("[warn] results/summary.csv 不存在，先跑几个配置")
        return
    df = pd.read_csv(summary)
    agg = (df.groupby(["run_name", "mode", "loss"], as_index=False)
             .agg(trainable=("trainable_params", "max"),
                  auprc=("test_macro_auprc", "mean"),
                  auprc_sd=("test_macro_auprc", "std"),
                  f1_t0=("test_macro_f1_t0", "mean"),
                  f1_t1=("test_macro_f1_t1", "mean"),
                  seconds=("train_seconds", "mean")))
    agg["gain"] = agg["f1_t1"] - agg["f1_t0"]
    print(agg.to_string(index=False, float_format=lambda v: "%.4f" % v))

    figs = root / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = range(len(agg))
    ax.bar([i - 0.2 for i in x], agg["f1_t0"], width=0.38, label="T0 阈值 0.5")
    ax.bar([i + 0.2 for i in x], agg["f1_t1"], width=0.38, label="T1 逐类阈值")
    ax.set_xticks(list(x))
    ax.set_xticklabels(agg["run_name"], rotation=15, fontsize=9)
    ax.set_ylabel("测试集宏 F1")
    ax.set_title("固定阈值与逐类阈值的宏 F1 对照")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs / "t0_vs_t1_macro_f1.png", dpi=200)
    plt.close(fig)
    agg.to_csv(root / "summary_by_run.csv", index=False, encoding="utf-8")
    print("[done] figures -> %s" % figs)


if __name__ == "__main__":
    main()
