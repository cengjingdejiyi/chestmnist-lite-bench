# -*- coding: utf-8 -*-
"""批量运行 配置 × 种子"""
import argparse
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    for cfg in args.configs:
        for seed in args.seeds:
            cmd = [sys.executable, "-m", "src.train", "--config", cfg,
                   "--seed", str(seed), "--out", args.out]
            print("[run]", " ".join(cmd))
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
