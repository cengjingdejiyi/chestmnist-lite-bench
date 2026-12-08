# -*- coding: utf-8 -*-
"""自检用例：不依赖真实数据，全部在合成数据上运行"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import metrics as M  # noqa: E402
from src.data import CHEST_LABELS, _synthetic_arrays  # noqa: E402
from src.mapping import load_meta, verify_order  # noqa: E402
from src.models import SmallCNN, set_mode  # noqa: E402


def test_synthetic_shapes():
    x, y = _synthetic_arrays(50, 28, seed=0)
    assert x.shape == (50, 28, 28, 1) and x.dtype == np.uint8
    assert y.shape == (50, 14) and set(np.unique(y)) <= {0.0, 1.0}


def test_frozen_only_head():
    model = SmallCNN(5)
    set_mode(model, "frozen", model.features[-1])
    frozen = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert frozen == sum(p.numel() for p in model.fc.parameters())
    set_mode(model, "last_stage", model.features[-1])
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) > frozen


def test_f1_bounds():
    y = np.array([1, 1, 0, 0], dtype=float)
    assert M.f1_at(np.array([0.9, 0.8, 0.2, 0.1]), y, 0.5) == pytest.approx(1.0)
    assert M.f1_at(np.array([0.1, 0.1, 0.1, 0.1]), y, 0.5) == 0.0


def test_threshold_scan_and_macro():
    rng = np.random.default_rng(0)
    y = (rng.random((200, 2)) < 0.3).astype(float)
    probs = np.clip(0.6 * y + rng.random((200, 2)) * 0.4, 0, 1)
    scan = M.threshold_scan(probs, y, np.arange(0.1, 0.9, 0.05))
    assert len(scan) == 2 and all(0.1 <= r["best_t"] <= 0.85 for r in scan)
    f1, rows = M.macro_f1(probs, y, np.array([r["best_t"] for r in scan]))
    assert 0.0 <= f1 <= 1.0 and len(rows) == 2


def test_mapping_order(tmp_path):
    x, y = _synthetic_arrays(30, 28, seed=1)
    np.savez(tmp_path / "mini.npz", train_images=x[:20], train_labels=y[:20],
             val_images=x[20:25], val_labels=y[20:25],
             test_images=x[25:], test_labels=y[25:])
    rows = ["Image Index,Finding Labels,Patient ID"]
    for i in range(30):
        names = [CHEST_LABELS[c] for c in range(14) if y[i, c] > 0]
        rows.append("%03d_000.png,%s,%d" % (i, "|".join(names) or "No Finding", i // 3))
    (tmp_path / "meta.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    df, labels = load_meta(tmp_path / "meta.csv")
    rep = verify_order(tmp_path / "mini.npz", labels)
    assert rep["passed"] and rep["row_agreement"] == 1.0


def test_smoke_run(tmp_path):
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "src.train", "--config", "configs/smoke.yaml",
                    "--out", str(out)], cwd=str(ROOT), check=True,
                   stdout=subprocess.DEVNULL)
    assert (out / "smoke_synthetic_s0" / "metrics.json").exists()
    assert (out / "summary.csv").exists()
