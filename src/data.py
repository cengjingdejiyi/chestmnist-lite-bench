# -*- coding: utf-8 -*-
"""数据接口：MedMNIST / 本地 npz / 合成数据；支持标签子集"""
import numpy as np
import torch
from torch.utils.data import Dataset

NUM_CLASSES = 14

# ChestMNIST 的 14 类标签顺序（MedMNIST 官方顺序）
CHEST_LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
                "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
                "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]

# 默认 5 个常见所见
DEFAULT_CLASSES = [0, 1, 2, 3, 4]


def _to_uint8(item):
    arr = np.array(item) if hasattr(item, "mode") else np.asarray(item)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = np.round(arr * 255.0)
        arr = arr.astype(np.uint8)
    if arr.ndim == 2:
        arr = arr[..., None]
    return arr


def _medmnist_arrays(size, split, root):
    from medmnist import ChestMNIST
    try:
        ds = ChestMNIST(split=split, size=size, download=True, root=root)
    except TypeError:
        ds = ChestMNIST(split=split, download=True, root=root)
    n = len(ds)
    x = np.empty((n, size, size, 1), dtype=np.uint8)
    y = np.empty((n, NUM_CLASSES), dtype=np.float32)
    for i in range(n):
        img, lab = ds[i]
        x[i] = _to_uint8(img)
        y[i] = np.asarray(lab, dtype=np.float32).reshape(-1)
    return x, y


def _npz_arrays(path, split):
    with np.load(path) as z:
        x = z["%s_images" % split]
        y = z["%s_labels" % split]
    x = x[..., None] if x.ndim == 3 else x
    return x.astype(np.uint8), y.astype(np.float32)


def _synthetic_arrays(n, size, seed,
                      prevalence=(0.18, 0.03, 0.12, 0.18, 0.05, 0.06, 0.03, 0.04,
                                  0.04, 0.02, 0.02, 0.01, 0.03, 0.01)):
    """每类给一个固定位置的高斯斑块，强度由标签决定；仅用于跑通管线"""
    rng = np.random.default_rng(seed)
    y = (rng.random((n, NUM_CLASSES)) < np.asarray(prevalence)).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    x = np.zeros((n, size, size, 1), dtype=np.float32)
    for c in range(NUM_CLASSES):
        cy, cx = 4 + (c % 4) * 6, 4 + (c // 4) * 6
        blob = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 2.5 ** 2))).astype(np.float32)
        x[..., 0] += y[:, c][:, None, None] * blob[None, :, :]
    x[..., 0] += 0.35 * rng.normal(size=(n, size, size)).astype(np.float32)
    x[..., 0] += rng.random((n, 1, 1)).astype(np.float32) * 0.1
    x = np.clip(x, 0, 1)
    return (x * 255).round().astype(np.uint8), y


class MultiLabelDataset(Dataset):
    def __init__(self, x, y, mean, std, train=False, augment=True):
        self.x, self.y = x, y
        self.mean, self.std = float(mean), float(std)
        self.augment = bool(train and augment)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = torch.from_numpy(self.x[i]).permute(2, 0, 1).float().div(255.0)
        img = (img - self.mean) / self.std
        if self.augment and torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[2])
        return img, torch.from_numpy(self.y[i])


def _subset(arr, n, seed):
    if not n or n >= len(arr[0]):
        return arr
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(arr[0]), size=n, replace=False)
    return arr[0][idx], arr[1][idx]


def load_arrays(cfg):
    d = cfg["data"]
    source = d.get("source", "medmnist")
    size = int(d.get("size", 28))
    splits = {}
    for split in ("train", "val", "test"):
        if source == "synthetic":
            n = {"train": 600, "val": 200, "test": 200}[split]
            splits[split] = _synthetic_arrays(n, size, seed=100 + len(split))
        elif source == "npz":
            splits[split] = _npz_arrays(d["npz"], split)
        else:
            splits[split] = _medmnist_arrays(size, split, d.get("root", "data"))

    classes = d.get("classes")
    if classes:
        idx = np.asarray(classes, dtype=int)
        for split in splits:
            splits[split] = (splits[split][0], splits[split][1][:, idx])

    for split, key in (("train", "max_train"), ("val", "max_val"), ("test", "max_test")):
        if d.get(key):
            splits[split] = _subset(splits[split], int(d[key]), seed=7)

    xtr = splits["train"][0].astype(np.float32) / 255.0
    mean, std = float(xtr.mean()), float(xtr.std() + 1e-6)
    return splits, mean, std
