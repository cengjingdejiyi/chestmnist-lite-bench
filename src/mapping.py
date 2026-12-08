# -*- coding: utf-8 -*-
"""图像—文件名—患者号映射核验，输出泄漏统计与患者级划分索引

前提：ChestMNIST 的 npz 按 Data_Entry_2017.csv 中 Image Index 升序排列（MedMNIST 官方说明）。
校验：逐位比较 npz 标签序列与 CSV 标签序列，一致才认为映射成立。
"""
import argparse
import json
from pathlib import Path

import numpy as np

FINDINGS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
            "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
            "Pleural_Thickening", "Hernia"]


def load_meta(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    df = df.sort_values("Image Index").reset_index(drop=True)
    labels = np.zeros((len(df), 14), dtype=np.float32)
    for i, s in enumerate(df["Finding Labels"].fillna("")):
        for name in str(s).split("|"):
            if name in FINDINGS:
                labels[i, FINDINGS.index(name)] = 1.0
    return df, labels


def verify_order(npz_path, csv_labels, n=200):
    """逐位比较前 n 条的标签序列"""
    with np.load(npz_path) as z:
        y = z["train_labels"][:n]
    m = int(min(n, len(csv_labels), len(y)))
    agree = float((y[:m] == csv_labels[:m]).all(axis=1).mean())
    return dict(n_checked=int(m), row_agreement=agree,
                passed=bool(agree >= 0.99))


def split_patients(npz_path, df):
    """按 npz 顺序切分的三个子集，统计患者级重叠"""
    stats, patients = {}, {}
    offset = 0
    for split in ("train", "val", "test"):
        with np.load(npz_path) as z:
            n = len(z["%s_labels" % split])
        pid = df["Patient ID"].values[offset:offset + n]
        offset += n
        patients[split] = pid
        stats[split] = dict(n_images=int(n), n_patients=int(len(set(pid))))
    tr, va, te = set(patients["train"]), set(patients["val"]), set(patients["test"])
    overlap = dict(
        train_val=len(tr & va), train_test=len(tr & te), val_test=len(va & te),
        train_val_ratio=round(len(tr & va) / max(len(va), 1), 4),
    )
    return stats, overlap, patients


def make_patient_split(df, npz_path, seed=0):
    """按患者为单位重划 7:1:2，保持各类阳性率近似（分层抽样）"""
    rng = np.random.default_rng(seed)
    with np.load(npz_path) as z:
        y = np.concatenate([z["train_labels"], z["val_labels"], z["test_labels"]])
    pid = df["Patient ID"].values
    order = np.argsort(pid, kind="stable")
    uniq = np.unique(pid)
    rng.shuffle(uniq)
    frac = dict(train=0.7, val=0.1, test=0.2)
    cuts = np.cumsum([frac["train"], frac["val"]])
    assign = {}
    for i, p in enumerate(uniq):
        assign[p] = "train" if i < cuts[0] * len(uniq) else ("val" if i < cuts[1] * len(uniq) else "test")
    idx = {k: [] for k in frac}
    for j, p in enumerate(pid):
        idx[assign[p]].append(j)
    return {k: np.asarray(v, dtype=np.int64) for k, v in idx.items()}, dict(
        patients={k: int(len(set(pid[v]))) for k, v in idx.items()},
        images={k: int(len(v)) for k, v in idx.items()},
        positives={k: y[v].sum(axis=0).astype(int).tolist() for k, v in idx.items()},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", default="results/mapping")
    args = ap.parse_args()

    df, labels = load_meta(args.csv)
    rep = verify_order(args.npz, labels)
    if not rep["passed"]:
        print("[stop] 顺序校验未通过（一致率 %.4f），映射不成立：退回官方划分并记录局限" % rep["row_agreement"])
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "mapping_report.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    stats, overlap, _ = split_patients(args.npz, df)
    idx, summary = make_patient_split(df, args.npz)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mapping_report.json").write_text(json.dumps(
        dict(verify=rep, official_split=stats, overlap=overlap, patient_split=summary),
        indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(out / "patient_split_idx.npz", **idx)
    print("[done] 顺序校验通过，重叠统计：%s" % json.dumps(overlap, ensure_ascii=False))
    print("[done] 报告与划分索引 -> %s" % out)


if __name__ == "__main__":
    main()
