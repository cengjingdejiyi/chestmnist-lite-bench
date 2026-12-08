# chestmnist-lite-bench

本科毕业设计选题表 **题目 2：基于轻量微调与阈值优化的胸片多标签识别** 的代码。

## 与选题表要求的对应

| 选题表要求 | 本仓库实现 |
|---|---|
| 选 3–5 个常见所见 | `data.classes` 指定标签索引，默认 5 类（Atelectasis、Cardiomegaly、Effusion、Infiltration、Mass） |
| 比较冻结主干与末段微调 | `model.mode: frozen` / `last_stage`（后者仅解冻最后一个残差阶段与分类头） |
| 固定阈值 vs 验证集逐类阈值 | `metrics.py`：T0 = 0.5，T1 = 验证集逐类最优阈值，测试集只评估一次 |
| 报告宏 AUPRC、宏 F1、各类召回 | `metrics.json` 同时给出宏 AUPRC、两种阈值下的宏 F1、逐类召回与精度 |
| 用源图映射按患者划分 | `src/mapping.py`：按 Image Index 顺序恢复图像—患者对应，输出重叠统计与患者级划分索引 |
| 逐标签 PR 曲线与阈值演示 | `python -m src.demo` 生成 `demo/index.html`，滑块阈值，默认取验证集拟合值 |

## 快速开始

```bash
pip install -r requirements.txt

# 0) 离线自检：合成数据，验证管线（不产生任何科学结论）
python -m src.train --config configs/smoke.yaml

# 1) 冻结主干 vs 末段微调
python -m src.train --config configs/m0_frozen.yaml --seed 0
python -m src.train --config configs/m1_laststage.yaml --seed 0

# 2) 批量跑 2 配置 × 3 种子
python scripts/run_matrix.py --configs configs/m0_frozen.yaml configs/m1_laststage.yaml --seeds 0 1 2

# 3) 患者级划分核验（需要 Data_Entry_2017.csv）
python -m src.mapping --csv data/Data_Entry_2017.csv --npz data/chestmnist_28.npz

# 4) 演示页（用验证集概率，生成静态 HTML）
python -m src.demo --run results/m1_laststage_s0
```

## 目录

```
configs/      一次运行 = 一个 YAML
src/mapping.py 图像—文件名—患者号映射核验，输出泄漏统计与患者级划分
src/data.py    数据接口（MedMNIST / npz / 合成），标签子集选择
src/models.py  轻量 CNN / ResNet-18，frozen 与 last_stage 两种微调模式
src/losses.py  交叉熵 / 加权交叉熵 / Focal
src/metrics.py 宏 AUPRC、宏 F1、逐类召回、阈值扫描、PR 曲线点
src/train.py   训练与评估入口
src/demo.py    逐标签 PR 曲线 + 阈值滑块（静态 HTML）
src/report.py  汇总与出图
```

## 关键约束（照选题表执行）

- 阈值只在**验证集**拟合，测试集只评估一次；不反复调参。
- 选择哪几个所见依据**训练集**阳性数决定，不用测试集信息。
- 结果按 3 个种子报告均值 ± 标准差；差异不显著时如实写「不显著」。

## 已知局限

- 映射是否成立依赖「npz 顺序 = Image Index 升序」这一前提，必须用标签序列逐位校验，校验不过则退回官方划分并在论文中写明。
- VinDr-CXR 需认证，作为选做外测，不进入主线。

## 文档

- `docs/创新点与风险.md`：创新点、证据、适用边界与风险预案（与提交老师的说明同源）
- `docs/实验计划与验收.md`：分组表、指标口径、假设判定标准与命令
- `results/RESULTS.md`：结果表模板，真实数据跑完后回填

## 自检

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 不下载数据，合成数据上验证指标、冻结模式、映射顺序与端到端流程
```

## 常用命令（Makefile）

```bash
make install   # 安装依赖
make smoke     # 合成数据自检
make m0        # 冻结主干
make m1        # 末段微调
make matrix    # 2 配置 × 3 种子
make mapping   # 患者映射核验
make report    # 汇总与出图
make demo      # 生成演示页
make test      # 跑自检用例
```

## 数据说明

ChestMNIST 28×28 的 npz 约 60 MB，需自行下载后放入 `data/`，并校验
MD5 `02c8a6516a18b556561a56cbdd36c4a8`。原始 PNG 约 45 GB，仅在映射需要内容匹配时使用。
