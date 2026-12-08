# -*- coding: utf-8 -*-
"""轻量 CNN 与适配小图的 ResNet-18；支持 frozen / last_stage 两种微调模式"""
import torch.nn as nn
from torchvision.models import resnet18


class SmallCNN(nn.Module):
    def __init__(self, n_classes=5, widths=(32, 64, 128, 256)):
        super().__init__()
        blocks, in_c = [], 1
        for w in widths:
            blocks.append(nn.Sequential(
                nn.Conv2d(in_c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            in_c = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_c, n_classes)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))


def build_resnet18(n_classes=5, pretrained=True, small_input=True):
    try:
        m = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    except Exception as exc:
        print("[warn] pretrained weights unavailable (%s), fallback to random init" % exc)
        m = resnet18(weights=None)
    if small_input:
        # 28x28：首层 7x7 改 3x3、步长 1，并去掉首层池化
        m.conv1 = nn.Conv2d(1, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
    else:
        m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def build_model(cfg):
    m = cfg["model"]
    if m.get("name", "resnet18") == "smallcnn":
        model = SmallCNN(cfg.get("n_classes", 5))
        last_stage = model.features[-1]
    else:
        model = build_resnet18(cfg.get("n_classes", 5),
                               pretrained=m.get("pretrained", True),
                               small_input=m.get("adapt_small_input", True))
        last_stage = model.layer4
    set_mode(model, m.get("mode", "last_stage"), last_stage)
    return model


def set_mode(model, mode, last_stage):
    """frozen：仅训练分类头；last_stage：再解冻最后一个阶段"""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    if mode == "last_stage":
        for p in last_stage.parameters():
            p.requires_grad = True
    elif mode != "frozen":
        raise ValueError("unknown mode: %s" % mode)
