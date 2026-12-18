"""EfficientNet-B7 + CBAM của nhóm (giống ProjectDR2026/src/training/model.py), cộng các hàm nạp checkpoint.

Cấu trúc:  ảnh 600x600 → B7 (timm, forward_features) → CBAM → global average pooling → vector 2560
           → head = Linear(2560, 1) → điểm hồi quy.
- T-08 fine-tune cả mạng từ checkpoint Stage 1.
- T-09 lấy vector 2560 (model.embed) của checkpoint Stage 1, không train.

Cần torch và timm (chỉ Nhóm 1, trên server).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .preprocess import IMAGENET_MEAN, IMAGENET_STD

BACKBONE = "tf_efficientnet_b7_ns"          # tên dùng khi train Stage 1 (timm báo deprecated nhưng vẫn nạp được)


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv1(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        return out * self.sa(out)


class APTOSModel(nn.Module):
    """Cùng tên tham số với model cũ, để nạp được state_dict của stage1_best.pth."""

    def __init__(self, model_name=BACKBONE, num_classes=1, pretrained=False, use_cbam=True):
        super().__init__()
        self.model_name = model_name
        self.use_cbam = use_cbam
        self.encoder = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        num_features = self.encoder.num_features
        if use_cbam:
            self.cbam = CBAM(num_features)
        self.head = nn.Linear(num_features, num_classes)

    def embed(self, x):
        """Vector sau CBAM + global average pooling, trước head (đặc trưng cho SVM / RF)."""
        features = self.encoder.forward_features(x)
        if self.use_cbam:
            features = self.cbam(features)
        return F.adaptive_avg_pool2d(features, 1).flatten(1)

    def forward(self, x):
        return self.head(self.embed(x))


def load_checkpoint(path, device="cpu", model_name=BACKBONE, use_cbam=True) -> APTOSModel:
    """Tạo model và nạp state_dict (stage1_best.pth hoặc checkpoint của T-08). Báo lỗi nếu thiếu hoặc thừa khoá."""
    model = APTOSModel(model_name=model_name, use_cbam=use_cbam, pretrained=False)
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}       # checkpoint lưu từ DataParallel
    model.load_state_dict(state, strict=True)
    return model.to(device)


def to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """Ảnh RGB uint8 (H, W, 3) đã tiền xử lý → tensor (3, H, W) chuẩn hoá theo ImageNet."""
    x = torch.from_numpy(img_uint8).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std
