"""三种实验结构的统一入口。"""
from __future__ import annotations

from .base_cnn import BaseCNN
from .deep_cnn import DEEP_STAGES, DeepCNN
from .wide_cnn import WIDE_STAGES, WideCNN

MODEL_NAMES = ("base", "deep", "wide")
MODEL_CLASSES = {"base": BaseCNN, "deep": DeepCNN, "wide": WideCNN}
BASE_STAGES = ((32,), (64,), (128,), (256,))


def model_spec(name: str, num_classes: int = 6) -> dict:
    """返回可写入 config/checkpoint 的结构描述。"""
    key = name.lower()
    if key not in MODEL_CLASSES:
        raise ValueError(f"未知模型 {name!r}，应为 {MODEL_NAMES} 之一")
    if key == "base":
        stages = BASE_STAGES
        base_channels = 32
    elif key == "deep":
        stages = DEEP_STAGES
        base_channels = None
    else:
        stages = WIDE_STAGES
        base_channels = None

    spec = {
        "model_type": key,
        "model_name": "TrashNetCNN" if key == "base" else MODEL_CLASSES[key].__name__,
        "num_classes": int(num_classes),
        "stages": [list(stage) for stage in stages],
        "channels": [stage[-1] for stage in stages],
        "conv_blocks": len(stages),
        "conv_layers": sum(len(stage) for stage in stages),
    }
    if base_channels is not None:
        spec["base_channels"] = base_channels
    return spec


def build_model(name: str, num_classes: int = 6):
    """按名称创建模型；只接受 Base/Deep/Wide。"""
    key = name.lower()
    if key not in MODEL_CLASSES:
        raise ValueError(f"未知模型 {name!r}，应为 {MODEL_NAMES} 之一")
    if key == "base":
        return MODEL_CLASSES[key](num_classes=num_classes, base_channels=32)
    return MODEL_CLASSES[key](num_classes=num_classes)


__all__ = [
    "BASE_STAGES",
    "DEEP_STAGES",
    "MODEL_CLASSES",
    "MODEL_NAMES",
    "WIDE_STAGES",
    "BaseCNN",
    "DeepCNN",
    "WideCNN",
    "build_model",
    "model_spec",
]
