"""加载 C 的权重并对一张 Pillow 图片给出六类得分。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from PIL import Image
import torch
from torch import nn

from data import (
    CLASSES,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    NUM_CHANNELS,
    build_transform,
)
from model import TrashNetCNN
from models import MODEL_NAMES, build_model


def _read_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("权重文件格式不正确：缺少 state_dict")
    if tuple(checkpoint.get("classes", ())) != CLASSES:
        raise ValueError("权重文件的类别顺序与当前 data.py 不一致")
    if tuple(checkpoint.get("image_size", ())) != IMAGE_SIZE:
        raise ValueError("权重文件的输入尺寸与当前 data.py 不一致")
    if checkpoint.get("num_channels") != NUM_CHANNELS:
        raise ValueError("权重文件的通道数与当前 data.py 不一致")
    if tuple(checkpoint.get("mean", ())) != IMAGE_MEAN or tuple(checkpoint.get("std", ())) != IMAGE_STD:
        raise ValueError("权重文件的标准化参数与当前 data.py 不一致")
    return checkpoint


def load_model(path: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """加载 checkpoint，校验类别和预处理契约，并返回 eval 模式的模型。"""
    checkpoint_path = Path(path)
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前环境不可用")
    checkpoint = _read_checkpoint(checkpoint_path, target_device)
    model_config = checkpoint.get("model_config", {})
    model_type = checkpoint.get("model_type") or model_config.get("model_type")
    if model_type is None:
        # 兼容 C 早期只写 model_name 的 baseline checkpoint。
        model_name = checkpoint.get("model_name", "TrashNetCNN")
        model_type = {
            "TrashNetCNN": "base",
            "BaseCNN": "base",
            "DeepCNN": "deep",
            "WideCNN": "wide",
        }.get(model_name, "base")
    if model_type not in MODEL_NAMES:
        raise ValueError(f"权重文件中的模型类型不受支持：{model_type!r}")
    num_classes = int(model_config.get("num_classes", len(CLASSES)))
    if model_type == "base":
        model = TrashNetCNN(
            num_classes=num_classes,
            base_channels=int(model_config.get("base_channels", 32)),
        )
    else:
        model = build_model(model_type, num_classes=num_classes)
        expected_stages = [list(stage) for stage in model.stage_channels]
        saved_stages = model_config.get("stages")
        if saved_stages is not None and saved_stages != expected_stages:
            raise ValueError("权重文件中的阶段通道配置与当前实现不一致")
    model.load_state_dict(checkpoint["state_dict"])
    model.to(target_device)
    model.eval()
    # 元数据附着在模型对象上，使 predict(model, image) 无需额外传配置。
    model.class_names = tuple(checkpoint["classes"])
    model.image_size = tuple(checkpoint["image_size"])
    model.preprocessing_version = checkpoint.get("preprocessing_version", "public_v1")
    model.manifest = checkpoint.get("manifest")
    model.manifest_sha256 = checkpoint.get("manifest_sha256")
    model.version = checkpoint.get("version")
    return model


def predict(model: nn.Module, image: Image.Image) -> Dict[str, Any]:
    """返回最高分英文类别和按固定类别顺序排列的六项概率。"""
    if not isinstance(image, Image.Image):
        raise TypeError("image 必须是 Pillow.Image")
    device = next(model.parameters()).device
    model.eval()
    tensor = build_transform(training=False)(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].detach().cpu().tolist()
    scores = {name: float(score) for name, score in zip(CLASSES, probabilities)}
    label = max(scores, key=scores.get)
    return {"label": label, "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model = load_model(args.checkpoint, args.device)
    with Image.open(args.image) as image:
        image.load()
        result = predict(model, image)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
