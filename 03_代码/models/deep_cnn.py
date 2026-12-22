"""E 的 Deep 结构：4 个阶段、6 次卷积，阶段内不额外池化。"""
from __future__ import annotations

from ._stage_cnn import StageCNN


DEEP_STAGES = (
    (32,),
    (64, 64),
    (128, 128),
    (256,),
)


class DeepCNN(StageCNN):
    """通道 32；64→64；128→128；256，池化后尺寸 64/32/16/8。"""

    model_type = "deep"

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__(DEEP_STAGES, num_classes=num_classes, input_channels=3)
