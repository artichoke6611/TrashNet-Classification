"""E 的 Wide 结构：4 个阶段、每阶段 1 次卷积，通道数整体加倍。"""
from __future__ import annotations

from ._stage_cnn import StageCNN


WIDE_STAGES = (
    (64,),
    (128,),
    (256,),
    (512,),
)


class WideCNN(StageCNN):
    """通道 64/128/256/512，池化后尺寸 64/32/16/8。"""

    model_type = "wide"

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__(WIDE_STAGES, num_classes=num_classes, input_channels=3)
