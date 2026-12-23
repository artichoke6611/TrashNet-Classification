"""按阶段堆叠卷积的 CNN 基类，供 Deep 与 Wide 共用实现。

每个阶段包含一个或多个 ``Conv3x3 -> BatchNorm -> ReLU``，阶段末尾只做一次
2x2 最大池化。输入固定为 RGB 3x128x128，所有卷积使用步长 1、填充 1。
"""
from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import nn


def normalize_stages(stages: Sequence[Sequence[int]]) -> Tuple[Tuple[int, ...], ...]:
    """校验并固化阶段配置，每个阶段至少有一个输出通道数。"""
    if not stages:
        raise ValueError("stages 不能为空")
    normalized = []
    for stage in stages:
        channels = tuple(int(channel) for channel in stage)
        if not channels or any(channel < 1 for channel in channels):
            raise ValueError("每个阶段至少需要一个正整数输出通道数")
        normalized.append(channels)
    return tuple(normalized)


class StageCNN(nn.Module):
    """多阶段卷积网络，输出未归一化的六类得分。"""

    def __init__(
        self,
        stages: Sequence[Sequence[int]],
        *,
        num_classes: int = 6,
        input_channels: int = 3,
    ) -> None:
        super().__init__()
        if num_classes < 1 or input_channels < 1:
            raise ValueError("num_classes 和 input_channels 必须为正整数")

        self.stage_channels = normalize_stages(stages)
        self.num_classes = num_classes
        self.input_channels = input_channels
        # channels 取每个阶段最后一次卷积的输出通道，与 C 的 Base 命名保持一致。
        self.channels = tuple(stage[-1] for stage in self.stage_channels)
        self.conv_layers = sum(len(stage) for stage in self.stage_channels)

        blocks = []
        in_channels = input_channels
        for stage in self.stage_channels:
            layers = []
            for out_channels in stage:
                layers.extend(
                    [
                        nn.Conv2d(
                            in_channels,
                            out_channels,
                            kernel_size=3,
                            stride=1,
                            padding=1,
                            bias=False,
                        ),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True),
                    ]
                )
                in_channels = out_channels
            # 每个阶段恰好池化一次；Deep 新增的卷积不会额外缩小尺寸。
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            blocks.append(nn.Sequential(*layers))

        self.stages = nn.ModuleList(blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stage in self.stages:
            x = stage(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
