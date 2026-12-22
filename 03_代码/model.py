"""TrashNet 自建四层卷积网络。

输入固定为 3x128x128，输出六类原始 logits；softmax 仅在推理时使用。
"""
import torch
from torch import nn


class TrashNetCNN(nn.Module):
    """四组 Conv-BN-ReLU-MaxPool，后接全局平均池化与线性分类头。"""

    def __init__(self, num_classes: int = 6, base_channels: int = 32):
        super().__init__()
        if num_classes < 1 or base_channels < 1:
            raise ValueError("num_classes 和 base_channels 必须为正整数")

        channels = [base_channels * (2 ** i) for i in range(4)]
        self.channels = tuple(channels)

        def block(in_channels: int, out_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            )

        self.blocks = nn.ModuleList([
            block(3, channels[0]),
            block(channels[0], channels[1]),
            block(channels[1], channels[2]),
            block(channels[2], channels[3]),
        ])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(channels[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
