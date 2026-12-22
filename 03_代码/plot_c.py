"""为 C 的报告生成四层 CNN 结构图与 train/val 训练曲线。"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from model import TrashNetCNN, trainable_parameter_count


def configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def draw_architecture(output: Path) -> None:
    configure_chinese_font()
    model = TrashNetCNN()
    total_params = trainable_parameter_count(model)
    steps = [
        ("输入\n3×128×128", "RGB 图，等比缩放后补中灰边"),
        ("第 1 组\n32×64×64", "Conv3×3 + BN + ReLU + MaxPool"),
        ("第 2 组\n64×32×32", "Conv3×3 + BN + ReLU + MaxPool"),
        ("第 3 组\n128×16×16", "Conv3×3 + BN + ReLU + MaxPool"),
        ("第 4 组\n256×8×8", "Conv3×3 + BN + ReLU + MaxPool"),
        ("全局平均池化\n256×1×1", "Flatten 后为 256 维"),
        ("分类头\n6 个原始输出", "Linear(256, 6)，推理时做 softmax"),
    ]
    fig, ax = plt.subplots(figsize=(15.8, 4.2), dpi=180)
    ax.set_xlim(0, 15.65)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    width, height = 1.88, 1.55
    gap = 0.32
    x0 = 0.25
    y0 = 1.35
    for index, (title, subtitle) in enumerate(steps):
        x = x0 + index * (width + gap)
        box = FancyBboxPatch(
            (x, y0),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="#eef4f7" if index not in (0, len(steps) - 1) else "#f7efe7",
            edgecolor="#355464",
            linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(x + width / 2, y0 + height * 0.64, title, ha="center", va="center", fontsize=10.5, weight="bold")
        ax.text(x + width / 2, y0 + height * 0.25, subtitle, ha="center", va="center", fontsize=7.3, color="#3d3d3d")
        if index < len(steps) - 1:
            arrow = FancyArrowPatch(
                (x + width + 0.02, y0 + height / 2),
                (x + width + gap - 0.02, y0 + height / 2),
                arrowstyle="->",
                mutation_scale=11,
                linewidth=1.2,
                color="#355464",
            )
            ax.add_patch(arrow)
    ax.text(
        7.5,
        3.75,
        f"TrashNetCNN：4 组 Conv-BN-ReLU-MaxPool，可训练参数 {total_params:,}",
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
    )
    ax.text(
        7.5,
        0.55,
        "尺寸格式：通道数×高×宽；验证与推理关闭随机旋转和亮度扰动。",
        ha="center",
        va="center",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def read_history(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("history.csv 为空")
    return rows


def draw_curves(history_path: Path, output: Path) -> None:
    configure_chinese_font()
    rows = read_history(history_path)
    epochs = [int(row["epoch"]) for row in rows]
    train_loss = [float(row["train_loss"]) for row in rows]
    val_loss = [float(row["val_loss"]) for row in rows]
    train_acc = [float(row["train_accuracy"]) * 100 for row in rows]
    val_acc = [float(row["val_accuracy"]) * 100 for row in rows]
    best_indices = [i for i, row in enumerate(rows) if row["is_best"] == "1"]
    best_index = best_indices[-1]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
    axes[0].plot(epochs, train_loss, marker="o", markersize=3, label="训练损失")
    axes[0].plot(epochs, val_loss, marker="o", markersize=3, label="验证损失")
    axes[0].set_title("损失曲线")
    axes[0].set_xlabel("训练轮次")
    axes[0].set_ylabel("交叉熵损失")
    axes[0].set_xticks([1, 5, 10, 15, 20])
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", markersize=3, label="训练准确率")
    axes[1].plot(epochs, val_acc, marker="o", markersize=3, label="验证准确率")
    axes[1].scatter(
        [epochs[best_index]],
        [val_acc[best_index]],
        s=55,
        color="#c84a3a",
        zorder=4,
        label=f"最佳验证轮（第 {epochs[best_index]} 轮）",
    )
    axes[1].set_title("准确率曲线")
    axes[1].set_xlabel("训练轮次")
    axes[1].set_ylabel("准确率（%）")
    axes[1].set_xticks([1, 5, 10, 15, 20])
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.suptitle("TrashNetCNN public_v1 训练与验证曲线", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--curves-name", default="训练与验证曲线.png")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    draw_architecture(args.output_dir / "模型结构与尺寸.png")
    draw_curves(args.history, args.output_dir / args.curves_name)
    print(args.output_dir / "模型结构与尺寸.png")
    print(args.output_dir / args.curves_name)


if __name__ == "__main__":
    main()
