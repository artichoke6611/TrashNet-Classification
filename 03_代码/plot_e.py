"""E：生成 Deep/Wide 结构图、训练曲线、逐层参数记录和性能对比图。"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator
import torch
from torch import nn

from models import MODEL_NAMES, build_model, model_spec
from model import trainable_parameter_count


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "05_报告" / "E_图表"
DEFAULT_EXPERIMENT_DIR = PROJECT_ROOT / "04_实验"
DEFAULT_COMPARISON_DIR = PROJECT_ROOT / "04_实验" / "comparison"
MODEL_TITLES = {"base": "BaseCNN", "deep": "DeepCNN", "wide": "WideCNN"}


def configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def stage_list(model: nn.Module) -> List[nn.Sequential]:
    """Base 用 blocks，Deep/Wide 用 stages，两者都按阶段池化一次。"""
    blocks = getattr(model, "stages", None)
    if blocks is None:
        blocks = getattr(model, "blocks")
    return list(blocks)


def stage_parameters(model: nn.Module) -> List[int]:
    return [
        sum(parameter.numel() for parameter in stage.parameters())
        for stage in stage_list(model)
    ]


def draw_architecture(model_name: str, output: Path) -> None:
    configure_chinese_font()
    model = build_model(model_name)
    model.eval()
    spec = model_spec(model_name)
    total_params = trainable_parameter_count(model)
    stages = stage_list(model)
    params_by_stage = stage_parameters(model)
    spatial = [64, 32, 16, 8]
    stage_channels = [stage[-1] for stage in spec["stages"]]

    steps: List[Tuple[str, str, str]] = [
        (
            "输入\n3×128×128",
            "RGB 图，等比缩放后补中灰边",
            "参数 0",
        )
    ]
    for index, (stage_spec, channels, side) in enumerate(
        zip(spec["stages"], stage_channels, spatial)
    ):
        in_channels = 3 if index == 0 else stage_channels[index - 1]
        chain_text = "→".join(
            [str(in_channels)] + [str(out_channels) for out_channels in stage_spec]
        )
        steps.append(
            (
                f"阶段 {index + 1}\n{channels}×{side}×{side}",
                f"{len(stage_spec)}×[Conv3×3+BN+ReLU]\n"
                f"{chain_text}，末尾 MaxPool2×2",
                f"参数 {params_by_stage[index]:,}",
            )
        )
    steps.append(
        (
            f"全局平均池化\n{stage_channels[-1]}×1×1",
            "每个通道取空间平均",
            "参数 0",
        )
    )
    classifier_params = sum(parameter.numel() for parameter in model.classifier.parameters())
    steps.append(
        (
            "分类头\n6 个原始输出",
            f"Linear({stage_channels[-1]}, 6)，推理时 softmax",
            f"参数 {classifier_params:,}",
        )
    )

    fig, ax = plt.subplots(figsize=(16.0, 4.9), dpi=180)
    ax.set_xlim(0, 15.8)
    ax.set_ylim(0, 4.9)
    ax.axis("off")
    width, height, gap = 1.88, 2.02, 0.32
    x0, y0 = 0.25, 1.12
    for index, (title, subtitle, params) in enumerate(steps):
        x = x0 + index * (width + gap)
        face = "#f7efe7" if index in (0, len(steps) - 1) else "#eef4f7"
        ax.add_patch(
            FancyBboxPatch(
                (x, y0),
                width,
                height,
                boxstyle="round,pad=0.04,rounding_size=0.08",
                facecolor=face,
                edgecolor="#355464",
                linewidth=1.3,
            )
        )
        ax.text(
            x + width / 2,
            y0 + height * 0.77,
            title,
            ha="center",
            va="center",
            fontsize=10.5,
            weight="bold",
        )
        ax.text(
            x + width / 2,
            y0 + height * 0.43,
            subtitle,
            ha="center",
            va="center",
            fontsize=6.8,
            color="#3d3d3d",
            linespacing=1.35,
        )
        ax.text(
            x + width / 2,
            y0 + height * 0.13,
            params,
            ha="center",
            va="center",
            fontsize=6.9,
            color="#8a3d2c",
        )
        if index < len(steps) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + width + 0.02, y0 + height / 2),
                    (x + width + gap - 0.02, y0 + height / 2),
                    arrowstyle="->",
                    mutation_scale=11,
                    linewidth=1.2,
                    color="#355464",
                )
            )
    conv_layers = spec["conv_layers"]
    ax.text(
        7.9,
        4.35,
        f"{MODEL_TITLES[model_name]}：{conv_layers} 次卷积 + 1 层线性分类，"
        f"可训练参数 {total_params:,}",
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
    )
    ax.text(
        7.9,
        0.43,
        "尺寸格式：通道数×高×宽；每组阶段末尾仅池化一次；"
        "参数为 Conv/BN/Linear 的可训练参数。",
        ha="center",
        va="center",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def read_history(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("history.csv 为空")
    return rows


def draw_curves(model_name: str, history_path: Path, output: Path) -> None:
    configure_chinese_font()
    rows = read_history(history_path)
    epochs = [int(row["epoch"]) for row in rows]
    train_loss = [float(row["train_loss"]) for row in rows]
    val_loss = [float(row["val_loss"]) for row in rows]
    train_acc = [float(row["train_accuracy"]) * 100 for row in rows]
    val_acc = [float(row["val_accuracy"]) * 100 for row in rows]
    best_indices = [index for index, row in enumerate(rows) if row["is_best"] == "1"]
    best_index = best_indices[-1]
    last_epoch = max(epochs)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
    axes[0].plot(epochs, train_loss, marker="o", markersize=3, label="训练损失")
    axes[0].plot(epochs, val_loss, marker="o", markersize=3, label="验证损失")
    axes[0].set_title("损失曲线")
    axes[0].set_xlabel("训练轮次")
    axes[0].set_ylabel("交叉熵损失")
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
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
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.suptitle(
        f"{MODEL_TITLES[model_name]} public_v1 训练与验证曲线（共 {last_epoch} 轮）",
        fontsize=13,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def module_output_shape(tensor: torch.Tensor) -> str:
    if tensor.ndim <= 1:
        return "×".join(str(size) for size in tensor.shape)
    return "×".join(str(size) for size in tensor.shape[1:])


def describe_operations(module: nn.Module) -> str:
    if isinstance(module, nn.Conv2d):
        return (
            f"Conv{module.kernel_size[0]}×{module.kernel_size[1]}"
            f"({module.in_channels}→{module.out_channels})"
        )
    if isinstance(module, nn.BatchNorm2d):
        return f"BatchNorm2d({module.num_features})"
    if isinstance(module, nn.MaxPool2d):
        return f"MaxPool{module.kernel_size} stride {module.stride}"
    if isinstance(module, nn.AdaptiveAvgPool2d):
        return f"AdaptiveAvgPool{module.output_size}"
    if isinstance(module, nn.Linear):
        return f"Linear({module.in_features}→{module.out_features})"
    return type(module).__name__


def stage_label(module_name: str) -> str:
    if module_name.startswith(("blocks.", "stages.")):
        return f"阶段 {int(module_name.split('.')[1]) + 1}"
    if module_name == "pool":
        return "全局平均池化"
    if module_name == "classifier":
        return "分类头"
    return "其他"


def collect_layer_records(model_name: str, model: nn.Module) -> List[Dict[str, object]]:
    selected = (
        nn.Conv2d,
        nn.BatchNorm2d,
        nn.MaxPool2d,
        nn.AdaptiveAvgPool2d,
        nn.Linear,
    )
    outputs: Dict[str, str] = {}
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, selected):
            def capture(_module, _inputs, output, name=name):
                if isinstance(output, torch.Tensor):
                    outputs[name] = module_output_shape(output)

            handles.append(module.register_forward_hook(capture))
    model.eval()
    try:
        with torch.inference_mode():
            model(torch.zeros(1, 3, 128, 128))
    finally:
        for handle in handles:
            handle.remove()

    records: List[Dict[str, object]] = []
    order = 0
    for name, module in model.named_modules():
        if not isinstance(module, selected):
            continue
        order += 1
        records.append(
            {
                "model": model_name,
                "stage": stage_label(name),
                "order": order,
                "module_name": name,
                "module_type": type(module).__name__,
                "operation": describe_operations(module),
                "output_shape": outputs.get(name, ""),
                "trainable_parameters": sum(
                    parameter.numel() for parameter in module.parameters(recurse=False)
                ),
                "buffer_elements": sum(
                    buffer.numel() for buffer in module.buffers(recurse=False)
                ),
            }
        )
    return records


def parameter_summary(model_name: str, model: nn.Module) -> Dict[str, object]:
    spec = model_spec(model_name)
    stages = stage_list(model)
    stage_shapes = []
    # 每个阶段最后一个 MaxPool2d 的输出高度/宽度即该阶段输出尺寸。
    for stage_index, stage in enumerate(stages):
        # 从阶段内最后一个 BN 推断通道数；池化不改变通道数。
        out_channels = None
        for child in stage.children():
            if isinstance(child, nn.BatchNorm2d):
                out_channels = child.num_features
        side = 128 // (2 ** (stage_index + 1))
        stage_shapes.append(f"{out_channels}×{side}×{side}")
    conv_params = sum(
        parameter.numel()
        for module in model.modules()
        if isinstance(module, nn.Conv2d)
        for parameter in module.parameters(recurse=False)
    )
    bn_params = sum(
        parameter.numel()
        for module in model.modules()
        if isinstance(module, nn.BatchNorm2d)
        for parameter in module.parameters(recurse=False)
    )
    linear_params = sum(
        parameter.numel()
        for module in model.modules()
        if isinstance(module, nn.Linear)
        for parameter in module.parameters(recurse=False)
    )
    return {
        "model": model_name,
        "conv_layers": spec["conv_layers"],
        "conv_blocks": spec["conv_blocks"],
        "stages": ";".join(
            "->".join(str(channel) for channel in stage) for stage in spec["stages"]
        ),
        "channels": list(spec["channels"]),
        "stage_output_shapes": ";".join(stage_shapes),
        "conv_parameters": conv_params,
        "batch_norm_parameters": bn_params,
        "linear_parameters": linear_params,
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "non_trainable_buffer_elements": sum(
            buffer.numel() for buffer in model.buffers()
        ),
    }


def write_parameter_records(
    output_dir: Path,
    models: Iterable[str],
) -> None:
    detail_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    for model_name in models:
        model = build_model(model_name)
        detail_rows.extend(collect_layer_records(model_name, model))
        summary_rows.append(parameter_summary(model_name, model))

    detail_path = output_dir / "parameter_details.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    summary_path = output_dir / "parameter_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"wrote {detail_path}")
    print(f"wrote {summary_path}")


def draw_comparison(comparison_dir: Path, output: Path) -> None:
    performance_path = comparison_dir / "performance.csv"
    metrics_path = comparison_dir / "public_v1_test_e_reference.csv"
    if not performance_path.is_file() or not metrics_path.is_file():
        print("skip comparison chart: performance.csv or public test metrics missing")
        return
    with performance_path.open(encoding="utf-8", newline="") as handle:
        performance = {row["model"]: row for row in csv.DictReader(handle)}
    with metrics_path.open(encoding="utf-8", newline="") as handle:
        metrics = {row["model"]: row for row in csv.DictReader(handle)}
    order = [name for name in MODEL_NAMES if name in performance and name in metrics]
    if not order:
        return
    configure_chinese_font()
    labels = [MODEL_TITLES[name] for name in order]
    colors = ["#6d8f9f", "#d19b57", "#a85d4a"][: len(order)]
    panels = [
        (
            "参数量（百万）",
            [int(performance[name]["trainable_parameters"]) / 1e6 for name in order],
            "{:.3f}",
        ),
        (
            "纯模型文件大小（MiB）",
            [float(performance[name]["file_size_mib"]) for name in order],
            "{:.2f}",
        ),
        (
            "单张平均耗时（ms）",
            [float(performance[name]["latency_ms_mean"]) for name in order],
            "{:.2f}",
        ),
        (
            "公开 test 准确率（%）",
            [float(metrics[name]["accuracy"]) * 100 for name in order],
            "{:.2f}",
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=180)
    for axis, (title, values, fmt) in zip(axes.flat, panels):
        bars = axis.bar(labels, values, color=colors)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.set_ylabel(title.split("（")[0])
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt.format(value),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        axis.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 1)
    fig.suptitle("Base / Deep / Wide 结构代价与公开 test 表现", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON_DIR)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.comparison_dir.mkdir(parents=True, exist_ok=True)
    write_parameter_records(args.comparison_dir, args.models)

    for model_name in args.models:
        structure_path = args.output_dir / f"{MODEL_TITLES[model_name]}结构.png"
        draw_architecture(model_name, structure_path)
        print(f"wrote {structure_path}")
        history_path = args.experiment_dir / model_name / "history.csv"
        if history_path.is_file():
            curve_path = args.output_dir / f"{MODEL_TITLES[model_name]}训练与验证曲线.png"
            draw_curves(model_name, history_path, curve_path)
            print(f"wrote {curve_path}")
        else:
            print(f"skip curve for {model_name}: {history_path} missing")

    if all((args.experiment_dir / name / "history.csv").is_file() for name in MODEL_NAMES):
        draw_validation_comparison(args.experiment_dir, args.output_dir)
    draw_comparison(args.comparison_dir, args.output_dir / "三模型性能对比.png")


def draw_validation_comparison(experiment_dir: Path, output_dir: Path) -> None:
    """三条验证准确率曲线放在同一图中，只在三份日志都存在时生成。"""
    configure_chinese_font()
    fig, axis = plt.subplots(figsize=(9.2, 4.8), dpi=180)
    for model_name, color in zip(MODEL_NAMES, ("#6d8f9f", "#d19b57", "#a85d4a")):
        rows = read_history(experiment_dir / model_name / "history.csv")
        epochs = [int(row["epoch"]) for row in rows]
        accuracy = [float(row["val_accuracy"]) * 100 for row in rows]
        axis.plot(epochs, accuracy, marker="o", markersize=3, label=MODEL_TITLES[model_name], color=color)
    axis.set_title("三种结构验证准确率对比（public_v1 val）")
    axis.set_xlabel("训练轮次")
    axis.set_ylabel("验证准确率（%）")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    path = output_dir / "三模型验证准确率对比.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
