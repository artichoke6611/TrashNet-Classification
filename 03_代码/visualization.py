"""D｜实验结果可视化：混淆矩阵、准确率/F1对比、典型错误案例图。

    python visualization.py

读取 04_实验/evaluation/ 下的 predictions.csv、metrics.json 与
comparison/summary.csv、error_cases.csv，输出：
  04_实验/evaluation/<model>/confusion_matrix.png        公开测试集混淆矩阵
  04_实验/evaluation/<model>/confusion_matrix_real.png   实拍测试集混淆矩阵
  04_实验/evaluation/comparison/accuracy_comparison.png
  04_实验/evaluation/comparison/class_accuracy.png
  04_实验/evaluation/comparison/real_vs_public.png
  04_实验/evaluation/comparison/f1_comparison.png
  04_实验/evaluation/comparison/error_cases.png
  05_报告/D_图表/                                        报告用中文命名副本

缺失结果一律画"待测"占位，绝不把未测试的模型画成 0 分。
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
from data import CLASS_NAMES_ZH  # noqa: E402

EVAL_DIR = ROOT / "04_实验" / "evaluation"
COMPARISON_DIR = EVAL_DIR / "comparison"
REPORT_FIG_DIR = ROOT / "05_报告" / "D_图表"
DATA_ROOT = ROOT / "02_数据" / "正式版"
RAW_ROOT = ROOT / "02_数据" / "dataset-resized"
SPLIT_CSV = ROOT / "02_数据" / "清单" / "public_v1_split.csv"

MODEL_ORDER = ("baseline", "deep", "wide")
DISPLAY_NAME = {"baseline": "CNN-Base", "deep": "CNN-Deep", "wide": "CNN-Wide"}
COLORS = {"baseline": "#2E6FB7", "deep": "#E07A3F", "wide": "#2E9B72"}
CLASSES = list(CLASS_NAMES_ZH.keys())
LABELS_ZH = [CLASS_NAMES_ZH[c] for c in CLASSES]


def setup_font():
    for candidate in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                      "C:/Windows/Fonts/simsun.ttc"):
        if Path(candidate).is_file():
            font_manager.fontManager.addfont(candidate)
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=candidate).get_name()]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_csv(path: Path):
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pending_figure(title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=160)
    ax.axis("off")
    ax.text(0.5, 0.6, title, ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(0.5, 0.35, "该项结果待测，待相应模型权重或实拍验收到位后重新运行 visualization.py",
            ha="center", va="center", fontsize=10, color="#666666")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(matrix, title: str, out_path: Path, total: int):
    arr = np.asarray(matrix, dtype=int)
    fig, ax = plt.subplots(figsize=(7.4, 6.0), dpi=160)
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(LABELS_ZH, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(LABELS_ZH, fontsize=10)
    ax.set_xlabel("预测类别", fontsize=11)
    ax.set_ylabel("真实类别", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    threshold = int(arr.max()) / 2 if arr.size and arr.max() else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if arr[i, j] > threshold else "#222222")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"{title}\n（共 {total} 张；行=真实类别，列=预测类别）", fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def available_metrics(split: str):
    suffix = "" if split == "test" else "_real"
    return {m: load_json(EVAL_DIR / m / f"metrics{suffix}.json")
            for m in MODEL_ORDER if load_json(EVAL_DIR / m / f"metrics{suffix}.json")}


def plot_accuracy_comparison(pub: dict):
    out = COMPARISON_DIR / "accuracy_comparison.png"
    if not pub:
        pending_figure("三种模型公开测试准确率对比", out)
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    x = np.arange(len(MODEL_ORDER))
    vals = [pub[m]["accuracy"] * 100 if m in pub else None for m in MODEL_ORDER]
    bars = [ax.bar([i], [v], width=0.55, color=COLORS[m], label=DISPLAY_NAME[m])
            for i, (m, v) in enumerate(zip(MODEL_ORDER, vals)) if v is not None]
    for i, (m, v) in enumerate(zip(MODEL_ORDER, vals)):
        if v is None:
            ax.text(i, 5, "待测", ha="center", va="center", fontsize=11, color="#999999")
        else:
            ax.text(i, v + 1.2, f"{v:.2f}%", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAME[m] for m in MODEL_ORDER])
    ax.set_ylabel("公开测试集准确率 (%)")
    ax.set_ylim(0, max([v for v in vals if v is not None] + [60]) * 1.25)
    ax.set_title("三种模型公开测试集准确率对比（378 张）", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_class_accuracy(pub: dict):
    out = COMPARISON_DIR / "class_accuracy.png"
    if not pub:
        pending_figure("六类垃圾识别准确率柱状图", out)
        return
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=160)
    x = np.arange(len(CLASSES))
    width = 0.24
    for idx, model in enumerate(MODEL_ORDER):
        if model not in pub:
            continue
        acc = [pub[model]["per_class"][c]["accuracy"] * 100 for c in CLASSES]
        pos = x + (idx - (len(pub) - 1) / 2) * width
        bars = ax.bar(pos, acc, width, label=DISPLAY_NAME[model], color=COLORS[model])
        for bar, val in zip(bars, acc):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1, f"{val:.0f}",
                    ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS_ZH, fontsize=10)
    ax.set_ylabel("单类准确率 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("六类垃圾逐类识别准确率（公开测试集）", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_real_vs_public(pub: dict, real: dict):
    out = COMPARISON_DIR / "real_vs_public.png"
    if not pub and not real:
        pending_figure("公开测试与实拍测试准确率对比", out)
        return
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=160)
    x = np.arange(len(MODEL_ORDER))
    width = 0.34
    for shift, data, label, color in ((-width / 2, pub, "公开测试集", "#2E6FB7"),
                                      (width / 2, real, "实拍测试集", "#D9534F")):
        for i, model in enumerate(MODEL_ORDER):
            if model not in data:
                ax.text(i + shift, 4, "待测", ha="center", va="center", fontsize=9, color="#999999")
                continue
            val = data[model]["accuracy"] * 100
            bar = ax.bar([i + shift], [val], width, color=color, label=label if i == 0 else None)
            ax.text(i + shift, val + 1.2, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAME[m] for m in MODEL_ORDER])
    ax.set_ylabel("准确率 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("公开数据与真实场景准确率对比", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_f1_comparison(pub: dict, real: dict):
    out = COMPARISON_DIR / "f1_comparison.png"
    if not pub and not real:
        pending_figure("三种模型 F1 分数对比", out)
        return
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=160)
    x = np.arange(len(MODEL_ORDER))
    width = 0.34
    for shift, data, label, color in ((-width / 2, pub, "公开集宏平均 F1", "#2E9B72"),
                                      (width / 2, real, "实拍集宏平均 F1", "#E6A23C")):
        for i, model in enumerate(MODEL_ORDER):
            if model not in data:
                ax.text(i + shift, 0.04, "待测", ha="center", va="center", fontsize=9, color="#999999")
                continue
            val = data[model]["macro_f1"]
            ax.bar([i + shift], [val], width, color=color, label=label if i == 0 else None)
            ax.text(i + shift, val + 0.015, f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAME[m] for m in MODEL_ORDER])
    ax.set_ylabel("宏平均 F1")
    ax.set_ylim(0, 1.12)
    ax.set_title("三种模型宏平均 F1 分数对比", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def resolve_image(rel: str) -> Path | None:
    candidates = [DATA_ROOT / rel, RAW_ROOT / rel]
    if SPLIT_CSV.is_file() and "/" in rel:
        # 逐张结果中的相对路径是 test/<class>/<file>，映射回原图路径
        filename = Path(rel).name
        cls = Path(rel).parent.name
        candidates.append(RAW_ROOT / cls / filename)
    for path in candidates:
        if path.is_file():
            return path
    return None


def plot_error_cases(cases: list[dict]):
    out = COMPARISON_DIR / "error_cases.png"
    picks = [c for c in cases if "典型混淆" in c["case_type"]][:4]
    picks += [c for c in cases if "全部错误" in c["case_type"]][:3]
    picks += [c for c in cases if "Base错_Deep对" in c["case_type"] or
              "Base错_Wide对" in c["case_type"]][:2]
    picks += [c for c in cases if "全部正确" in c["case_type"]][:2]
    seen, selected = set(), []
    for c in picks:
        if c["path"] not in seen:
            selected.append(c)
            seen.add(c["path"])
    selected = selected[:8]
    if not selected:
        pending_figure("典型错误案例展示", out)
        return
    cols, rows = 4, (len(selected) + 3) // 4
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.3 * rows), dpi=150)
    fig.subplots_adjust(hspace=0.65, wspace=0.18)
    axes = np.atleast_1d(axes).ravel()
    for ax, case in zip(axes, selected):
        path = resolve_image(case["path"])
        if path is None:
            ax.axis("off")
            continue
        with Image.open(path) as img:
            ax.imshow(img.convert("RGB"))
        parts = [f"真实：{case['truth_zh']}"]
        for m in MODEL_ORDER:
            pred = case.get(f"{m}_pred", "待测")
            ok = case.get(f"{m}_correct", "待测")
            mark = "对" if str(ok) == "1" else ("错" if str(ok) == "0" else "·")
            parts.append(f"{DISPLAY_NAME[m].replace('CNN-', '')}:{CLASS_NAMES_ZH.get(pred, pred)}{mark}")
        ax.set_title("\n".join(parts), fontsize=9)
        ax.axis("off")
    for ax in axes[len(selected):]:
        ax.axis("off")
    fig.suptitle("典型识别案例展示（对=正确，错=错误）", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.01,
             "逐图结果来自 C 的 baseline 权重；Deep/Wide 逐图预测待 E 的 .pt 权重共享后自动补全，"
             "三模型总体指标与混淆矩阵已完成",
             ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out)
    plt.close(fig)


def copy_to_report():
    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        COMPARISON_DIR / "accuracy_comparison.png": "01_三种模型准确率对比.png",
        COMPARISON_DIR / "class_accuracy.png": "02_六类垃圾识别准确率.png",
        COMPARISON_DIR / "real_vs_public.png": "03_公开与实拍准确率对比.png",
        COMPARISON_DIR / "f1_comparison.png": "04_三种模型F1分数对比.png",
        COMPARISON_DIR / "error_cases.png": "05_典型错误案例展示.png",
    }
    for idx, model in enumerate(MODEL_ORDER, 1):
        for suffix, tag in (("", "公开测试"), ("_real", "实拍测试")):
            src = EVAL_DIR / model / f"confusion_matrix{suffix}.png"
            if src.is_file():
                mapping[src] = f"混淆矩阵_{DISPLAY_NAME[model]}_{tag}.png"
    for src, name in mapping.items():
        if src.is_file():
            shutil.copyfile(src, REPORT_FIG_DIR / name)


def main():
    setup_font()
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    pub, real = available_metrics("test"), available_metrics("real_test")
    for model in MODEL_ORDER:
        for split, metrics, suffix in (("测试", pub.get(model), ""),
                                       ("实拍", real.get(model), "_real")):
            if metrics is None:
                continue
            out = EVAL_DIR / model / f"confusion_matrix{suffix}.png"
            plot_confusion(metrics["confusion_matrix"],
                           f"{DISPLAY_NAME[model]} 混淆矩阵（{split}）",
                           out, metrics["total"])
    plot_accuracy_comparison(pub)
    plot_class_accuracy(pub)
    plot_real_vs_public(pub, real)
    plot_f1_comparison(pub, real)
    plot_error_cases(read_csv(COMPARISON_DIR / "error_cases.csv"))
    copy_to_report()
    print(f"可视化完成，输出目录：{COMPARISON_DIR} 与 {REPORT_FIG_DIR}")


if __name__ == "__main__":
    main()
