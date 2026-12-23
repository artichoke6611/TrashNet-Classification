"""E 的公开 test 参考复算（供 E.md 汇总表与性能分析使用）。

正式交付的 predictions.csv / summary.json 仍由 C 的 evaluate.py 统一生成；
本脚本只调用同一 data.py 与 predict.load_model，在同一 public_v1 test 上
复算 Base/Deep/Wide 的准确率与宏平均 F1，文件明确带 e_reference 后缀，
方便 C 和 A 核对，不冒用 C 的交付文件名。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from data import CLASSES, build_dataset
from predict import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "02_数据" / "正式版"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "04_实验"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "04_实验" / "comparison"
MANIFEST_PATH = PROJECT_ROOT / "02_数据" / "清单" / "public_v1.txt"
MODEL_NAMES = ("base", "deep", "wide")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前环境不可用")
    return device


def collect_predictions(
    model: torch.nn.Module,
    loader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    truths = []
    predictions = []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            truths.append(labels.numpy())
    return np.concatenate(truths), np.concatenate(predictions)


def metrics_for(
    model_name: str,
    checkpoint: Path,
    device: torch.device,
    data_root: Path,
    batch_size: int,
) -> Dict[str, Any]:
    model = load_model(checkpoint, device)
    dataset = build_dataset(data_root, "test", training=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    truths, predictions = collect_predictions(model, loader, device)
    labels = list(range(len(CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        truths, predictions, labels=labels, zero_division=0
    )
    macro_f1 = float(
        precision_recall_fscore_support(
            truths, predictions, labels=labels, average="macro", zero_division=0
        )[2]
    )
    correct = int((truths == predictions).sum())
    total = int(truths.size)
    return {
        "model": model_name,
        "split": "test",
        "dataset_version": "public_v1",
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": macro_f1,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(truths, predictions, labels=labels).tolist(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.batch_size < 1:
        raise ValueError("batch_size 必须为正整数")
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for model_name in args.models:
        checkpoint = args.checkpoint_dir / model_name / "model.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"缺少 {model_name} 权重：{checkpoint}")
        result = metrics_for(
            model_name, checkpoint, device, args.data_root, args.batch_size
        )
        results.append(result)
        print(
            f"{model_name:>4}  accuracy={result['correct']}/{result['total']}="
            f"{result['accuracy']:.6f}  macro_f1={result['macro_f1']:.6f}",
            flush=True,
        )

    csv_path = args.output_dir / "public_v1_test_e_reference.csv"
    fields = [
        "model",
        "split",
        "dataset_version",
        "correct",
        "total",
        "accuracy",
        "macro_f1",
        "checkpoint_sha256",
        "checkpoint",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    payload = {
        "note": (
            "E-side reference recomputation on public_v1 test; the official "
            "predictions.csv/summary.json remain C's deliverables."
        ),
        "manifest": "02_数据/清单/public_v1.txt",
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "device": str(device),
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "class_order": list(CLASSES),
        "models": results,
    }
    json_path = args.output_dir / "public_v1_test_e_reference.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
