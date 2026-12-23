"""在 public_v1 的 train/val 上训练 Base、Deep、Wide 自建 CNN。

不会读取 test；最终公开考试由 D 的 evaluate.py 执行。
``--model base|deep|wide`` 为三模型统一实验入口；不传 ``--model`` 时保留
C 原来的 ``--version baseline|improved`` 兼容行为。
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
from PIL import __version__ as pillow_version
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision

from data import (
    CLASSES,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    NUM_CHANNELS,
    PAD_COLOR,
    ROTATION_DEGREES,
    BRIGHTNESS_RANGE,
    build_dataset,
)
from model import TrashNetCNN, trainable_parameter_count
from models import MODEL_NAMES, build_model, model_spec


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "02_数据" / "清单" / "public_v1.txt"
MANIFEST_RELATIVE = "02_数据/清单/public_v1.txt"
HISTORY_FIELDS = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "train_correct",
    "train_total",
    "val_loss",
    "val_accuracy",
    "val_correct",
    "val_total",
    "seconds",
    "is_best",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_commit() -> str | None:
    # 成员约定在获得允许前不执行任何 Git 命令；需要时可显式关闭。
    if os.environ.get("TRASHNET_DISABLE_GIT") == "1":
        return None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def stratified_subset(dataset: Dataset, per_class: int) -> Subset:
    """每类取排序后的前 per_class 张，仅用于隔离的 smoke 试跑。"""
    if per_class < 1:
        raise ValueError("per_class 必须为正整数")
    targets = getattr(dataset, "targets", None)
    if targets is None:
        raise ValueError("Dataset 缺少 targets，无法构造分层小样")
    indices = []
    for class_id in range(len(CLASSES)):
        class_indices = [i for i, target in enumerate(targets) if target == class_id]
        if not class_indices:
            raise ValueError(f"类别 {CLASSES[class_id]} 没有图片")
        indices.extend(class_indices[:per_class])
    return Subset(dataset, indices)


def make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
    generator: torch.Generator | None = None,
) -> DataLoader:
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )


def run_epoch(
    model: nn.Module,
    loader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    channels_last: bool = False,
) -> Tuple[float, int, int]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=pin_memory_for(device))
            labels = labels.to(device, non_blocking=pin_memory_for(device))
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += batch_size
    if total == 0:
        raise RuntimeError("DataLoader 未返回任何样本")
    return total_loss / total, correct, total


def pin_memory_for(device: torch.device) -> bool:
    return device.type == "cuda"


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前环境不可用")
    return device


def prepare_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"输出目录已有内容，拒绝覆盖：{path}")
    path.mkdir(parents=True, exist_ok=True)


def get_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def write_history(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_artifacts(
    output_dir: Path,
    *,
    experiment: str,
    spec: dict,
    model_type: str,
    best_state: dict,
    best_epoch: int,
    best_accuracy: float,
    best_loss: float,
    config: dict,
    manifest_sha256: str,
) -> None:
    """保存当前最佳权重和配置；每轮刷新，切换/中断后仍可拿到可用模型。"""
    config["result"] = {
        "best_epoch": best_epoch,
        "best_val_accuracy": best_accuracy,
        "best_val_loss": best_loss,
        "history": "history.csv",
        "checkpoint": "model.pt",
    }
    checkpoint = {
        "format_version": 1,
        "version": experiment,
        "model_name": spec["model_name"],
        "model_type": model_type,
        "model_config": {
            "num_classes": len(CLASSES),
            "model_type": model_type,
            "stages": spec["stages"],
            "conv_layers": spec["conv_layers"],
            **({"base_channels": 32} if model_type == "base" else {}),
        },
        "state_dict": best_state,
        "classes": list(CLASSES),
        "image_size": list(IMAGE_SIZE),
        "num_channels": NUM_CHANNELS,
        "mean": list(IMAGE_MEAN),
        "std": list(IMAGE_STD),
        "preprocessing_version": "public_v1",
        "manifest": MANIFEST_RELATIVE,
        "manifest_sha256": manifest_sha256,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_accuracy,
        "best_val_loss": best_loss,
        "config": config,
    }
    torch.save(checkpoint, output_dir / "model.pt")
    (output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("baseline", "improved"), default="baseline")
    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default=None,
        help="统一三模型入口；省略时沿用 --version baseline|improved",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="默认 smoke=1；--model 模式正式 30，旧 --version 模式正式 20",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "02_数据" / "正式版")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "04_实验")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="使用 channels_last 内存格式以提升卷积吞吐；三模型须统一",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从输出目录的 resume.pt 继续上次未完成的轮次",
    )
    parser.add_argument("--smoke", action="store_true", help="每类8张训练、4张验证，仅跑1轮")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    unified = args.model is not None
    experiment = args.model if unified else args.version
    model_type = args.model if unified else "base"
    if args.epochs is not None:
        epochs = args.epochs
    elif args.smoke:
        epochs = 1
    else:
        epochs = 30 if unified else 20
    if epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.num_workers < 0:
        raise ValueError("epochs、batch_size、lr、num_workers 参数不合法")
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"缺少公开版清单：{MANIFEST_PATH}")

    seed_everything(args.seed)
    device = resolve_device(args.device)
    if args.smoke:
        output_dir = args.output_root / (f"smoke_{experiment}" if unified else "smoke")
    else:
        output_dir = args.output_root / experiment
    if args.resume:
        if not output_dir.is_dir():
            raise FileNotFoundError(f"续跑目录不存在：{output_dir}")
    else:
        prepare_output_dir(output_dir)

    train_dataset = build_dataset(args.data_root, "train")
    val_dataset = build_dataset(args.data_root, "val")
    full_counts = {
        "train": len(train_dataset),
        "val": len(val_dataset),
        "train_by_class": dict(train_dataset.class_counts),
        "val_by_class": dict(val_dataset.class_counts),
    }
    if args.smoke:
        train_dataset = stratified_subset(train_dataset, per_class=8)
        val_dataset = stratified_subset(val_dataset, per_class=4)

    pin_memory = device.type == "cuda"
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    val_generator = torch.Generator()
    val_generator.manual_seed(args.seed)
    train_loader = make_loader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        generator=train_generator,
    )
    val_loader = make_loader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        generator=val_generator,
    )

    spec = model_spec(model_type, num_classes=len(CLASSES))
    if unified:
        model = build_model(model_type, num_classes=len(CLASSES)).to(device)
    else:
        model = TrashNetCNN(num_classes=len(CLASSES), base_channels=32).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    manifest_sha256 = sha256_file(MANIFEST_PATH)

    config = {
        "version": experiment,
        "model_type": model_type,
        "smoke": args.smoke,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "seed": args.seed,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "num_workers": args.num_workers,
        "channels_last": bool(args.channels_last),
        "model": {
            "name": spec["model_name"],
            "type": model_type,
            "conv_blocks": spec["conv_blocks"],
            "conv_layers": spec["conv_layers"],
            "channels": spec["channels"],
            "stages": spec["stages"],
            "trainable_parameters": trainable_parameter_count(model),
        },
        "data": {
            "root": str(args.data_root),
            "version": "public_v1",
            "manifest": MANIFEST_RELATIVE,
            "manifest_sha256": manifest_sha256,
            "full_counts": full_counts,
            "used_train": len(train_dataset),
            "used_val": len(val_dataset),
            "read_test": False,
        },
        "preprocessing": {
            "version": "public_v1",
            "input_shape": [NUM_CHANNELS, *IMAGE_SIZE],
            "mean": list(IMAGE_MEAN),
            "std": list(IMAGE_STD),
            "pad_rgb": list(PAD_COLOR),
            "train_rotation_degrees": [-ROTATION_DEGREES, ROTATION_DEGREES],
            "train_brightness_factor": list(BRIGHTNESS_RANGE),
        },
        "versions": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "Pillow": str(pillow_version),
            "numpy": str(np.__version__),
        },
        "code_commit": code_commit(),
    }

    signature = {
        "experiment": experiment,
        "model_type": model_type,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "smoke": args.smoke,
        "channels_last": bool(args.channels_last),
        "num_workers": args.num_workers,
        "device": str(device),
        "data_root": str(args.data_root),
        "manifest_sha256": manifest_sha256,
    }
    history_path = output_dir / "history.csv"
    resume_path = output_dir / "resume.pt"
    best_accuracy = -1.0
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    history_rows: list[dict] = []
    start_epoch = 1

    if args.resume:
        if not resume_path.is_file():
            raise FileNotFoundError(f"缺少续跑状态：{resume_path}")
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if state.get("signature") != signature:
            raise ValueError("resume.pt 的训练配置或数据与本次命令不一致，拒绝续跑")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best_accuracy = float(state["best_accuracy"])
        best_loss = float(state["best_loss"])
        best_epoch = int(state["best_epoch"])
        best_state = state["best_state"]
        history_rows = list(state["history"])
        start_epoch = int(state["epoch"]) + 1
        train_generator.set_state(state["train_generator"])
        set_rng_state(state["rng"])
        write_history(history_path, history_rows)
        print(f"resume from epoch {state['epoch']} ({len(history_rows)} rows)", flush=True)
    else:
        write_history(history_path, [])

    print(
        f"train={len(train_dataset)} val={len(val_dataset)} epochs={epochs} "
        f"batch={args.batch_size} device={device} "
        f"channels_last={args.channels_last} start_epoch={start_epoch}",
        flush=True,
    )

    with history_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        for epoch in range(start_epoch, epochs + 1):
            started = time.perf_counter()
            train_loss, train_correct, train_total = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer,
                channels_last=args.channels_last,
            )
            val_loss, val_correct, val_total = run_epoch(
                model,
                val_loader,
                criterion,
                device,
                channels_last=args.channels_last,
            )
            elapsed = time.perf_counter() - started
            train_accuracy = train_correct / train_total
            val_accuracy = val_correct / val_total
            is_best = val_accuracy > best_accuracy
            if is_best:
                best_accuracy = val_accuracy
                best_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

            row = {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "train_accuracy": f"{train_accuracy:.6f}",
                "train_correct": train_correct,
                "train_total": train_total,
                "val_loss": f"{val_loss:.6f}",
                "val_accuracy": f"{val_accuracy:.6f}",
                "val_correct": val_correct,
                "val_total": val_total,
                "seconds": f"{elapsed:.3f}",
                "is_best": int(is_best),
            }
            history_rows.append(row)
            writer.writerow(row)
            handle.flush()
            print(
                f"epoch {epoch:02d}/{epochs:02d} train_loss={train_loss:.4f} "
                f"train_acc={train_accuracy:.4f} val_loss={val_loss:.4f} "
                f"val_acc={val_accuracy:.4f} best={is_best} time={elapsed:.1f}s",
                flush=True,
            )
            if is_best:
                write_artifacts(
                    output_dir,
                    experiment=experiment,
                    spec=spec,
                    model_type=model_type,
                    best_state=best_state,
                    best_epoch=best_epoch,
                    best_accuracy=best_accuracy,
                    best_loss=best_loss,
                    config=config,
                    manifest_sha256=manifest_sha256,
                )
            torch.save(
                {
                    "signature": signature,
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_accuracy": best_accuracy,
                    "best_loss": best_loss,
                    "best_epoch": best_epoch,
                    "best_state": best_state,
                    "history": history_rows,
                    "rng": get_rng_state(),
                    "train_generator": train_generator.get_state(),
                },
                resume_path,
            )

    if best_state is None:
        raise RuntimeError("训练结束但没有可保存的最佳权重")
    write_artifacts(
        output_dir,
        experiment=experiment,
        spec=spec,
        model_type=model_type,
        best_state=best_state,
        best_epoch=best_epoch,
        best_accuracy=best_accuracy,
        best_loss=best_loss,
        config=config,
        manifest_sha256=manifest_sha256,
    )
    if resume_path.exists():
        resume_path.unlink()
    print(
        f"best_epoch={best_epoch} best_val_accuracy={best_accuracy:.6f} output={output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
