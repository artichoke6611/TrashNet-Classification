"""E：同机、同设备、同精度测试 Base/Deep/Wide 的单张推理耗时。

计时范围只有模型前向计算：图片读取、预处理、网页显示都在计时之外；
输入张量在计时前已放到目标设备。默认先预热 10 次，再逐个计时 100 次，
取算术平均。CUDA 设备在每次计时的开始与结束都等待计算完成。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
import torch
import torchvision

from data import IMAGE_SIZE, build_dataset, build_transform
from predict import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "02_数据" / "正式版"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "04_实验"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "04_实验" / "comparison"
MODEL_NAMES = ("base", "deep", "wide")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cpu_name() -> str:
    """Windows 下读取处理器型号；其他平台退回 platform.processor()。"""
    try:
        if platform.system() == "Windows":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if platform.system() == "Linux" and Path("/proc/cpuinfo").is_file():
            for line in Path("/proc/cpuinfo").read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment_info(device: torch.device) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": cpu_name(),
        "logical_cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "cuda_build_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_type": device.type,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else cpu_name()
        ),
        "dtype": "float32",
        "seed": 42,
    }
    if device.type == "cuda":
        info["gpu_capability"] = list(torch.cuda.get_device_capability(device))
        info["cuda_available"] = True
    else:
        info["cuda_available"] = False
    return info


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前环境不可用")
    return device


def load_input_tensor(
    image_path: Path | None, data_root: Path
) -> tuple[torch.Tensor, str]:
    """在计时前生成与网页/测试相同的 1x3x128x128 确定性输入。"""
    if image_path is None:
        # 用验证集第一张图，避免为了计时读取公开 test。
        dataset = build_dataset(data_root, "val", training=False)
        image_path = Path(dataset.samples[0][0])
    with Image.open(image_path) as image:
        image.load()
        tensor = build_transform(training=False)(image).unsqueeze(0)
    if tuple(tensor.shape) != (1, 3, IMAGE_SIZE[1], IMAGE_SIZE[0]):
        raise RuntimeError(f"输入张量尺寸异常：{tuple(tensor.shape)}")
    if tensor.dtype != torch.float32:
        raise RuntimeError(f"输入张量精度异常：{tensor.dtype}")
    return tensor.contiguous(), str(image_path)


def benchmark_one(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device,
    *,
    warmup: int,
    iterations: int,
) -> List[float]:
    """返回每次前向的毫秒耗时；CUDA 每张计时前后都同步。"""
    model.eval()
    synchronize = device.type == "cuda"
    with torch.inference_mode():
        for _ in range(warmup):
            if synchronize:
                torch.cuda.synchronize(device)
            model(input_tensor)
        if synchronize:
            torch.cuda.synchronize(device)

        times_ms: List[float] = []
        for _ in range(iterations):
            if synchronize:
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            model(input_tensor)
            if synchronize:
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - started) * 1000.0)
    return times_ms


def describe_latency(times_ms: List[float]) -> Dict[str, float]:
    if not times_ms:
        raise ValueError("没有计时样本")
    return {
        "mean": statistics.fmean(times_ms),
        "std": statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0,
        "min": min(times_ms),
        "median": statistics.median(times_ms),
        "max": max(times_ms),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="可选：固定 CPU 线程数，三模型在同一进程内共用",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.warmup < 0 or args.iterations < 1:
        raise ValueError("warmup 必须非负，iterations 至少为 1")
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("threads 必须为正整数")
        torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    device = resolve_device(args.device)
    input_tensor, image_path = load_input_tensor(args.image, args.data_root)
    input_tensor = input_tensor.to(device)
    env = environment_info(device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}
    for model_name in args.models:
        checkpoint = args.checkpoint_dir / model_name / "model.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"缺少 {model_name} 权重：{checkpoint}")
        model = load_model(checkpoint, device)
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        times = benchmark_one(
            model,
            input_tensor,
            device,
            warmup=args.warmup,
            iterations=args.iterations,
        )
        latency = describe_latency(times)
        file_size = checkpoint.stat().st_size
        row = {
            "model": model_name,
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
            "file_size_bytes": file_size,
            "file_size_mib": file_size / (1024 * 1024),
            "latency_ms_mean": latency["mean"],
            "latency_ms_std": latency["std"],
            "latency_ms_min": latency["min"],
            "latency_ms_median": latency["median"],
            "latency_ms_max": latency["max"],
            "warmup": args.warmup,
            "iterations": args.iterations,
            "device": env["device"],
            "device_name": env["device_name"],
            "dtype": env["dtype"],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "input_path": image_path,
            "torch_version": env["torch_version"],
            "python_version": env["python_version"],
            "platform": env["platform"],
        }
        rows.append(row)
        details[model_name] = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": row["checkpoint_sha256"],
            "file_size_bytes": file_size,
            "file_size_mib": row["file_size_mib"],
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
            "timings_ms": times,
            "latency_ms": latency,
        }
        print(
            f"{model_name:>4}  params={trainable_parameters:,}  "
            f"size={row['file_size_mib']:.3f} MiB  "
            f"latency={latency['mean']:.3f} ms "
            f"(std {latency['std']:.3f}, {args.iterations} runs)",
            flush=True,
        )

    csv_path = args.output_dir / "performance.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    result = {
        "method": {
            "timed_scope": "single-image model forward only",
            "excluded": [
                "image file reading",
                "preprocessing",
                "web display",
                "softmax/argmax/postprocessing",
            ],
            "batch_size": 1,
            "input_shape": [1, 3, IMAGE_SIZE[1], IMAGE_SIZE[0]],
            "warmup": args.warmup,
            "iterations": args.iterations,
            "aggregation": "arithmetic mean of per-image wall time",
            "cuda_synchronize": "before and after every timed forward when device is cuda",
            "same_input_for_all_models": True,
        },
        "environment": env,
        "input_image": image_path,
        "models": details,
    }
    json_path = args.output_dir / "performance.json"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
