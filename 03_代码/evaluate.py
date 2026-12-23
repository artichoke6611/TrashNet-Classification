"""D｜统一模型测试程序：按模型逐张识别、比对真值、统计指标并保存结果。

在 03_代码 目录运行（项目根目录也可运行）：
    python evaluate.py --model baseline
    python evaluate.py --model deep
    python evaluate.py --model wide
    python evaluate.py --all              # 三个模型 + 两套测试集（已到位的部分）

输出（UTF-8）：
    04_实验/evaluation/<model>/predictions.csv      公开测试集逐张结果
    04_实验/evaluation/<model>/metrics.json         准确率/P/R/F1/宏平均F1/混淆矩阵
    04_实验/evaluation/<model>/predictions_real.csv 实拍测试集逐张结果（如有）
    04_实验/evaluation/<model>/metrics_real.json    实拍指标（如有）
    04_实验/evaluation/comparison/summary.csv       三模型汇总（准确率下降幅度）
    04_实验/evaluation/comparison/error_cases.csv   典型错误案例

未到位的权重或实拍图片一律标"待测"，不填零分、不伪造结果。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data import (  # noqa: E402
    CLASSES, CLASS_NAMES_ZH, IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD,
    IMAGE_SUFFIXES, NUM_CHANNELS, build_transform,
)

EVAL_DIR = ROOT / "04_实验" / "evaluation"
COMPARISON_DIR = EVAL_DIR / "comparison"
E_COMPARISON_DIR = ROOT / "04_实验" / "comparison"
E_REFERENCE_JSON = E_COMPARISON_DIR / "public_v1_test_e_reference.json"
MANIFEST_PATH = ROOT / "02_数据" / "清单" / "public_v1.txt"
DEFAULT_DATA_ROOT = ROOT / "02_数据" / "正式版"

ALIASES = {
    "baseline": "baseline", "base": "baseline", "cnn-base": "baseline",
    "deep": "deep", "cnn-deep": "deep",
    "wide": "wide", "cnn-wide": "wide",
}
MODEL_ORDER = ("baseline", "deep", "wide")
SPLIT_ORDER = ("test", "real_test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return "unknown"


def checkpoint_for(model: str, override: Path | None = None) -> Path | None:
    if override is not None:
        return override if override.is_file() else None
    candidates = {
        # E 的 base 与 deep/wide 在同设备、同轮数下训练，三模型对比优先使用它；
        # 没有时退回 C 的 baseline 权重（训练条件不同，报告中单独说明）。
        "baseline": [ROOT / "04_实验" / "base" / "model.pt",
                     ROOT / "04_实验" / "baseline" / "model.pt"],
        "deep": [ROOT / "04_实验" / "deep" / "model.pt"],
        "wide": [ROOT / "04_实验" / "wide" / "model.pt"],
    }[model]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_any_model(path: Path, device: torch.device) -> torch.nn.Module:
    """统一加载 C/E 的三种 checkpoint，并校验类别/尺寸/标准化契约。"""
    from predict import load_model
    return load_model(path, device)


def import_e_reference(force: bool = False) -> dict:
    """把 E 的同条件三模型公开测试复算结果转成 D 的 metrics.json 格式。

    E 的 .pt 权重按约定不入 Git；这份参考结果包含逐类 P/R/F1 与混淆矩阵，
    可支撑 D 的三模型公开集汇总、混淆矩阵与对比图。每条记录都带 source 与
    checkpoint_sha256 字段，便于核对来源，不冒充 D 的逐图预测。
    """
    if not E_REFERENCE_JSON.is_file():
        return {}
    payload = json.loads(E_REFERENCE_JSON.read_text(encoding="utf-8"))
    name_map = {"base": "baseline", "deep": "deep", "wide": "wide"}
    result = {}
    for item in payload.get("models", []):
        key = name_map.get(item["model"])
        if key is None:
            continue
        confusion = item["confusion_matrix"]
        per_class = {}
        for i, name in enumerate(CLASSES):
            tp = confusion[i][i]
            support = sum(confusion[i])
            predicted = sum(confusion[r][i] for r in range(len(CLASSES)))
            src = item["per_class"].get(name, {})
            per_class[name] = {
                "name_zh": CLASS_NAMES_ZH[name],
                "support": support,
                "predicted": predicted,
                "correct": tp,
                "accuracy": round(tp / support, 6) if support else 0.0,
                "precision": round(float(src.get("precision", 0.0)), 6),
                "recall": round(float(src.get("recall", 0.0)), 6),
                "f1": round(float(src.get("f1", 0.0)), 6),
            }
        metrics = {
            "model": key,
            "split": "test",
            "dataset_version": "public_v1",
            "total": int(item["total"]),
            "correct": int(item["correct"]),
            "errors": int(item["total"]) - int(item["correct"]),
            "accuracy": round(float(item["accuracy"]), 6),
            "macro_precision": round(sum(v["precision"] for v in per_class.values()) / len(CLASSES), 6),
            "macro_recall": round(sum(v["recall"] for v in per_class.values()) / len(CLASSES), 6),
            "macro_f1": round(float(item["macro_f1"]), 6),
            "per_class": per_class,
            "classes": list(CLASSES),
            "confusion_matrix": confusion,
            "source": "E 同条件三模型公开测试参考复算（public_v1_test_e_reference.json）",
            "checkpoint": item.get("checkpoint"),
            "checkpoint_sha256": item.get("checkpoint_sha256"),
            "manifest": MANIFEST_PATH.relative_to(ROOT).as_posix(),
            "manifest_sha256": sha256_file(MANIFEST_PATH),
        }
        result[key] = metrics
        out_dir = EVAL_DIR / key
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "metrics.json"
        if force or not target.is_file():
            target.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (COMPARISON_DIR / "e_reference_metrics.json").write_text(
        json.dumps({"note": "E 同条件公开测试参考结果（用于三模型对比，非逐图预测）",
                    "models": result}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def read_manifest(path: Path) -> dict[str, str]:
    expected = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            expected[name.strip()] = digest.strip()
    return expected


class EvalDataset(Dataset):
    """按固定类别目录顺序读取图片，返回 (tensor, class_id, relative_path)。"""

    def __init__(self, root: Path, split: str, manifest: dict[str, str] | None = None):
        self.root = root
        self.split = split
        self.transform = build_transform(training=False)
        self.samples = []
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"未找到测试集目录：{split_dir}")
        for class_id, name in enumerate(CLASSES):
            class_dir = split_dir / name
            if not class_dir.is_dir():
                continue
            for p in sorted(class_dir.iterdir(), key=lambda x: x.name):
                if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES or p.name.startswith("."):
                    continue
                rel = p.relative_to(root).as_posix()
                if manifest is not None:
                    if rel not in manifest:
                        raise ValueError(f"清单中不存在该图片：{rel}")
                    if sha256_file(p) != manifest[rel]:
                        raise ValueError(f"图片内容与清单不一致：{rel}")
                self.samples.append((rel, class_id))
        if manifest is not None:
            split_names = {name for name in manifest if name.startswith(split + "/")}
            got_names = {rel for rel, _ in self.samples}
            if split_names != got_names:
                raise ValueError(f"测试集图片与清单不一致，缺少 {len(split_names - got_names)} 张，"
                                 f"多出 {len(got_names - split_names)} 张")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        rel, label = self.samples[index]
        with Image.open(self.root / rel) as image:
            image.load()
            tensor = self.transform(image)
        return tensor, label, rel


def compute_metrics(rows: list[dict]) -> dict:
    """准确率、各类精确率/召回率/F1、宏平均 F1、混淆矩阵。"""
    n_class = len(CLASSES)
    confusion = [[0] * n_class for _ in range(n_class)]
    for row in rows:
        confusion[CLASSES.index(row["truth"])][CLASSES.index(row["prediction"])] += 1
    total = len(rows)
    correct = sum(confusion[i][i] for i in range(n_class))
    per_class = {}
    for i, name in enumerate(CLASSES):
        tp = confusion[i][i]
        pred_sum = sum(confusion[r][i] for r in range(n_class))
        true_sum = sum(confusion[i])
        precision = tp / pred_sum if pred_sum else 0.0
        recall = tp / true_sum if true_sum else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[name] = {
            "name_zh": CLASS_NAMES_ZH[name],
            "support": true_sum,
            "predicted": pred_sum,
            "correct": tp,
            "accuracy": tp / true_sum if true_sum else 0.0,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
    return {
        "total": total,
        "correct": correct,
        "errors": total - correct,
        "accuracy": round(correct / total, 6) if total else None,
        "macro_precision": round(sum(v["precision"] for v in per_class.values()) / n_class, 6),
        "macro_recall": round(sum(v["recall"] for v in per_class.values()) / n_class, 6),
        "macro_f1": round(sum(v["f1"] for v in per_class.values()) / n_class, 6),
        "per_class": per_class,
        "classes": list(CLASSES),
        "confusion_matrix": confusion,  # 行=真实类别，列=预测类别
    }


def predict_dataset(model: torch.nn.Module, dataset: EvalDataset,
                    batch_size: int, device: torch.device) -> list[dict]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    rows = []
    offset = 0
    with torch.inference_mode():
        for images, _, _ in loader:
            images = images.to(device)
            probs = torch.softmax(model(images), dim=1).cpu().tolist()
            for scores in probs:
                rel, truth_id = dataset.samples[offset]
                pred_id = max(range(len(scores)), key=lambda i: scores[i])
                truth, pred = CLASSES[truth_id], CLASSES[pred_id]
                row = {
                    "path": rel,
                    "truth": truth,
                    "truth_zh": CLASS_NAMES_ZH[truth],
                    "prediction": pred,
                    "prediction_zh": CLASS_NAMES_ZH[pred],
                    "correct": int(truth_id == pred_id),
                }
                row.update({f"score_{name}": round(float(s), 6) for name, s in zip(CLASSES, scores)})
                rows.append(row)
                offset += 1
    return rows


def write_predictions(rows: list[dict], path: Path):
    score_cols = [f"score_{c}" for c in CLASSES]
    fields = ["path", "truth", "truth_zh", "prediction", "prediction_zh", "correct"] + score_cols
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_model(model: str, split: str, args) -> dict | None:
    ckpt = checkpoint_for(model, args.model_path)
    if ckpt is None:
        print(f"[待测] {model}: 未找到模型权重（04_实验/{model}/model.pt），等待 C/E 交付")
        return None
    manifest = read_manifest(MANIFEST_PATH) if (split == "test" and MANIFEST_PATH.is_file()) else None
    try:
        dataset = EvalDataset(args.data_root, split, manifest)
    except FileNotFoundError:
        print(f"[待测] {model} / {split}: 未找到 {args.data_root / split}，等待 B 的实拍验收")
        return None

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    model_obj = load_any_model(ckpt, device)
    rows = predict_dataset(model_obj, dataset, args.batch_size, device)
    metrics = compute_metrics(rows)
    metrics.update({
        "model": model,
        "split": split,
        "checkpoint": ckpt.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha256_file(ckpt),
        "data_root": args.data_root.relative_to(ROOT).as_posix() if args.data_root.is_relative_to(ROOT) else str(args.data_root),
        "manifest": MANIFEST_PATH.relative_to(ROOT).as_posix() if manifest else None,
        "manifest_sha256": sha256_file(MANIFEST_PATH) if manifest else None,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "code_commit": code_commit(),
        "input_shape": [NUM_CHANNELS, *IMAGE_SIZE],
        "mean": list(IMAGE_MEAN),
        "std": list(IMAGE_STD),
    })
    out_dir = EVAL_DIR / model
    # C 的 baseline 权重训练条件（GPU 20 轮）与 E 的 base/deep/wide（CPU 30 轮）不同，
    # 单独归档，避免把不同条件的 Base 混入三模型同条件对比表。
    if model == "baseline" and ckpt.parent.name == "baseline":
        out_dir = out_dir / "c_baseline_run"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if split == "test" else "_real"
    write_predictions(rows, out_dir / f"predictions{suffix}.csv")
    (out_dir / f"metrics{suffix}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{model} / {split}: {metrics['correct']}/{metrics['total']} "
          f"acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} -> {out_dir}")
    return metrics


def update_comparison():
    """汇总三模型两套成绩，生成 summary.csv 与 error_cases.csv（缺失标待测）。"""
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    # 权重未在本机共享时，用 E 的同条件复算结果补齐三模型公开集指标与混淆矩阵。
    import_e_reference()
    fieldnames = ["model", "public_total", "public_correct", "public_accuracy",
                  "public_macro_f1", "real_total", "real_correct", "real_accuracy",
                  "real_macro_f1", "accuracy_drop"]
    summary_rows = []
    for model in MODEL_ORDER:
        pub = EVAL_DIR / model / "metrics.json"
        real = EVAL_DIR / model / "metrics_real.json"
        pm = json.loads(pub.read_text(encoding="utf-8")) if pub.is_file() else None
        rm = json.loads(real.read_text(encoding="utf-8")) if real.is_file() else None
        row = {
            "model": {"baseline": "CNN-Base", "deep": "CNN-Deep", "wide": "CNN-Wide"}[model],
            "public_total": pm["total"] if pm else "待测",
            "public_correct": pm["correct"] if pm else "待测",
            "public_accuracy": pm["accuracy"] if pm else "待测",
            "public_macro_f1": pm["macro_f1"] if pm else "待测",
            "real_total": rm["total"] if rm else "待测",
            "real_correct": rm["correct"] if rm else "待测",
            "real_accuracy": rm["accuracy"] if rm else "待测",
            "real_macro_f1": rm["macro_f1"] if rm else "待测",
            "accuracy_drop": round(pm["accuracy"] - rm["accuracy"], 6)
                             if (pm and rm and rm["accuracy"] is not None) else "待测",
        }
        summary_rows.append(row)
    with (COMPARISON_DIR / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    # 读取已完成的逐张预测，挑选有代表性的案例。
    # C 正式 baseline 的逐图记录单独保存在 baseline/c_baseline_run/，同样纳入筛选。
    preds = {}
    prediction_paths = {
        "baseline": [EVAL_DIR / "baseline" / "predictions.csv",
                     EVAL_DIR / "baseline" / "c_baseline_run" / "predictions.csv"],
        "deep": [EVAL_DIR / "deep" / "predictions.csv"],
        "wide": [EVAL_DIR / "wide" / "predictions.csv"],
    }
    for model in MODEL_ORDER:
        for split in SPLIT_ORDER:
            suffix = "" if split == "test" else "_real"
            candidates = ([EVAL_DIR / model / f"predictions{suffix}.csv"]
                          if split == "real_test" else prediction_paths[model])
            for path in candidates:
                if path.is_file():
                    with path.open("r", encoding="utf-8", newline="") as handle:
                        preds[(model, split)] = {r["path"]: r for r in csv.DictReader(handle)}
                    break

    case_rows = []
    splits = sorted({s for _, s in preds})
    all_paths = sorted({p for rows in preds.values() for p in rows})
    for split in splits:
        available = [m for m in MODEL_ORDER if (m, split) in preds]
        for path in all_paths:
            per_model = {m: preds[(m, split)].get(path) for m in available}
            if not any(per_model.values()):
                continue
            truth = next(r["truth"] for r in per_model.values() if r)
            flags = set()
            if available and all(per_model[m] and int(per_model[m]["correct"]) == 1 for m in available):
                flags.add("全部正确")
            if available and all(per_model[m] and int(per_model[m]["correct"]) == 0 for m in available):
                flags.add("全部错误")
            if "baseline" in available and "deep" in available:
                b, d = per_model["baseline"], per_model["deep"]
                if b and d and int(b["correct"]) == 0 and int(d["correct"]) == 1:
                    flags.add("Base错_Deep对")
            if "baseline" in available and "wide" in available:
                b, w = per_model["baseline"], per_model["wide"]
                if b and w and int(b["correct"]) == 0 and int(w["correct"]) == 1:
                    flags.add("Base错_Wide对")
            predictions = {per_model[m]["prediction"] for m in available if per_model[m]}
            if len(predictions) >= 3:
                flags.add("三模型预测不同")
            # 典型易混淆方向
            for r in per_model.values():
                if r and int(r["correct"]) == 0:
                    pair = (r["truth"], r["prediction"])
                    if pair in {("glass", "plastic"), ("cardboard", "paper"),
                                ("metal", "plastic"), ("trash", "paper")}:
                        flags.add("典型混淆:" + r["truth"] + "->" + r["prediction"])
            if not flags:
                continue
            row = {
                "split": split, "path": path, "truth": truth,
                "truth_zh": CLASS_NAMES_ZH[truth],
                "case_type": ";".join(sorted(flags)),
            }
            for m in MODEL_ORDER:
                r = per_model.get(m)
                row[f"{m}_pred"] = r["prediction"] if r else "待测"
                row[f"{m}_correct"] = r["correct"] if r else "待测"
            causes = {
                ("glass", "plastic"): "玻璃瓶与塑料瓶外形相似、透明材质与反光易混淆",
                ("cardboard", "paper"): "纸板与纸张颜色、纹理相近，缩略图中瓦楞不明显",
                ("metal", "plastic"): "金属表面反光或包装遮挡导致质感特征丢失",
                ("trash", "paper"): "其他垃圾训练样本较少、类内差异大",
            }
            notes = []
            for r in per_model.values():
                if r and int(r["correct"]) == 0:
                    note = causes.get((r["truth"], r["prediction"]))
                    if note and note not in notes:
                        notes.append(note)
            if split == "real_test" and not notes:
                notes.append("实拍背景复杂、光照与角度变化，与公开缩略图分布不同")
            row["analysis"] = "；".join(notes) if notes else "待结合原图人工复核"
            case_rows.append(row)

    # 每类案例最多保留 12 条，优先覆盖全部类型，便于 PPT 展示。
    selected, counts = [], {}
    priority = ["全部错误", "Base错_Deep对", "Base错_Wide对", "三模型预测不同",
                "全部正确", "典型混淆"]
    for key in priority:
        used_classes = set()
        for row in case_rows:
            if key not in row["case_type"]:
                continue
            bucket = (row["split"], key)
            if counts.get(bucket, 0) >= 4:
                break
            if row["truth"] in used_classes:
                continue
            if row["path"] in {s["path"] for s in selected if s["split"] == row["split"]}:
                continue
            selected.append(row)
            used_classes.add(row["truth"])
            counts[bucket] = counts.get(bucket, 0) + 1
    fields = ["split", "path", "truth", "truth_zh", "case_type",
              "baseline_pred", "baseline_correct", "deep_pred", "deep_correct",
              "wide_pred", "wide_correct", "analysis"]
    with (COMPARISON_DIR / "error_cases.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    print(f"已更新 {COMPARISON_DIR / 'summary.csv'} 与 {COMPARISON_DIR / 'error_cases.csv'} "
          f"({len(selected)} 个案例)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="baseline", help="baseline|deep|wide（也支持 CNN-Base 等别名）")
    parser.add_argument("--all", action="store_true", help="测试全部模型与全部可用测试集")
    parser.add_argument("--compare", action="store_true", help="同 --all")
    parser.add_argument("--split", choices=["test", "real_test", "both"], default="test")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--import-e-reference", action="store_true",
                        help="用 E 的同条件复算结果刷新三模型公开集 metrics.json")
    args = parser.parse_args()
    args.all = args.all or args.compare
    if args.import_e_reference:
        imported = import_e_reference(force=True)
        print(f"已从 E 的参考结果导入 {len(imported)} 个模型的公开测试指标与混淆矩阵")

    models = MODEL_ORDER if args.all else (ALIASES.get(args.model.lower().replace("_", "-"), args.model),)
    splits = SPLIT_ORDER if (args.all or args.split == "both") else (args.split,)
    for model in models:
        for split in splits:
            evaluate_model(model, split, args)
    update_comparison()


if __name__ == "__main__":
    main()
