"""D｜本地交互式识别与结果展示服务。

    python 03_代码/app.py

浏览器打开 http://127.0.0.1:5000/（仅监听本机，不对外暴露）。
配合 03_代码/web/ 的 index.html / style.css / script.js：
  * 上传照片，切换 CNN-Base / CNN-Deep / CNN-Wide 查看六类得分
  * 读取 04_实验/evaluation/ 的统计结果与典型错误案例，动态展示图表
"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_from_directory, send_file
from PIL import Image

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
WEB_DIR = CODE_DIR / "web"
EVAL_DIR = ROOT / "04_实验" / "evaluation"
DATA_DIR = ROOT / "02_数据" / "正式版"
RAW_DIR = ROOT / "02_数据" / "dataset-resized"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data import CLASSES, CLASS_NAMES_ZH, build_transform  # noqa: E402
from evaluate import MODEL_ORDER, checkpoint_for, load_any_model  # noqa: E402

app = Flask(__name__, static_folder=None)
_MODEL_CACHE = {}
_EVAL_TRANSFORM = build_transform(training=False)  # 只构建一次


def infer(model, image: Image.Image, device: torch.device):
    """使用已构建的固定变换做一次前向，返回类别与六类概率。"""
    tensor = _EVAL_TRANSFORM(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1)[0].detach().cpu().tolist()
    scores = {name: float(score) for name, score in zip(CLASSES, probs)}
    return max(scores, key=scores.get), scores


def _name(model_key: str) -> str:
    return {"baseline": "CNN-Base", "deep": "CNN-Deep", "wide": "CNN-Wide"}.get(model_key, model_key)


def get_model(key: str):
    if key not in MODEL_ORDER:
        raise ValueError(f"未知模型：{key}")
    if key not in _MODEL_CACHE:
        ckpt = checkpoint_for(key)
        if ckpt is None:
            raise FileNotFoundError(f"尚未找到 {_name(key)} 权重：04_实验/{key}/model.pt")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _MODEL_CACHE[key] = (load_any_model(ckpt, device), device)
    return _MODEL_CACHE[key]


def read_csv_dicts(path: Path):
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/<path:filename>")
def static_files(filename):
    if (WEB_DIR / filename).is_file():
        return send_from_directory(WEB_DIR, filename)
    return jsonify({"error": "not found"}), 404


@app.get("/api/models")
def api_models():
    return jsonify({
        "classes": list(CLASSES),
        "labels_cn": CLASS_NAMES_ZH,
        "models": [{
            "key": key,
            "name": _name(key),
            "available": checkpoint_for(key) is not None,
        } for key in MODEL_ORDER],
    })


@app.post("/api/predict")
def api_predict():
    key = request.form.get("model", "baseline")
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "请先选择一张图片"}), 400
    try:
        model, device = get_model(key)
        with Image.open(io.BytesIO(uploaded.read())) as image:
            image.load()
            label, scores = infer(model, image.convert("RGB"), device)
        return jsonify({
            "model": key,
            "model_name": _name(key),
            "label": label,
            "label_cn": CLASS_NAMES_ZH.get(label, label),
            "scores": scores,
            "classes": list(CLASSES),
            "labels_cn": CLASS_NAMES_ZH,
            "scores_list": [round(scores[c], 6) for c in CLASSES],
            "sum_scores": round(sum(scores.values()), 6),
        })
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc), "status": "待测"}), 404
    except Exception as exc:  # noqa: BLE001 - return a readable message to the page
        return jsonify({"error": f"识别失败：{exc}"}), 500


@app.get("/api/results")
def api_results():
    """供网页动态读取的统计结果与案例数据。"""
    metrics = {}
    for key in MODEL_ORDER:
        for split, suffix in (("test", ""), ("real_test", "_real")):
            path = EVAL_DIR / key / f"metrics{suffix}.json"
            if path.is_file():
                metrics.setdefault(key, {})[split] = json.loads(path.read_text(encoding="utf-8"))
    return jsonify({
        "summary": read_csv_dicts(EVAL_DIR / "comparison" / "summary.csv"),
        "error_cases": read_csv_dicts(EVAL_DIR / "comparison" / "error_cases.csv"),
        "metrics": metrics,
        "labels_cn": CLASS_NAMES_ZH,
        "classes": list(CLASSES),
    })


@app.get("/api/image")
def api_image():
    """安全返回案例缩略图（仅允许正式版/原图目录内的相对路径）。"""
    rel = request.args.get("path", "")
    if not rel or ".." in Path(rel).parts or Path(rel).is_absolute():
        return jsonify({"error": "非法路径"}), 400
    candidates = [DATA_DIR / rel, RAW_DIR / Path(rel).name,
                  RAW_DIR / Path(rel).parent.name / Path(rel).name]
    for path in candidates:
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            return send_file(path)
    return jsonify({"error": "图片不存在"}), 404


if __name__ == "__main__":
    print("TrashNet 展示服务已启动：http://127.0.0.1:5000/  (Ctrl+C 退出)")
    app.run(host="127.0.0.1", port=5000, debug=False)
