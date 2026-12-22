"""从仓库原始图片一次生成固定、可复现的 public_v1；不修改 dataset-resized。

用法（项目根目录）：
    python 03_代码/prepare_public.py

只在空的输出目录生成正式版。已有正式版/清单时拒绝覆盖；先备份，再换空目录。
最终步骤调用已有 check_data.py freeze/check，清单摘要由发布者统一维护。
"""
import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "02_数据" / "dataset-resized"
MANIFEST_DIR = ROOT / "02_数据" / "清单"
REPORT_DIR = ROOT / "04_实验" / "data" / "public_v1"
OUTPUT = ROOT / "02_数据" / "正式版"
CHECK = ROOT / "03_代码" / "check_data.py"
VERSION = "public_v1"
SEED = 42
RATIOS = (0.70, 0.15, 0.15)
SPLITS = ("train", "val", "test")
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
ZH = dict(zip(CLASSES, ("纸板", "玻璃", "金属", "纸张", "塑料", "其他垃圾")))

# pHash 用于召回视觉近似候选，不是“同一实物”的证明。阈值 10/64 下，复核
# 可见金属罐换角度、同一纸盒不同面等相近多张；形成连通组后整组进入同一份，
# 宁可把少数独立背景/物体误并隔离，也不冒跨份泄漏风险。所有跨类字段仍由审计保留。
PHASH_THRESHOLD = 10

# SHA-256 与解码后的 RGB 像素都相同，原包却给了不同类别。缩略图不足以稳定
# 裁定真实材质，两份均不用于正式实验，避免把猜测当成真实标签。
EXACT_CONFLICTS = (
    ("glass/glass115.jpg", "metal/metal91.jpg"),
    ("glass/glass176.jpg", "plastic/plastic152.jpg"),
    ("glass/glass389.jpg", "plastic/plastic332.jpg"),
)
EXCLUDED = {p for pair in EXACT_CONFLICTS for p in pair}


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def raw_inventory():
    """按原始清单核对路径和字节，逐张解码并计算可复现的 pHash。"""
    manifest = MANIFEST_DIR / "raw_v1.txt"
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    actual = sorted(p.relative_to(RAW).as_posix() for p in RAW.rglob("*.jpg"))
    if set(actual) != set(expected) or len(actual) != len(expected):
        raise SystemExit("原图路径与 raw_v1.txt 不一致，停止生成")
    # 32×32 灰度图的 8×8 低频二维 DCT，去掉直流项后与中位数比较。
    points = np.arange(32, dtype=np.float64)
    basis = np.cos(np.pi * (2 * points[None, :] + 1) * points[:, None] / 64)
    basis[0] *= np.sqrt(1 / 32)
    basis[1:] *= np.sqrt(2 / 32)
    rows = []
    for name in actual:
        path = RAW / name
        content = path.read_bytes()
        digest = sha256_bytes(content)
        if digest != expected[name]:
            raise SystemExit(f"原图内容与原始清单不一致：{name}")
        cls = name.split("/", 1)[0]
        if cls not in CLASSES:
            raise SystemExit(f"未知类别目录：{name}")
        try:
            with Image.open(io.BytesIO(content)) as image:
                if image.format != "JPEG" or image.mode != "RGB":
                    raise ValueError(f"预期 RGB JPEG，实际 {image.format}/{image.mode}")
                image.load()
                gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
                                   dtype=np.float64)
                rgb_digest = sha256_bytes(image.convert("RGB").tobytes())
                size = image.size
        except (OSError, ValueError) as exc:
            raise SystemExit(f"原图无法解码：{name}：{exc}") from exc
        low = (basis @ gray @ basis.T)[:8, :8].ravel()[1:]
        bits = "".join("1" if value > np.median(low) else "0" for value in low)
        rows.append({"source_path": name, "class": cls, "sha256": digest,
                     "rgb_sha256": rgb_digest, "phash": bits, "size": size})
    return rows


def find_groups(rows):
    """返回保留图片的连通组；仅在同类、去冲突后代内部比较 pHash。"""
    kept = [r for r in rows if r["source_path"] not in EXCLUDED]
    groups = []
    for cls in CLASSES:
        subset = [r for r in kept if r["class"] == cls]
        bits = np.array([[int(c) for c in r["phash"]] for r in subset], dtype=np.int16)
        dist = bits @ (1 - bits.T) + (1 - bits) @ bits.T
        parent = list(range(len(subset)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, j in zip(*np.triu_indices(len(subset), k=1)):
            if int(dist[i, j]) <= PHASH_THRESHOLD:
                parent[find(int(i))] = find(int(j))
        components = defaultdict(list)
        for i, row in enumerate(subset):
            components[find(i)].append(row["source_path"])
        groups.extend(sorted((sorted(v) for v in components.values()), key=lambda v: v[0]))
    return sorted(groups, key=lambda g: g[0])


def target_counts(total):
    train = round(total * RATIOS[0])
    val = round(total * RATIOS[1])
    return {"train": train, "val": val, "test": total - train - val}


def stratified_group_split(groups, cls):
    """每类独立按 42 播种，组不拆；余量按最大缺口填，结果仅依赖固定输入。"""
    good = [g for g in groups if g[0].split("/", 1)[0] == cls]
    rng = random.Random(f"TrashNet-{VERSION}:{SEED}:{cls}")
    rng.shuffle(good)
    good.sort(key=len, reverse=True)       # 稳定排序：先放大组，同大小保留随机次序
    remaining = target_counts(sum(map(len, good)))
    assignment = {}
    for group in good:
        fits = [s for s in SPLITS if remaining[s] >= len(group)]
        if not fits:
            raise RuntimeError(f"分组无法满足目标数量：{cls} {len(group)} {remaining}")
        # 先填相对缺口最大的划分；并列时用已经随机的组/划分次序打破。
        split = max(fits, key=lambda s: remaining[s] / target_counts(sum(map(len, good)))[s])
        for path in group:
            assignment[path] = split
        remaining[split] -= len(group)
    if any(remaining.values()):
        raise RuntimeError(f"目标未填满：{cls} {remaining}")
    return assignment


def csv_text(fieldnames, rows) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def write_new_or_identical(path, text):
    """元数据是可复现的：已有文件内容必须完全相同，不覆盖已发布版本。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = text.encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise SystemExit(f"{path} 已存在且内容不同；不覆盖，请换新版本实施变更")
    else:
        with path.open("xb") as handle:
            handle.write(encoded)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT,
                        help="空的正式版输出目录；默认 02_数据/正式版")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖：{output}；请备份后指定新空目录")
    if output == RAW.resolve():
        raise SystemExit("输出目录不能是原始图片目录")
    rows = raw_inventory()
    if len(rows) != 2527:
        raise SystemExit(f"原图总数异常：{len(rows)}")
    groups = find_groups(rows)
    by_path = {r["source_path"]: r for r in rows}
    group_id = {}
    for number, group in enumerate(groups, 1):
        for path in group:
            group_id[path] = f"g{number:04d}"
    assignments = {}
    for cls in CLASSES:
        assignments.update(stratified_group_split(groups, cls))
    if set(assignments) != set(by_path) - EXCLUDED:
        raise RuntimeError("划分遗漏或多出图片")
    for group in groups:
        if len({assignments[p] for p in group}) != 1:
            raise RuntimeError(f"同组被拆开：{group}")
    # 先建立输出目录，但一份一份复制到本次新建的目录；正式版绝不从原图重编码。
    output.mkdir(parents=True, exist_ok=True)
    split_rows = []
    for source in sorted(assignments):
        cls = by_path[source]["class"]
        split = assignments[source]
        destination = output / split / cls / Path(source).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RAW / source, destination)
        if sha256_bytes(destination.read_bytes()) != by_path[source]["sha256"]:
            raise RuntimeError(f"复制后校验失败：{source}")
        split_rows.append({
            "path": destination.relative_to(output).as_posix(), "split": split,
            "class_id": CLASSES.index(cls), "name": cls, "name_zh": ZH[cls],
            "source_path": source, "group_id": group_id[source],
            "sha256": by_path[source]["sha256"],
        })
    conflict_mate = {p: q for pair in EXACT_CONFLICTS for p, q in (pair, pair[::-1])}
    audit_rows = []
    for source in sorted(by_path):
        row = by_path[source]
        excluded = source in EXCLUDED
        audit_rows.append({
            "source_path": source, "class": row["class"], "class_id": CLASSES.index(row["class"]),
            "sha256": row["sha256"], "rgb_sha256": row["rgb_sha256"], "phash": row["phash"],
            "status": "excluded" if excluded else "retained",
            "reason": "cross_class_exact_duplicate" if excluded else "verified_image",
            "duplicate_of": conflict_mate.get(source, ""),
            "group_id": group_id.get(source, ""), "split": assignments.get(source, ""),
        })
    # 通过仓库现有权威脚本冻结并复核；不在这里另写一份不同格式的哈希清单。
    manifest = MANIFEST_DIR / f"{VERSION}.txt"
    if not manifest.exists():
        subprocess.run([sys.executable, str(CHECK), "freeze", str(manifest), "--data", str(output)],
                       check=True, cwd=ROOT)
    subprocess.run([sys.executable, str(CHECK), "check", str(manifest), "--data", str(output)],
                   check=True, cwd=ROOT)
    manifest_digest = sha256_bytes(manifest.read_bytes())
    # 固定类别表，供 A 的网页读取；换行统一为 LF。
    classes_text = csv_text(["id", "name", "name_zh"],
                            [{"id": i, "name": c, "name_zh": ZH[c]} for i, c in enumerate(CLASSES)])
    class_rows = []
    stats = {"version": VERSION, "seed": SEED, "ratios": list(RATIOS),
             "raw_total": len(rows), "excluded_total": len(EXCLUDED),
             "retained_total": len(assignments), "phash_threshold": PHASH_THRESHOLD,
             "group_count": len(groups),
             "groups_of_size": dict(sorted(Counter(map(len, groups)).items())),
             "manifest": manifest.name, "manifest_sha256": manifest_digest,
             "manifest_entries": len(split_rows), "classes": {}}
    raw_counts = Counter(r["class"] for r in rows)
    dropped_counts = Counter(r["class"] for r in rows if r["source_path"] in EXCLUDED)
    totals = Counter(assignments.values())
    for cls in CLASSES:
        c = {split: sum(1 for r in split_rows if r["name"] == cls and r["split"] == split)
             for split in SPLITS}
        stats["classes"][cls] = {"raw": raw_counts[cls], "dropped": dropped_counts[cls],
                                 "retained": raw_counts[cls] - dropped_counts[cls], **c}
        class_rows.append({"class_id": CLASSES.index(cls), "name": cls, "name_zh": ZH[cls],
                           "raw": raw_counts[cls], "retained": raw_counts[cls] - dropped_counts[cls],
                           "dropped": dropped_counts[cls], "train": c["train"], "val": c["val"],
                           "test": c["test"],
                           "train_percent": f"{100*c['train']/stats['classes'][cls]['retained']:.2f}",
                           "val_percent": f"{100*c['val']/stats['classes'][cls]['retained']:.2f}",
                           "test_percent": f"{100*c['test']/stats['classes'][cls]['retained']:.2f}"})
    class_rows.append({"class_id": "", "name": "total", "name_zh": "合计", "raw": len(rows),
                       "retained": len(assignments), "dropped": len(EXCLUDED),
                       "train": totals["train"], "val": totals["val"], "test": totals["test"],
                       "train_percent": f"{100*totals['train']/len(assignments):.2f}",
                       "val_percent": f"{100*totals['val']/len(assignments):.2f}",
                       "test_percent": f"{100*totals['test']/len(assignments):.2f}"})
    write_new_or_identical(MANIFEST_DIR / "classes.csv", classes_text)
    write_new_or_identical(MANIFEST_DIR / f"{VERSION}_split.csv", csv_text(list(split_rows[0]), split_rows))
    write_new_or_identical(MANIFEST_DIR / f"{VERSION}_audit.csv", csv_text(list(audit_rows[0]), audit_rows))
    write_new_or_identical(MANIFEST_DIR / f"{VERSION}_counts.csv", csv_text(list(class_rows[0]), class_rows))
    write_new_or_identical(REPORT_DIR / "statistics.json", json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
