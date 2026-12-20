"""B 的数据接口与公开正式版回归测试（标准库 unittest）。

在项目根目录执行：
    python -m unittest discover -s 03_代码 -p "test_*.py" -v

未安装训练依赖时无法测试 Tensor 接口；该测试需要 Pillow、torch、torchvision。
正式版图片包或清单不存在时，TestReleased 会明确 skip，而不是把缺失当通过。
"""
from collections import Counter, defaultdict
from io import BytesIO, StringIO
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import (CLASSES, CLASS_NAMES_ZH, IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD,
                  SPLITS, DataError, build_dataset, build_transform, prepare_image)

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "02_数据"
FORMAL_ROOT = DATA_ROOT / "正式版"
MANIFEST_DIR = DATA_ROOT / "清单"
SUMMARY_PATH = ROOT / "04_实验" / "data" / "public_v1" / "statistics.json"
PAD_TENSOR = 1.0 / 255.0   # (128/255−0.5)/0.5：ToTensor 对 uint8 的取整误差，不是灰边污染
VERSION = "public_v1"
EXCLUDED = {
    "glass/glass115.jpg", "metal/metal91.jpg",
    "glass/glass176.jpg", "plastic/plastic152.jpg",
    "glass/glass389.jpg", "plastic/plastic332.jpg",
}


def read_csv(name):
    with (MANIFEST_DIR / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class TestInterface(unittest.TestCase):
    def test_label_contract(self):
        self.assertEqual(CLASSES, ("cardboard", "glass", "metal", "paper", "plastic", "trash"))
        self.assertEqual(IMAGE_SIZE, (128, 128))
        self.assertEqual([CLASS_NAMES_ZH[k] for k in CLASSES],
                         ["纸板", "玻璃", "金属", "纸张", "塑料", "其他垃圾"])
        self.assertEqual(SPLITS, ("train", "val", "test", "real_dev", "real_test"))

    def test_landscape_resize_and_center_pad(self):
        source = Image.new("RGB", (512, 384), (255, 0, 0))
        prepared = prepare_image(source)
        self.assertEqual(prepared.size, (128, 128))
        self.assertEqual(prepared.mode, "RGB")
        tensor = build_transform()(source)
        self.assertEqual(tuple(tensor.shape), (3, 128, 128))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(torch.isfinite(tensor).all())
        self.assertTrue(torch.allclose(tensor[:, :16, :], torch.full((3, 16, 128), PAD_TENSOR), atol=1e-6))
        self.assertTrue(torch.allclose(tensor[:, 112:, :], torch.full((3, 16, 128), PAD_TENSOR), atol=1e-6))
        self.assertTrue(torch.allclose(tensor[0, 16:112, :], torch.ones(96, 128), atol=1e-6))
        self.assertTrue(torch.allclose(tensor[1:, 16:112, :], -torch.ones(2, 96, 128), atol=1e-6))

    def test_portrait_and_small_image_geometry(self):
        portrait = Image.new("RGB", (100, 400), (0, 255, 0))
        prepared = prepare_image(portrait)
        self.assertEqual(prepared.size, (128, 128))
        # 100×400 等比变为 32×128，左右各补 48 列（128−32=96）。
        self.assertEqual(prepared.getpixel((47, 64)), (128, 128, 128))
        self.assertEqual(prepared.getpixel((48, 64)), (0, 255, 0))
        self.assertEqual(prepared.getpixel((79, 64)), (0, 255, 0))
        self.assertEqual(prepared.getpixel((80, 64)), (128, 128, 128))
        small = Image.new("RGB", (40, 20), (0, 0, 255))
        self.assertEqual(prepare_image(small).size, (128, 128))
        # 40×20 → 128×64，上下各 32 行灰边。
        tensor = build_transform()(small)
        self.assertTrue(torch.allclose(tensor[:, :32], torch.full((3, 32, 128), PAD_TENSOR), atol=1e-6))
        self.assertTrue(torch.allclose(tensor[:, 96:], torch.full((3, 32, 128), PAD_TENSOR), atol=1e-6))
        self.assertAlmostEqual(float(tensor[2, 64, 64]), 1.0, places=6)

    def test_exif_orientation_is_applied(self):
        source = Image.new("RGB", (120, 60), (20, 30, 40))
        source.paste(Image.new("RGB", (60, 60), (240, 30, 40)), (0, 0))
        exif = Image.Exif()
        exif[274] = 6                    # 手机照片常见的 90° 旋转方向标记
        buffer = BytesIO()
        source.save(buffer, format="JPEG", exif=exif, quality=95)
        buffer.seek(0)
        with Image.open(buffer) as stored:
            upright = ImageOps.exif_transpose(stored)
            expected = build_transform()(upright)
            actual = build_transform()(stored)
        self.assertEqual(upright.size, (60, 120))
        self.assertTrue(torch.equal(actual, expected))
        # 摆正后竖图的宽只有 60→64，左右各 32 像素灰边，上端保留红色。
        self.assertTrue(torch.allclose(actual[:, :, :32], torch.full((3, 128, 32), PAD_TENSOR), atol=1e-6))
        self.assertTrue(torch.allclose(actual[:, :, 96:], torch.full((3, 128, 32), PAD_TENSOR), atol=1e-6))
        self.assertGreater(float(actual[0, 8, 60]), 0.8)
        self.assertLess(float(actual[0, 120, 60]), 0.2)

    def test_eval_transform_matches_explicit_preprocess(self):
        image = Image.new("RGB", (321, 177))
        for y in range(177):
            for x in range(0, 321, 7):
                image.putpixel((x, y), ((x * 3) % 256, (y * 7) % 256, (x + y) % 256))
        got = build_transform(False)(image)
        expected = transforms.Compose([
            prepare_image, transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ])(image)
        self.assertTrue(torch.equal(got, expected))
        self.assertTrue(torch.equal(got, build_transform(False)(image.copy())))
        self.assertTrue(torch.equal(got, build_transform()(image)))
        first_transform, second_transform = build_transform(), build_transform()
        self.assertIsNot(first_transform, second_transform)

    def test_random_augmentation_is_training_only_reproducible(self):
        image = Image.new("RGB", (256, 192))
        pixels = image.load()
        for y in range(192):
            for x in range(256):
                pixels[x, y] = ((x * 3) % 256, (y * 5) % 256, ((x + y) * 2) % 256)
        plain = build_transform(False)(image)
        training = build_transform(True)
        torch.manual_seed(42)
        first = training(image)
        torch.manual_seed(42)
        second = training(image)
        torch.manual_seed(43)
        third = training(image)
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, plain))
        self.assertFalse(torch.equal(first, third))
        self.assertEqual(tuple(first.shape), (3, 128, 128))
        self.assertGreaterEqual(float(first.min()), -1.02)
        self.assertLessEqual(float(first.max()), 1.02)
        with self.assertRaises(TypeError):
            build_transform(1)

    def test_invalid_arguments_and_missing_class(self):
        with self.assertRaises(ValueError):
            build_dataset(FORMAL_ROOT, "validation")
        with self.assertRaises(DataError):
            build_dataset(ROOT / "_不存在的目录", "train")
        with self.assertRaises(DataError):
            build_dataset(MANIFEST_DIR / "不存在的实验", "test")


@unittest.skipUnless((FORMAL_ROOT / "train").is_dir() and
                     (MANIFEST_DIR / f"{VERSION}.txt").is_file() and SUMMARY_PATH.is_file(),
                     "未解压 public_v1 正式版或未取得对应清单；请先获取组内数据包")
class TestReleased(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        cls.split_rows = read_csv(f"{VERSION}_split.csv")
        cls.audit_rows = read_csv(f"{VERSION}_audit.csv")
        cls.counts_rows = read_csv(f"{VERSION}_counts.csv")
        cls.classes_rows = read_csv("classes.csv")
        cls.datasets = {split: build_dataset(FORMAL_ROOT, split) for split in SPLITS[:3]}
        cls.manifest = {}
        for line in (MANIFEST_DIR / f"{VERSION}.txt").read_text(encoding="utf-8").splitlines():
            sha, name = line.split("  ", 1)
            cls.manifest[name] = sha

    @classmethod
    def tearDownClass(cls):
        cls.datasets.clear()

    def test_manifest_and_classes_contract(self):
        self.assertEqual(self.classes_rows, [
            {"id": str(i), "name": name, "name_zh": CLASS_NAMES_ZH[name]}
            for i, name in enumerate(CLASSES)
        ])
        sha = hashlib.sha256((MANIFEST_DIR / f"{VERSION}.txt").read_bytes()).hexdigest()
        self.assertEqual(sha, self.stats["manifest_sha256"])
        self.assertEqual(len(self.manifest), self.stats["manifest_entries"])
        self.assertEqual(self.manifest, {r["path"]: r["sha256"] for r in self.split_rows})
        self.assertEqual(len(set(self.manifest.values())), 2521)
        self.assertEqual(self.stats["version"], VERSION)
        self.assertEqual(self.stats["seed"], 42)
        self.assertEqual(self.stats["raw_total"], 2527)
        self.assertEqual(self.stats["excluded_total"], 6)
        self.assertEqual(self.stats["retained_total"], 2521)

    def test_counts_recomputed_from_audit_not_hardcoded(self):
        raw = Counter(r["class"] for r in self.audit_rows)
        dropped = Counter(r["class"] for r in self.audit_rows if r["status"] == "excluded")
        kept = Counter(r["name"] for r in self.split_rows)
        self.assertEqual(raw, Counter({k: v["raw"] for k, v in self.stats["classes"].items()}))
        self.assertEqual(dropped, Counter({k: v["dropped"] for k, v in self.stats["classes"].items()}))
        self.assertEqual(kept, Counter({k: v["retained"] for k, v in self.stats["classes"].items()}))
        for cls in CLASSES:
            rows = [r for r in self.split_rows if r["name"] == cls]
            counts = Counter(r["split"] for r in rows)
            self.assertEqual(sum(counts.values()), self.stats["classes"][cls]["retained"])
            for split in SPLITS[:3]:
                self.assertEqual(counts[split], self.stats["classes"][cls][split])
        for r, cls in zip(self.counts_rows[:-1], CLASSES, strict=True):
            self.assertEqual(r["name"], cls)
            self.assertEqual((int(r["raw"]), int(r["retained"]), int(r["dropped"])),
                             (raw[cls], kept[cls], dropped[cls]))
            self.assertEqual((int(r["train"]), int(r["val"]), int(r["test"])),
                             tuple(self.stats["classes"][cls][s] for s in SPLITS[:3]))
        self.assertEqual(self.counts_rows[-1]["name"], "total")
        self.assertEqual(sum(int(r["raw"]) for r in self.counts_rows[:-1]), 2527)
        self.assertEqual(sum(int(r["retained"]) for r in self.counts_rows[:-1]), 2521)
        self.assertEqual(sum(int(r["dropped"]) for r in self.counts_rows[:-1]), 6)
        self.assertEqual(len(self.split_rows), 2521)
        self.assertEqual(Counter(r["split"] for r in self.split_rows),
                         {"train": 1765, "val": 378, "test": 378})

    def test_exact_conflicts_excluded_and_retained_files_unmodified(self):
        excluded = [r for r in self.audit_rows if r["status"] == "excluded"]
        self.assertEqual({r["source_path"] for r in excluded}, EXCLUDED)
        self.assertTrue(all(r["reason"] == "cross_class_exact_duplicate" for r in excluded))
        audit_paths = {r["source_path"]: r for r in self.audit_rows}
        for r in excluded:
            mate = audit_paths[r["duplicate_of"]]
            self.assertEqual(mate["duplicate_of"], r["source_path"])
            self.assertEqual(mate["sha256"], r["sha256"])
            self.assertEqual(mate["rgb_sha256"], r["rgb_sha256"])
            self.assertNotEqual(mate["class"], r["class"])
            self.assertNotIn(r["source_path"], self.manifest)
            self.assertFalse(any(row["source_path"] == r["source_path"] for row in self.split_rows))
            self.assertFalse((FORMAL_ROOT / r["split"] / r["source_path"]).exists())
        for r in self.audit_rows:
            digest = hashlib.sha256((DATA_ROOT / "dataset-resized" / r["source_path"]).read_bytes()).hexdigest()
            self.assertEqual(digest, r["sha256"])
        for r in self.audit_rows:
            if r["status"] == "retained":
                self.assertEqual(r["reason"], "verified_image")
                released = self.manifest.get(f"{r['split']}/{r['source_path']}")
                self.assertEqual(r["sha256"], released)
                matching = [s for s in self.split_rows if s["source_path"] == r["source_path"]]
                self.assertEqual(len(matching), 1)
                self.assertEqual(matching[0]["path"], f"{r['split']}/{r['source_path']}")
            else:
                self.assertEqual(r["split"], "")
                self.assertEqual(r["group_id"], "")

    def test_split_integrity_and_group_isolation(self):
        seen_paths = set()
        groups = defaultdict(list)
        audit_paths = {r["source_path"]: r for r in self.audit_rows}
        for r in self.split_rows:
            self.assertNotIn(r["path"], seen_paths)
            seen_paths.add(r["path"])
            self.assertEqual(r["path"], f"{r['split']}/{r['source_path']}")
            self.assertNotRegex(r["path"], r"^[A-Za-z]:|\\")
            self.assertEqual(r["name"], r["source_path"].split("/", 1)[0])
            self.assertEqual(int(r["class_id"]), CLASSES.index(r["name"]))
            self.assertEqual(r["name_zh"], CLASS_NAMES_ZH[r["name"]])
            self.assertEqual(r["sha256"], hashlib.sha256(
                (FORMAL_ROOT / r["path"]).read_bytes()).hexdigest())
            self.assertEqual(r["sha256"], audit_paths[r["source_path"]]["sha256"])
            self.assertEqual(r["split"], audit_paths[r["source_path"]]["split"])
            self.assertEqual(r["group_id"], audit_paths[r["source_path"]]["group_id"])
            self.assertTrue(r["group_id"])
            groups[r["group_id"]].append(r)
        self.assertEqual(len(seen_paths), self.stats["retained_total"])
        self.assertEqual(len(groups), self.stats["group_count"])
        for group in groups.values():
            self.assertEqual(len({r["split"] for r in group}), 1)
            self.assertEqual(len({r["name"] for r in group}), 1)
        self.assertEqual(Counter(map(len, groups.values())), {1: 2376, 2: 60, 3: 5, 4: 1, 6: 1})
        self.assertEqual(sum(map(len, groups.values())), 2521)
        self.assertEqual(self.stats["phash_threshold"], 10)
        self.assertEqual(set(p.relative_to(FORMAL_ROOT).as_posix() for p in FORMAL_ROOT.rglob("*") if p.is_file()),
                         seen_paths)
        self.assertFalse(any((FORMAL_ROOT / s).exists() for s in SPLITS[3:]))

    def test_dataset_file_order_and_collate(self):
        for split in SPLITS[:3]:
            ds = self.datasets[split]
            expected = sorted(r["path"] for r in self.split_rows if r["split"] == split)
            got = [p.relative_to(FORMAL_ROOT).as_posix() for p, _ in ds.samples]
            self.assertEqual(got, expected)
            self.assertEqual(len(ds), len(expected))
            self.assertEqual(ds.training, split == "train")
            self.assertEqual(ds.class_to_idx, {name: i for i, name in enumerate(CLASSES)})
            self.assertEqual(ds.class_counts, dict(Counter(r["name"] for r in self.split_rows
                                                           if r["split"] == split)))
            for index, (_, label) in enumerate(ds.samples):
                self.assertEqual(ds.targets[index], label)
                self.assertEqual(label, CLASSES.index(expected[index].split("/")[1]))
        loader = DataLoader(self.datasets["val"], batch_size=8, shuffle=False, num_workers=0)
        images, labels = next(iter(loader))
        self.assertEqual(tuple(images.shape), (8, 3, 128, 128))
        self.assertEqual(images.dtype, torch.float32)
        self.assertEqual(labels.dtype, torch.int64)
        for i in range(8):
            self.assertTrue(torch.equal(images[i], self.datasets["val"][i][0]))
            self.assertEqual(int(labels[i]), self.datasets["val"].targets[i])

    def test_all_images_decode_to_contract_and_eval_is_repeatable(self):
        # 读取每一个正式版样本，而非抽样；重复检查每一类的首图和每份的末图。
        signatures = {}
        for split, ds in self.datasets.items():
            for i in range(len(ds)):
                tensor, label = ds[i]
                self.assertEqual(tuple(tensor.shape), (3, 128, 128), msg=ds.samples[i][0].name)
                self.assertEqual(tensor.dtype, torch.float32)
                self.assertTrue(torch.isfinite(tensor).all(), msg=ds.samples[i][0].name)
                self.assertGreaterEqual(float(tensor.min()), -1.0001)
                self.assertLessEqual(float(tensor.max()), 1.0001)
                self.assertEqual(label, ds.targets[i])
            signatures[split] = sum(hashlib.sha256(ds[i][0].numpy().tobytes()).digest()[0]
                                    for i in range(len(ds)))
            for index in sorted({0, len(ds) - 1} | {ds.targets.index(c) for c in range(6)}):
                with Image.open(ds.samples[index][0]) as image:
                    fresh_transform = build_transform(training=ds.training)
                    deterministic = build_transform(False)(image)
                    if ds.training:
                        # 训练增强是随机的；固定种子后应可复现，关闭增强应不同。
                        self.assertFalse(torch.equal(ds[index][0], deterministic))
                        # torchvision 每次 forward 从当前 PyTorch 全局 RNG 取随机参数；
                        # 不复位会重新采样，分别 manual_seed 才可复现。
                        first = fresh_transform(image)
                        self.assertFalse(torch.equal(first, fresh_transform(image)))
                        torch.manual_seed(42)
                        first = fresh_transform(image)
                        torch.manual_seed(42)
                        self.assertTrue(torch.equal(first, fresh_transform(image)))
                        self.assertEqual(tuple(first.shape), (3, 128, 128))
                    else:
                        self.assertTrue(torch.equal(ds[index][0], deterministic))
                        self.assertTrue(torch.equal(ds[index][0], fresh_transform(image)))
        self.assertEqual(sum(len(ds) for ds in self.datasets.values()), 2521)

    def test_existing_checker_still_accepts_released_data(self):
        completed = subprocess.run(
            [sys.executable, "-B", str(ROOT / "03_代码" / "check_data.py"), "check",
             str(MANIFEST_DIR / f"{VERSION}.txt"), "--data", str(FORMAL_ROOT)],
            capture_output=True, text=True, encoding="utf-8", check=True,
        )
        self.assertIn(f"check 2521 OK {self.stats['manifest_sha256']}", completed.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
