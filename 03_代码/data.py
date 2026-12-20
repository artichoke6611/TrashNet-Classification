"""TrashNet 数据接口：读取图片、固定预处理和仅用于训练的数据增强。

标签来自六类子目录，不解析文件名。接口返回 PyTorch Tensor，不负责划分数据。
依赖：Python 3.11、Pillow、PyTorch、torchvision。
"""
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
CLASS_NAMES_ZH = {
    "cardboard": "纸板",
    "glass": "玻璃",
    "metal": "金属",
    "paper": "纸张",
    "plastic": "塑料",
    "trash": "其他垃圾",
}
SPLITS = ("train", "val", "test", "real_dev", "real_test")

# 以下预处理约定写进随权重保存的配置；修改必须通知 C、D 同步。
IMAGE_SIZE = (128, 128)                 # (宽, 高)，先等比缩小再居中补边
NUM_CHANNELS = 3
IMAGE_MEAN = (0.5, 0.5, 0.5)
IMAGE_STD = (0.5, 0.5, 0.5)
PAD_COLOR = (128, 128, 128)             # RGB 中灰；uint8 ToTensor 后标准化为 1/255≈0.00392
ROTATION_DEGREES = 15                   # 随机旋转 [-15°, +15°]
BRIGHTNESS_RANGE = (0.7, 1.3)           # 随机亮度系数；不改变色相
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class DataError(RuntimeError):
    """目录结构或图片不符合数据接口约定。"""


def prepare_image(image: Image.Image) -> Image.Image:
    """把一张图片变成固定 128×128 的 RGB 图，尚不进行随机增强或标准化。

    先按 EXIF 方向摆正并转 RGB，再等比缩放使较长边为 128（小图也放大），
    最后在其余边居中补中灰。该几何处理对有损缩放可能损失的细节不再恢复。
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError("图片宽高必须为正数")
    scale = min(IMAGE_SIZE[0] / width, IMAGE_SIZE[1] / height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if new_size != image.size:
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", IMAGE_SIZE, PAD_COLOR)
    canvas.paste(image, ((IMAGE_SIZE[0] - new_size[0]) // 2,
                         (IMAGE_SIZE[1] - new_size[1]) // 2))
    return canvas


def build_transform(training: bool = False) -> transforms.Compose:
    """返回预处理变换；只有 training=True 时才加入随机旋转和亮度扰动。

    输入是一张任意尺寸/模式的 Pillow 图片；输出是归一化后的
    float32 Tensor[3, 128, 128]。等价于先调用 prepare_image，再做
    ToTensor 与 Normalize（训练时在两者之间插入随机操作）。
    调用方只需把原图交给返回的变换，不要在外层再次缩放或填充。

    training=False 无随机操作，验证、test、real_dev、real_test、网页推理
    每次对同一图片得到逐元素相同的 float32 Tensor。随机增强使用 PyTorch
    随机数生成器；训练脚本固定种子后，同一种子重跑得到相同随机序列。
    """
    if not isinstance(training, bool):
        raise TypeError("training 必须是 bool")
    steps = [transforms.Lambda(prepare_image)]
    if training:
        steps.extend([
            transforms.RandomRotation(
                degrees=ROTATION_DEGREES,
                interpolation=InterpolationMode.BILINEAR,
                fill=PAD_COLOR,
            ),
            # 只改亮度，不同时改对比度、饱和度和色相，便于解释消融原因。
            transforms.ColorJitter(brightness=BRIGHTNESS_RANGE),
        ])
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])
    return transforms.Compose(steps)


class ImageDataset(Dataset):
    """读取 root/split/<六类英文目录>/<图片>；返回 (Tensor[3,128,128], int)。"""

    def __init__(self, root: Path, split: str, training: bool):
        self.root = Path(root)
        self.split = split
        self.training = training
        split_dir = self.root / split
        if not split_dir.is_dir():
            raise DataError(f"未找到数据目录：{split_dir}")
        self.class_to_idx = {name: idx for idx, name in enumerate(CLASSES)}
        self.samples = []
        self.targets = []
        self.class_counts = {}
        for class_id, name in enumerate(CLASSES):
            class_dir = split_dir / name
            if not class_dir.is_dir():
                raise DataError(f"缺少类别目录：{class_dir}")
            paths = sorted(
                (p for p in class_dir.iterdir()
                 if p.is_file() and not p.name.startswith(".")
                 and p.suffix.lower() in IMAGE_SUFFIXES),
                key=lambda p: p.name,
            )
            if not paths:
                raise DataError(f"类别目录没有可读图片：{class_dir}")
            self.samples.extend((p, class_id) for p in paths)
            self.targets.extend([class_id] * len(paths))
            self.class_counts[name] = len(paths)
        self.transform = build_transform(training=training)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                image.load()                         # 提前发现截断或损坏的 JPEG
                tensor = self.transform(image)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise DataError(f"无法读取图片：{path}：{exc}") from exc
        return tensor, label

    def __repr__(self) -> str:
        mode = "random_train" if self.training else "deterministic"
        return f"ImageDataset(split={self.split!r}, n={len(self)}, mode={mode!r})"


def build_dataset(root: Path, split: str,
                  *, training: Optional[bool] = None) -> ImageDataset:
    """读取指定划分，供 DataLoader 自动组批。

    参数
    ----
    root : 含 train、val、test 等子目录的正式版根目录，例如 02_数据/正式版。
    split : train / val / test / real_dev / real_test。
    training : 默认仅 train 打开随机旋转和亮度；其余划分固定关闭。

    返回 Dataset；dataset[i] 是 (float32 Tensor, Python int)，DataLoader
    默认 collate 后的图像批次形状为 [B, 3, 128, 128]。标签顺序由 CLASSES
    固定，不依赖遍历顺序。启用多进程 DataLoader 时，训练脚本须固定
    torch.manual_seed 并给 DataLoader 传入独立 seeded Generator 与 worker_init_fn。
    """
    if split not in SPLITS:
        raise ValueError(f"未知 split={split!r}；应为 {SPLITS} 之一")
    if training is None:
        training = split == "train"
    return ImageDataset(Path(root), split, training=training)
