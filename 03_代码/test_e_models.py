"""E 的 Deep/Wide 结构、参数与 checkpoint 接口回归测试。"""
from pathlib import Path
import sys
import unittest

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CLASSES, IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD, NUM_CHANNELS
from model import TrashNetCNN, trainable_parameter_count
from models import BaseCNN, DeepCNN, WideCNN, build_model, model_spec
from predict import load_model, predict


def checkpoint_for(model, model_type):
    spec = model_spec(model_type)
    return {
        "format_version": 1,
        "version": model_type,
        "model_name": type(model).__name__,
        "model_type": model_type,
        "model_config": {
            "num_classes": 6,
            "model_type": model_type,
            "stages": spec["stages"],
            "conv_layers": spec["conv_layers"],
            **({"base_channels": 32} if model_type == "base" else {}),
        },
        "state_dict": model.state_dict(),
        "classes": list(CLASSES),
        "image_size": list(IMAGE_SIZE),
        "num_channels": NUM_CHANNELS,
        "mean": list(IMAGE_MEAN),
        "std": list(IMAGE_STD),
        "preprocessing_version": "public_v1",
        "manifest": "02_数据/清单/public_v1.txt",
        "manifest_sha256": "test",
    }


class TestEModels(unittest.TestCase):
    def test_base_alias_points_to_c_model(self):
        self.assertIs(BaseCNN, TrashNetCNN)

    def test_forward_shape_and_finiteness(self):
        torch.manual_seed(42)
        for name in ("base", "deep", "wide"):
            model = build_model(name).eval()
            with torch.inference_mode():
                logits = model(torch.randn(2, 3, 128, 128))
            self.assertEqual(tuple(logits.shape), (2, 6))
            self.assertTrue(torch.isfinite(logits).all(), name)

    def test_stage_output_sizes(self):
        expected = {
            "deep": [
                (1, 32, 64, 64),
                (1, 64, 32, 32),
                (1, 128, 16, 16),
                (1, 256, 8, 8),
            ],
            "wide": [
                (1, 64, 64, 64),
                (1, 128, 32, 32),
                (1, 256, 16, 16),
                (1, 512, 8, 8),
            ],
        }
        for name, wanted in expected.items():
            model = build_model(name).eval()
            outputs = []
            handles = [
                stage.register_forward_hook(
                    lambda _module, _inputs, output: outputs.append(tuple(output.shape))
                )
                for stage in model.stages
            ]
            try:
                with torch.inference_mode():
                    model(torch.zeros(1, 3, 128, 128))
            finally:
                for handle in handles:
                    handle.remove()
            self.assertEqual(outputs, wanted, name)

    def test_parameter_counts_and_conv_layers(self):
        self.assertEqual(trainable_parameter_count(TrashNetCNN()), 390438)
        deep, wide = DeepCNN(), WideCNN()
        self.assertEqual(deep.conv_layers, 6)
        self.assertEqual(wide.conv_layers, 4)
        self.assertEqual(trainable_parameter_count(deep), 575142)
        self.assertEqual(trainable_parameter_count(wide), 1555014)

    def test_checkpoint_roundtrip_and_predict(self):
        torch.manual_seed(7)
        image = Image.new("RGB", (320, 240), (80, 120, 160))
        temp_dir = Path(__file__).resolve().parent / "_test_e_tmp"
        temp_dir.mkdir(exist_ok=True)
        try:
            for name in ("base", "deep", "wide"):
                model = build_model(name)
                path = temp_dir / f"{name}_model.pt"
                torch.save(checkpoint_for(model, name), path)
                loaded = load_model(path, "cpu")
                first = predict(loaded, image)
                second = predict(loaded, image)
                self.assertEqual(first, second, name)
                self.assertIn(first["label"], CLASSES)
                self.assertEqual(tuple(first["scores"]), CLASSES)
                self.assertAlmostEqual(sum(first["scores"].values()), 1.0, places=6)
        finally:
            for path in temp_dir.glob("*"):
                if path.is_file():
                    path.unlink()
            try:
                temp_dir.rmdir()
            except OSError:
                pass


if __name__ == "__main__":
    unittest.main()
