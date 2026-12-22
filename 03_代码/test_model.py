"""C 的模型结构、checkpoint 与推理接口回归测试。"""
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CLASSES, IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD, NUM_CHANNELS
from model import TrashNetCNN, trainable_parameter_count
from predict import load_model, predict


class TestModel(unittest.TestCase):
    def test_forward_shape_and_finiteness(self):
        torch.manual_seed(42)
        model = TrashNetCNN().eval()
        logits = model(torch.randn(2, 3, 128, 128))
        self.assertEqual(tuple(logits.shape), (2, 6))
        self.assertTrue(torch.isfinite(logits).all())

    def test_four_pooled_feature_sizes(self):
        model = TrashNetCNN().eval()
        outputs = []
        handles = [
            block[-1].register_forward_hook(lambda _m, _i, output: outputs.append(tuple(output.shape)))
            for block in model.blocks
        ]
        try:
            model(torch.zeros(1, 3, 128, 128))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(outputs, [
            (1, 32, 64, 64),
            (1, 64, 32, 32),
            (1, 128, 16, 16),
            (1, 256, 8, 8),
        ])

    def test_parameter_count_is_stable(self):
        self.assertEqual(trainable_parameter_count(TrashNetCNN()), 390438)

    def test_checkpoint_roundtrip_and_predict(self):
        torch.manual_seed(7)
        model = TrashNetCNN()
        checkpoint = {
            "format_version": 1,
            "version": "baseline",
            "model_config": {"num_classes": 6, "base_channels": 32},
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
        image = Image.new("RGB", (320, 240), (80, 120, 160))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.pt"
            torch.save(checkpoint, path)
            loaded = load_model(path, "cpu")
            first = predict(loaded, image)
            second = predict(loaded, image)
        self.assertEqual(first, second)
        self.assertIn(first["label"], CLASSES)
        self.assertEqual(tuple(first["scores"]), CLASSES)
        self.assertAlmostEqual(sum(first["scores"].values()), 1.0, places=6)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in first["scores"].values()))

    def test_predict_rejects_non_pillow(self):
        model = TrashNetCNN()
        with self.assertRaises(TypeError):
            predict(model, "not-an-image")


if __name__ == "__main__":
    unittest.main()
