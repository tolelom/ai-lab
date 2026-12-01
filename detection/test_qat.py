import unittest

import torch
from torch import nn

from detection.grid import GridDetector
from detection.qat import enable_qat, fake_quantize, finish_qat, fold_detector


class FakeQuantizeTest(unittest.TestCase):
    def test_uses_onnxruntime_int4_grid(self) -> None:
        torch.manual_seed(0)
        weight = torch.randn(6, 3, 3, 3, dtype=torch.float64)
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                if per_channel:
                    max_abs = weight.abs().amax(dim=(1, 2, 3), keepdim=True)
                else:
                    max_abs = weight.abs().max()
                steps = fake_quantize(weight, 4, per_channel) / (max_abs / 7.5)
                levels = torch.round(steps)
                torch.testing.assert_close(steps, levels)
                self.assertGreaterEqual(float(levels.min()), -8)
                self.assertLessEqual(float(levels.max()), 7)

    def test_gradient_passes_straight_through(self) -> None:
        weight = torch.randn(4, 2, 3, 3, requires_grad=True)
        (fake_quantize(weight, 4, True) * 3.0).sum().backward()
        torch.testing.assert_close(weight.grad, torch.full_like(weight, 3.0))


class FoldDetectorTest(unittest.TestCase):
    def test_folded_detector_matches_batchnorm_detector(self) -> None:
        torch.manual_seed(0)
        model = GridDetector(batchnorm=True)
        model(torch.rand(16, 1, 64, 64))
        model.eval()
        folded = fold_detector(model)
        self.assertFalse(
            any(isinstance(m, nn.BatchNorm2d) for m in folded.modules())
        )
        images = torch.rand(4, 1, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(folded(images), model(images))


class QatTest(unittest.TestCase):
    def test_forward_sees_int4_weights_until_finished(self) -> None:
        torch.manual_seed(0)
        model = GridDetector()
        enable_qat(model, bits=4, per_channel=True)
        conv = model.backbone[0]
        for channel in conv.weight:
            self.assertLessEqual(len(torch.unique(channel)), 16)
        seen = conv.weight.detach().clone()
        finish_qat(model)
        weight = model.backbone[0].weight
        self.assertIsInstance(weight, nn.Parameter)
        torch.testing.assert_close(
            fake_quantize(weight.detach(), 4, True), seen
        )
        model.load_state_dict(GridDetector().state_dict())


if __name__ == "__main__":
    unittest.main()
