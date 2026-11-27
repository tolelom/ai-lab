import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from torch_nets.onnx_export import export_onnx, onnx_session, run_onnx
from torch_nets.cnn import TorchCNN


class ExportTest(unittest.TestCase):
    def test_onnx_output_matches_torch_for_any_batch_size(self) -> None:
        torch.manual_seed(0)
        model = TorchCNN([1, 3, 4], image_size=16, classes=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            export_onnx(model, path, image_size=16)
            session = onnx_session(path)
            for batch in (1, 7):
                x = np.random.default_rng(batch).normal(
                    size=(batch, 1, 16, 16)
                ).astype(np.float32)
                with torch.no_grad():
                    expected = model(torch.from_numpy(x)).numpy()
                with self.subTest(batch=batch):
                    np.testing.assert_allclose(
                        run_onnx(session, x), expected, atol=1e-5
                    )


if __name__ == "__main__":
    unittest.main()
