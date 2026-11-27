import unittest

import torch

from attention.vit import ViT, patchify


class PatchifyTest(unittest.TestCase):
    def test_cuts_image_into_row_major_patches(self) -> None:
        image = torch.arange(16.0).reshape(1, 1, 4, 4)
        patches = patchify(image, patch=2)
        self.assertEqual(tuple(patches.shape), (1, 4, 4))
        torch.testing.assert_close(
            patches[0],
            torch.tensor([[0.0, 1, 4, 5], [2, 3, 6, 7],
                          [8, 9, 12, 13], [10, 11, 14, 15]]),
        )


class ViTTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = ViT(image_size=28, patch=7, d_model=32, heads=4,
                         layers=2, classes=10)

    def test_outputs_class_logits(self) -> None:
        out = self.model(torch.zeros(3, 1, 28, 28))
        self.assertEqual(tuple(out.shape), (3, 10))

    def test_every_patch_can_influence_the_answer(self) -> None:
        x = torch.randn(1, 1, 28, 28)
        changed = x.clone()
        changed[..., 21:, 21:] = 0
        self.assertFalse(torch.allclose(self.model(x), self.model(changed)))


if __name__ == "__main__":
    unittest.main()
