import unittest

import numpy as np
import torch

from detection.scenes import make_scene
from detection.test_scenes import fake_digits
from detection.train import Scene, scene_images, train


def empty_scene(scene: Scene, rng: np.random.Generator) -> Scene:
    return np.zeros_like(scene[0]), np.zeros((0, 4)), np.zeros(0, dtype=int)


class TrainTest(unittest.TestCase):
    def test_augment_replaces_what_the_model_learns_from(self) -> None:
        digits, labels = fake_digits()
        rng = np.random.default_rng(0)
        scenes = [make_scene(digits, labels, rng) for _ in range(64)]
        model = train(scenes, 10, 16, 0, augment=empty_scene)
        model.eval()
        images = torch.from_numpy(np.stack([s[0] for s in scenes])[:, None])
        with torch.no_grad():
            objectness = torch.sigmoid(model(images.float())[:, 0])
        self.assertLess(float(objectness.max()), 0.1)


class ColourScenesTest(unittest.TestCase):
    def test_colour_scenes_train_a_three_channel_model(self) -> None:
        digits, labels = fake_digits()
        rng = np.random.default_rng(0)
        scenes = []
        for _ in range(16):
            image, boxes, classes = make_scene(digits, labels, rng)
            scenes.append((np.stack([image] * 3), boxes, classes))
        self.assertEqual(tuple(scene_images(scenes).shape), (16, 3, 64, 64))
        model = train(scenes, 1, 8, 0)
        self.assertEqual(model.backbone[0].in_channels, 3)


if __name__ == "__main__":
    unittest.main()
