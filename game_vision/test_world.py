import unittest

import numpy as np

from game_vision.world import (
    ART_A,
    ART_B,
    HIDDEN,
    PLAYER,
    render,
    sample_scene,
)


class RenderTest(unittest.TestCase):
    def test_wall_in_front_hides_the_player(self) -> None:
        scene = sample_scene(np.random.default_rng(0))
        scene = scene._replace(player_x=10, walls=((8, 8, 20),), crates=())
        _, segmentation, label = render(scene, ART_A, brightness=1.0)
        self.assertEqual(segmentation[PLAYER].sum(), 0)
        self.assertEqual(label, HIDDEN)

    def test_visible_player_label_is_its_column_bin(self) -> None:
        scene = sample_scene(np.random.default_rng(0))
        scene = scene._replace(player_x=21, walls=(), crates=())
        _, segmentation, label = render(scene, ART_A, brightness=1.0)
        self.assertGreater(segmentation[PLAYER].sum(), 0)
        self.assertEqual(label, (21 + 2) // 4)

    def test_art_changes_colours_but_not_the_buffer(self) -> None:
        scene = sample_scene(np.random.default_rng(3))
        rgb_a, seg_a, label_a = render(scene, ART_A, brightness=1.0)
        rgb_b, seg_b, label_b = render(scene, ART_B, brightness=1.0)
        np.testing.assert_array_equal(seg_a, seg_b)
        self.assertEqual(label_a, label_b)
        self.assertGreater(np.abs(rgb_a - rgb_b).mean(), 0.1)

    def test_buffer_is_one_hot_per_pixel(self) -> None:
        scene = sample_scene(np.random.default_rng(5))
        _, segmentation, _ = render(scene, ART_B, brightness=0.7)
        np.testing.assert_array_equal(segmentation.sum(axis=0), 1)


if __name__ == "__main__":
    unittest.main()
