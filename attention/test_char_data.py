import unittest

import numpy as np
import torch

from attention.char_data import CharCodec, random_batch


class CharCodecTest(unittest.TestCase):
    def test_round_trips_text(self) -> None:
        codec = CharCodec("def f(x):\n    return x\n")
        text = "def x():\n"
        self.assertEqual(codec.decode(codec.encode(text)), text)

    def test_vocabulary_is_sorted_unique_characters(self) -> None:
        self.assertEqual(CharCodec("cabca").chars, ["a", "b", "c"])


class RandomBatchTest(unittest.TestCase):
    def test_targets_are_inputs_shifted_by_one(self) -> None:
        data = torch.arange(100)
        inputs, targets = random_batch(
            data, batch_size=4, context=10, rng=np.random.default_rng(0)
        )
        self.assertEqual(tuple(inputs.shape), (4, 10))
        torch.testing.assert_close(targets, inputs + 1)


if __name__ == "__main__":
    unittest.main()
