import unittest

import torch

from attention.interpret import ablate_heads, capture_attention, matching_opens
from attention.transformer import TinyGPT


def tiny_model() -> TinyGPT:
    torch.manual_seed(0)
    return TinyGPT(vocab=11, context=16, d_model=16, heads=4, layers=2).eval()


class MatchingOpensTest(unittest.TestCase):
    def test_maps_each_close_to_its_open(self) -> None:
        self.assertEqual(matching_opens("f(a(b)c)"), {5: 3, 7: 1})

    def test_ignores_unmatched_brackets(self) -> None:
        self.assertEqual(matching_opens(")x(y"), {})


class CaptureAttentionTest(unittest.TestCase):
    def test_returns_one_weight_map_per_layer(self) -> None:
        model = tiny_model()
        tokens = torch.randint(0, 11, (3, 9))
        with capture_attention(model) as weights:
            model(tokens)
        self.assertEqual(len(weights), 2)
        self.assertEqual(tuple(weights[0].shape), (3, 4, 9, 9))
        torch.testing.assert_close(
            weights[1].sum(-1), torch.ones(3, 4, 9)
        )


class AblateHeadsTest(unittest.TestCase):
    def test_matches_zeroing_that_heads_output_columns(self) -> None:
        model = tiny_model()
        tokens = torch.randint(0, 11, (2, 9))
        with torch.no_grad(), ablate_heads(model, {(1, 2)}):
            ablated = model(tokens)

        edited = tiny_model()
        with torch.no_grad():
            edited.blocks[1].attention.out.weight[:, 8:12] = 0
            expected = edited(tokens)
        torch.testing.assert_close(ablated, expected)

    def test_model_is_restored_after_the_block(self) -> None:
        model = tiny_model()
        tokens = torch.randint(0, 11, (2, 9))
        with torch.no_grad():
            before = model(tokens)
            with ablate_heads(model, {(0, 0)}):
                changed = model(tokens)
            after = model(tokens)
        self.assertFalse(torch.allclose(before, changed))
        torch.testing.assert_close(before, after)


if __name__ == "__main__":
    unittest.main()
