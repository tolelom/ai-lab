import unittest

import torch
from torch.nn import functional as F

from attention.transformer import Block, SelfAttention, TinyGPT


class SelfAttentionTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.layer = SelfAttention(d_model=16, heads=4)
        self.x = torch.randn(2, 6, 16)

    def test_matches_pytorch_reference(self) -> None:
        out, _ = self.layer(self.x)
        q, k, v = self.layer.qkv(self.x).split(16, dim=-1)

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(2, 6, 4, 4).transpose(1, 2)

        expected = F.scaled_dot_product_attention(
            heads(q), heads(k), heads(v), is_causal=True
        )
        expected = self.layer.out(expected.transpose(1, 2).reshape(2, 6, 16))
        torch.testing.assert_close(out, expected)

    def test_no_weight_on_future_positions(self) -> None:
        _, weights = self.layer(self.x)
        self.assertEqual(tuple(weights.shape), (2, 4, 6, 6))
        upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
        self.assertTrue(torch.all(weights[..., upper] == 0))
        torch.testing.assert_close(
            weights.sum(dim=-1), torch.ones(2, 4, 6)
        )

    def test_changing_the_future_does_not_change_the_past(self) -> None:
        changed = self.x.clone()
        changed[:, 4:] = torch.randn(2, 2, 16)
        before, _ = self.layer(self.x)
        after, _ = self.layer(changed)
        torch.testing.assert_close(before[:, :4], after[:, :4])
        self.assertFalse(torch.allclose(before[:, 4:], after[:, 4:]))


class BlockTest(unittest.TestCase):
    def test_keeps_shape_and_causality(self) -> None:
        torch.manual_seed(0)
        block = Block(d_model=16, heads=4)
        x = torch.randn(2, 6, 16)
        changed = x.clone()
        changed[:, 5] = 0
        torch.testing.assert_close(block(x)[:, :5], block(changed)[:, :5])
        self.assertEqual(tuple(block(x).shape), (2, 6, 16))


class TinyGPTTest(unittest.TestCase):
    def test_outputs_next_token_logits_for_every_position(self) -> None:
        model = TinyGPT(vocab=11, context=8, d_model=16, heads=4, layers=2)
        tokens = torch.randint(0, 11, (3, 8))
        self.assertEqual(tuple(model(tokens).shape), (3, 8, 11))

    def test_memorizes_a_repeating_sequence(self) -> None:
        torch.manual_seed(0)
        model = TinyGPT(vocab=5, context=8, d_model=32, heads=4, layers=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
        sequence = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3]])
        inputs, targets = sequence[:, :-1], sequence[:, 1:]
        for _ in range(200):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(inputs).transpose(1, 2), targets)
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), 0.05)


if __name__ == "__main__":
    unittest.main()
