import unittest

import torch

from autograd.value import Value
from autograd.nn import MLP, xor_loss_value
from basics.xor import XOR_INPUTS, XOR_SIZES, XOR_TARGETS, random_params


class ScalarAutogradTest(unittest.TestCase):
    def test_same_expression_gives_same_gradients(self) -> None:
        a, b = Value(2.0), Value(-3.0)
        ((a * b + a) ** 2).sigmoid().backward()

        ta = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
        tb = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)
        torch.sigmoid((ta * tb + ta) ** 2).backward()

        self.assertAlmostEqual(a.grad, ta.grad.item(), places=12)
        self.assertAlmostEqual(b.grad, tb.grad.item(), places=12)

    def test_gradients_accumulate_until_zeroed(self) -> None:
        t = torch.tensor(3.0, requires_grad=True)
        (t * t).backward()
        (t * t).backward()
        self.assertEqual(t.grad.item(), 12.0)
        t.grad.zero_()
        (t * t).backward()
        self.assertEqual(t.grad.item(), 6.0)


class XorNetworkTest(unittest.TestCase):
    def test_torch_matches_value_engine_on_xor_network(self) -> None:
        params = random_params(9, seed=0)
        mlp = MLP(XOR_SIZES, params)
        xor_loss_value(mlp).backward()

        flat = torch.tensor(params, dtype=torch.float64, requires_grad=True)
        w1 = flat[0:4].reshape(2, 2)
        b1 = flat[4:6]
        w2 = flat[6:8].reshape(1, 2)
        b2 = flat[8:9]
        x = torch.tensor(XOR_INPUTS, dtype=torch.float64)
        t = torch.tensor(XOR_TARGETS, dtype=torch.float64)
        hidden = torch.sigmoid(x @ w1.T + b1)
        out = torch.sigmoid(hidden @ w2.T + b2).squeeze(1)
        loss = ((out - t) ** 2).mean()
        loss.backward()

        self.assertAlmostEqual(
            loss.item(), xor_loss_value(MLP(XOR_SIZES, params)).data
        )
        for ours, theirs in zip(mlp.parameters(), flat.grad.tolist()):
            self.assertAlmostEqual(ours.grad, theirs, places=12)


if __name__ == "__main__":
    unittest.main()
