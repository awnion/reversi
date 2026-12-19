"""Run with python -m train.test_duel in a PyTorch environment."""

import unittest

import numpy as np
import torch

from .duel import NueRev, int8rev
from .duel_data import split_key


class StudentTest(unittest.TestCase):
    def test_split(self):
        x = np.random.default_rng(5).integers(0, 2, (31, 2, 8, 8), dtype=np.uint8)
        for view in (x, x.swapaxes(2, 3)):
            for k in range(4):
                np.testing.assert_array_equal(
                    split_key(x), split_key(np.rot90(view, k, (2, 3)))
                )

    def test_incremental(self):
        acc = NueRev().acc
        start = torch.zeros(128)
        start[28] = 1
        moved = start.clone()
        moved[19] = moved[92] = 1
        moved[28] = 0
        updated = acc(start) + acc.weight[:, 19] - acc.weight[:, 28] + acc.weight[:, 92]
        torch.testing.assert_close(updated, acc(moved))

    def test_quantized_reload(self):
        model = int8rev().eval()
        x = torch.rand(4, 4, 8, 8)
        output = model(x)[0]
        output.square().mean().backward()
        self.assertGreater(
            model.stem[0].parametrizations.weight.original.grad.abs().sum().item(), 0
        )
        restored = int8rev().eval()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored(x)[0], output)


if __name__ == "__main__":
    unittest.main()
