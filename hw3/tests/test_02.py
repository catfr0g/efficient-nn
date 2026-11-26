"""Tests for add_block_triton: z[i] = const_val + x[i].

Run from the repository root with:

    python -m unittest hw3.tests.test_02
"""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hw3.src.hw2 import add_block_triton


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestAddBlockTriton(unittest.TestCase):
    def assert_add(self, x: torch.Tensor, const_val: int) -> None:
        z = add_block_triton(x, const_val)
        torch.testing.assert_close(z, x + const_val)
        self.assertEqual(z.device, x.device)
        self.assertEqual(z.dtype, x.dtype)
        self.assertEqual(z.shape, x.shape)

    def test_lengths_around_block_boundaries(self) -> None:
        for n in (1, 127, 128, 129, 255, 256, 257):
            with self.subTest(n=n):
                x = torch.arange(n, device="cuda", dtype=torch.float32) - n / 2
                self.assert_add(x, 3)

    def test_constants_and_negative_values(self) -> None:
        x = torch.linspace(-10, 10, 129, device="cuda")
        for const_val in (0, 7, -4):
            with self.subTest(const_val=const_val):
                self.assert_add(x, const_val)

    def test_float16(self) -> None:
        x = torch.linspace(-4, 4, 129, device="cuda", dtype=torch.float16)
        self.assert_add(x, 2)

    def test_shape_preserved(self) -> None:
        self.assert_add(torch.randn(3, 43, device="cuda"), -2)


class TestAddBlockTritonValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            add_block_triton(torch.ones(4), 1)


if __name__ == "__main__":
    unittest.main()
