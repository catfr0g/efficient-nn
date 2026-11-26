"""Tests for outer_vector_add_triton.

Run from the repository root with:

    python -m unittest hw3.tests.test_03
"""

import unittest

import torch

from hw3.src.hw3 import outer_vector_add_triton


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestOuterVectorAddTriton(unittest.TestCase):
    def assert_outer_add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        z = outer_vector_add_triton(x, y)
        expected = y[:, None] + x[None, :]
        torch.testing.assert_close(z, expected)
        self.assertEqual(z.shape, (y.numel(), x.numel()))
        self.assertEqual(z.device, x.device)
        self.assertEqual(z.dtype, x.dtype)

    def test_sizes_and_orientation(self) -> None:
        for n0, n1 in ((1, 1), (4, 8), (8, 4)):
            with self.subTest(n0=n0, n1=n1):
                x = torch.arange(n0, device="cuda", dtype=torch.float32)
                y = 10 * torch.arange(n1, device="cuda", dtype=torch.float32)
                self.assert_outer_add(x, y)

    def test_negative_values(self) -> None:
        x = torch.tensor([-2.5, 0.0, 3.25, -10.0], device="cuda")
        y = torch.tensor([4.0, -3.0], device="cuda")
        self.assert_outer_add(x, y)

    def test_float16(self) -> None:
        x = torch.tensor([1.5, -2.0, 0.0, 4.0], device="cuda", dtype=torch.float16)
        y = torch.tensor([-1.0, 2.5], device="cuda", dtype=torch.float16)
        self.assert_outer_add(x, y)


class TestOuterVectorAddTritonValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            outer_vector_add_triton(torch.ones(4), torch.ones(2))


if __name__ == "__main__":
    unittest.main()
