"""Tests for the block-based outer vector addition in hw4.

Run from the repository root with:

    python -m unittest hw3.tests.test_04
"""

import unittest

import torch

from hw3.src.hw4 import outer_vector_add_triton


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class TestOuterVectorAddBlockTriton(unittest.TestCase):
    def assert_outer_add(self, n0: int, n1: int, dtype: torch.dtype = torch.float32) -> None:
        x = torch.arange(n0, device="cuda", dtype=dtype) - 10
        y = 2 * torch.arange(n1, device="cuda", dtype=dtype) + 3

        z = outer_vector_add_triton(x, y)

        torch.testing.assert_close(z, y[:, None] + x[None, :])
        self.assertEqual(z.shape, (n1, n0))
        self.assertEqual(z.device, x.device)
        self.assertEqual(z.dtype, x.dtype)

    def test_partial_blocks(self) -> None:
        for n0, n1 in ((129, 129), (255, 257), (257, 255)):
            with self.subTest(n0=n0, n1=n1):
                self.assert_outer_add(n0, n1)

    def test_full_blocks(self) -> None:
        self.assert_outer_add(256, 256)

    def test_short_vectors(self) -> None:
        for n0, n1 in ((1, 1), (7, 3), (128, 129), (129, 128)):
            with self.subTest(n0=n0, n1=n1):
                self.assert_outer_add(n0, n1)

    def test_float16(self) -> None:
        self.assert_outer_add(129, 257, torch.float16)


class TestOuterVectorAddBlockTritonValidation(unittest.TestCase):
    def test_cpu_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            outer_vector_add_triton(torch.ones(129), torch.ones(257))


if __name__ == "__main__":
    unittest.main()
